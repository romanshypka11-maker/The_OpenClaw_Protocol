"""Orchestrate a bounded native Ollama tool-calling loop for one chat turn.

The loop owns action ordering and consent boundaries. Specialized modules
handle prompts, task observations, recovery, answer rendering and memory proposals.
Selected names remain re-exported for existing imports; implementation lives
in the owning modules.
"""
import json
import re
from copy import deepcopy
from .config import MAX_TOOL_ROUNDS, MAX_TOOL_CALLS, MAX_HISTORY_MESSAGES
from .tools import execute_tool, tool_definitions, SCHEMAS
from .events import emit, to_dict
from .prompts import SYSTEM, MEMORY_PROMPT, SEARCH_SUMMARY_PROMPT, system_message
from .memory_proposal import MemoryDecision, propose_memory
from .memory_recall import is_explicit_memory_recall, answer_memory_recall
from .intent_router import classify_intent
from .task_intent import _has_explicit_task_write_request, explicit_task_title, explicit_completion_id
from .task_results import _format_confirmed_task_actions, _normalize_title, _completion_proposal, _render_task_snapshot
from .response_guards import _suspect_unverified_answer, _looks_like_textual_search_call, _looks_like_textual_tool_call
from .search_summary import _safe_search_url, _search_rows, _render_search_sources, summarize_search_results
from .recovery import (
    _recover_without_actions, _retry_textual_content,
    _recent_explicit_web_request, _retry_structured_search as _run_structured_search_retry,
)
from .answer_renderer import TurnEvidence, render_turn_answer


def _retry_structured_search(client, model, messages, store, events):
    """Keep the retry bound to this loop's tool dispatcher and definitions."""
    return _run_structured_search_retry(
        client, model, messages, store, events,
        execute_tool=execute_tool, tool_definitions=tool_definitions,
    )


def run_turn(client, model, store, memory, profile, history, user_text, events, allow_tools=True, proactive_choice_dismissed=False):
    """Process one turn and return the answer, confirmed task changes and memory status."""
    hits=[]
    retrieval_failed = False
    try:
        hits = memory.retrieve(user_text)
        emit(events, 'memory_retrieval', query=user_text, results=hits)
    except Exception as e:
        retrieval_failed = True
        emit(events, 'memory_error', stage='retrieve', error=f'{type(e).__name__}: {str(e)[:300]}')
    if is_explicit_memory_recall(user_text):
        # A standalone recall question must not be diverted to unrelated tools.
        # This path uses only the retrieved snapshot and never writes memory.
        answer = answer_memory_recall(client, model, profile, user_text, hits,
                                      retrieval_failed, events)
        return {'reply': answer, 'pending_action': None, 'task_changed': False,
                'completed_tasks': [], 'memory_saved': None, 'memory_proposal': None,
                'retrieval_failed': retrieval_failed}
    # The router only narrows clear memory-only requests. On errors, ambiguity,
    # direct commands or disabled tools, preserve the normal agent/consent flow.
    intent = None
    if allow_tools and explicit_task_title(user_text) is None and explicit_completion_id(user_text) is None:
        intent = classify_intent(client, model, user_text, history, events)
    if intent is not None and intent.route == 'memory_only':
        answer = answer_memory_recall(client, model, profile, user_text, hits,
                                      retrieval_failed, events)
        return {'reply': answer, 'pending_action': None, 'task_changed': False,
                'completed_tasks': [], 'memory_saved': None, 'memory_proposal': None,
                'retrieval_failed': retrieval_failed}
    system_content = system_message(profile, hits)
    if proactive_choice_dismissed:
        # This request is not a selection or approval of the earlier proactive prompt.
        system_content += ('\nThe earlier proactive task-choice prompt has been dismissed. '
                           'Address the current user message independently; do not select or '
                           'change a task unless the current user explicitly requests it.')
    if retrieval_failed:
        # Tell the model about the failure without claiming that all context is missing.
        system_content += (
            "\nLong-term memory retrieval failed for this request. "
            "Do not claim to have retrieved stored memories. "
            "You may use the profile and conversation history if provided. "
            "If essential context is missing, ask the user to supply it."
        )
    if not allow_tools:
        # A declined or ambiguous pending proposal cannot trigger side effects on this turn.
        system_content += ('\nTools are disabled for this turn. Do not claim to have performed '
                           'any action. Answer normally or ask the user to make a new request.')
    messages = ([{'role':'system','content':system_content}]
                + deepcopy(history[-MAX_HISTORY_MESSAGES:])
                + [{'role':'user','content':user_text}])
    total_calls = 0
    task_changed = False
    completed_tasks = []
    confirmed_actions = []
    search_results = []
    task_list_results = []
    task_attempts = []
    pending_action = None
    completion_errors = []
    task_proposal_errors = []
    skipped_search_in_batch = False
    malformed_search_unresolved = False
    answer = None
    model_loop_failed = False
    direct_title = explicit_task_title(user_text) if allow_tools else None
    direct_completion_id = explicit_completion_id(user_text) if allow_tools else None
    if direct_title is not None:
        # Explicit syntax is deterministic: execute once, then skip the model
        # tool loop so the model cannot repeat the same database insertion.
        args = {'title': direct_title}
        result = execute_tool('add_task', args, store)
        emit(events, 'tool_call', name='add_task', arguments=args, result=result,
             source='explicit_chat_command')
        task_attempts.append(result)
        if result.get('status') == 'success':
            task_changed = True
            task = result.get('task')
            if isinstance(task, dict) and 'id' in task and 'title' in task:
                confirmed_actions.append(('add_task', deepcopy(task)))
    elif direct_completion_id is not None:
        # Resolve the requested ID without writing; the UI will ask for consent.
        args = {'task_id': direct_completion_id}
        pending_action, error = _completion_proposal('mark_task_done', args, store)
        if error:
            completion_errors.append(error)
            result = {'status': 'error', 'message': error}
        else:
            result = {'status': 'confirmation_required', 'task': deepcopy(pending_action),
                      'message': 'No task changed. User confirmation is required.'}
        emit(events, 'task_completion_proposed', name='mark_task_done', arguments=args,
             result=result, source='explicit_chat_command')
    is_direct = direct_title is not None or direct_completion_id is not None
    for round_no in range(0 if is_direct else MAX_TOOL_ROUNDS + 1):
        # A final tool-free round allows an answer after the last tool round.
        offered_tools = tool_definitions() if allow_tools and round_no < MAX_TOOL_ROUNDS else []
        payload = {'model':model, 'messages':deepcopy(messages), 'stream':False, 'tools':offered_tools}
        emit(events, 'ollama_request', purpose='agent', payload=deepcopy(payload))
        try:
            response = client.chat(**payload)
            msg = to_dict(response.message)
            emit(events, 'ollama_response', purpose='agent', message=deepcopy(msg))
        except Exception as e:
            emit(events, 'ollama_error', error=f'{type(e).__name__}: {str(e)[:300]}')
            error_reply = ('Не вдалося отримати відповідь Ollama. '
                           'Перевір, чи запущений сервер і чи завантажено модель.')
            # Preserve actual search results if a later model round fails.
            if search_results or task_list_results:
                model_loop_failed = True
                answer = ''
                break
            # Actions can already be committed when a later model call fails.
            confirmed = _format_confirmed_task_actions(confirmed_actions)
            if confirmed:
                error_reply += '\n\nПідтверджені дії:\n' + confirmed
            if pending_action:
                error_reply += f"\n\nПозначити задачу #{pending_action['task_id']} «{pending_action['task_title']}» виконаною? Потрібне окреме підтвердження."
            return {'reply':error_reply,
            'pending_action':pending_action,
            'task_changed':task_changed,
            'completed_tasks': completed_tasks,
            'memory_saved':None,
            'retrieval_failed': retrieval_failed
            }
        calls = msg.get('tool_calls') or []
        if not calls:
            answer = (msg.get('content') or '').strip() or 'Модель не надала текстової відповіді. Спробуй переформулювати запит.'
            if _looks_like_textual_search_call(answer) and not re.search(r'\bjson\b', user_text, re.I):
                # A printed pseudo-call is not executable and must not be shown as a result.
                emit(events, 'textual_tool_call_guard', name='search_web')
                can_retry = (allow_tools and not search_results and round_no < MAX_TOOL_ROUNDS
                             and total_calls < MAX_TOOL_CALLS
                             and _recent_explicit_web_request(history, user_text))
                if can_retry:
                    result = _retry_structured_search(client, model, messages, store, events)
                    if result is not None:
                        search_results.append(result)
                    else:
                        malformed_search_unresolved = True
                elif not search_results:
                    malformed_search_unresolved = True
                answer = ''
            elif _looks_like_textual_tool_call(answer) and not re.search(r'\bjson\b', user_text, re.I):
                # A tool-shaped string is not a call; retry only once without tools.
                emit(events, 'textual_tool_call_guard', name='unregistered_or_generic')
                answer = _retry_textual_content(client, model, messages, events)
            break
        if not offered_tools:
            answer = 'Досягнуто ліміту кроків агента. Перевір стан задач перед повторною спробою.'
            break
        if (not isinstance(calls, list) or any(
            not isinstance(call, dict) or not isinstance(call.get('function'), dict)
            or not isinstance(call['function'].get('name'), str) for call in calls
        )):
            emit(events, 'tool_call_rejected', reason='invalid_call_shape')
            answer = 'Модель повернула некоректний виклик інструмента. Жоден виклик із цієї відповіді не виконано.'
            break
        # An unrequested write invalidates this model batch, before any call in
        # the batch executes. Give the model a bounded, tool-free recovery turn.
        write_names = ('add_task', 'mark_task_done', 'complete_task_by_title')
        requested_writes = [((call.get('function') or {}).get('name', ''))
                            for call in calls if isinstance(call, dict)]
        denied_writes = [name for name in requested_writes if name in write_names
                         and not _has_explicit_task_write_request(user_text, name)]
        if denied_writes:
            emit(events, 'task_action_blocked', names=denied_writes, reason='no_clear_write_request')
            skipped_search_in_batch = 'search_web' in requested_writes
            answer = _recover_without_actions(client, model, messages, events)
            break
        messages.append(msg)
        # Limit the number of actions even if the model emits many calls in one message.
        for call in calls:
            function = call.get('function') or {}
            name = function.get('name', '')
            args = function.get('arguments') or {}
            if pending_action:
                # Once a specific write is proposed, no later call in the same
                # model batch can act before the user has approved it.
                result = {'status':'error', 'message':'An action awaits confirmation; no further call was executed.'}
                emit(events, 'tool_call_rejected', name=name, arguments=args, result=result)
                if name == 'search_web':
                    skipped_search_in_batch = True
                messages.append({'role':'tool', 'tool_name':name, 'content':json.dumps(result, ensure_ascii=False)})
                continue
            if total_calls >= MAX_TOOL_CALLS:
                result = {'status':'error','message':'Tool call limit reached. No action executed.'}
                emit(events, 'tool_call_limit', name=name, arguments=args, result=result)
                if name == 'add_task':
                    task_proposal_errors.append('Досягнуто ліміту дій; додавання не запропоновано.')
                if name in ('mark_task_done', 'complete_task_by_title'):
                    completion_errors.append('Досягнуто ліміту дій; завершення не запропоновано.')
            else:
                total_calls += 1
                if name in ('mark_task_done', 'complete_task_by_title'):
                    proposal, error = _completion_proposal(name, args, store)
                    if proposal:
                        pending_action = proposal
                        result = {'status':'confirmation_required', 'task': deepcopy(proposal),
                                  'message':'No task changed. User confirmation is required.'}
                    else:
                        completion_errors.append(error)
                        result = {'status':'error', 'message':error}
                    emit(events, 'task_completion_proposed', name=name, arguments=args, result=result)
                elif name == 'add_task':
                    # The model can propose, but never insert, a task directly.
                    try:
                        data = SCHEMAS['add_task'].model_validate(args).model_dump()
                        title = data['title'].strip()
                        if not title:
                            raise ValueError('Empty task title')
                        pending_action = {'kind':'add_task', 'task_title':title}
                        result = {'status':'confirmation_required', 'task':deepcopy(pending_action),
                                  'message':'No task added. User confirmation is required.'}
                    except Exception:
                        result = {'status':'error', 'message':'Invalid task title.'}
                        task_proposal_errors.append('Не вдалося запропонувати задачу: перевір її назву.')
                    emit(events, 'task_addition_proposed', name=name, arguments=args, result=result)
                else:
                    result = execute_tool(name, args, store)
                    emit(events, 'tool_call', name=name, arguments=args, result=result)
            if name == 'search_web':
                search_results.append(result)
            elif name == 'list_tasks':
                task_list_results.append(deepcopy(result))
            messages.append({'role':'tool', 'tool_name':name, 'content':json.dumps(result, ensure_ascii=False)})
        if pending_action or completion_errors or task_proposal_errors:
            answer = ''
            break
    if answer is None: answer='Не вдалося завершити запит за дозволену кількість кроків.'

    # Rendering uses actual tool observations, not model-authored task states.
    evidence_state = TurnEvidence(
        task_list_results=task_list_results,
        model_loop_failed=model_loop_failed,
        search_results=search_results,
        malformed_search_unresolved=malformed_search_unresolved,
        confirmed_actions=confirmed_actions,
        task_attempts=task_attempts,
        completion_errors=completion_errors,
        task_proposal_errors=task_proposal_errors,
        pending_action=pending_action,
        is_direct=is_direct,
        skipped_search_in_batch=skipped_search_in_batch,
    )
    answer = render_turn_answer(client, model, profile, user_text, events, answer, evidence_state, hits=hits, intent=intent)

    memory_saved = None  # Kept for compatibility; the UI confirms writes.
    memory_proposal = propose_memory(client, model, user_text, events)
    return {
        'reply':answer,
        'pending_action':pending_action,
        'task_changed':task_changed,
        'completed_tasks': completed_tasks,
        'memory_saved':memory_saved,
        'memory_proposal':memory_proposal,
        'retrieval_failed': retrieval_failed}
