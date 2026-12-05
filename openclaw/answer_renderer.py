"""Compose the final response from tool evidence, never inventing tool outcomes."""
import re
from dataclasses import dataclass
from typing import Any
from .events import emit
from .task_intent import _has_explicit_task_write_request
from .response_guards import _suspect_unverified_answer
from .task_results import _format_confirmed_task_actions, _render_task_snapshot
from .search_summary import _search_rows, summarize_search_results


@dataclass
class TurnEvidence:
    """Snapshot of observations and pending actions produced by one agent turn."""
    task_list_results: list
    model_loop_failed: bool
    search_results: list
    malformed_search_unresolved: bool
    confirmed_actions: list
    task_attempts: list
    completion_errors: list
    task_proposal_errors: list
    pending_action: Any
    is_direct: bool
    skipped_search_in_batch: bool


def render_turn_answer(client, model, profile, user_text, events, answer, evidence_state):
    """Build the displayed answer from confirmed observations and guarded prose."""
    task_list_results = evidence_state.task_list_results
    model_loop_failed = evidence_state.model_loop_failed
    search_results = evidence_state.search_results
    malformed_search_unresolved = evidence_state.malformed_search_unresolved
    confirmed_actions = evidence_state.confirmed_actions
    task_attempts = evidence_state.task_attempts
    completion_errors = evidence_state.completion_errors
    task_proposal_errors = evidence_state.task_proposal_errors
    pending_action = evidence_state.pending_action
    is_direct = evidence_state.is_direct
    skipped_search_in_batch = evidence_state.skipped_search_in_batch
    # Search summaries are model-generated and can be inaccurate; the source list
    # and action status are built from tool results by Python, never by the model.
    evidence = []
    if task_list_results:
        # The latest observation is authoritative even when it failed; do not
        # display a stale earlier list or the model's potentially wrong statuses.
        evidence.append(_render_task_snapshot(task_list_results[-1]))
        if model_loop_failed:
            evidence.append('Не вдалося отримати подальшу відповідь моделі.')
        emit(events, 'task_list_rendered', status=task_list_results[-1].get('status') if isinstance(task_list_results[-1], dict) else 'invalid')
    if search_results:
        successful = bool(_search_rows(search_results))
        if successful:
            # The model sees snippets only. Python alone chooses the displayed source links.
            summary_client = None if model_loop_failed else client
            evidence.append(summarize_search_results(summary_client, model, user_text, search_results, events, profile=profile))
            if any(item.get('status') != 'success' for item in search_results):
                evidence.append('Деякі пошукові запити завершилися помилкою.')
        else:
            has_error = any(item.get('status') != 'success' for item in search_results)
            has_empty = any(item.get('status') == 'success' for item in search_results)
            if has_error and has_empty:
                outcome = 'error_and_empty'
                evidence.append('Не вдалося отримати результати: частина пошуків завершилася помилкою, а решта не повернула результатів.')
            elif has_error:
                outcome = 'error'
                evidence.append('Не вдалося виконати пошук. Спробуй ще раз пізніше.')
            else:
                outcome = 'empty'
                evidence.append('Пошук завершився, але результатів не знайдено.')
            emit(events, 'search_answer_guard', outcome=outcome,
                 search_attempts=len(search_results), confirmed_task_actions=len(confirmed_actions))
    if malformed_search_unresolved:
        evidence.append('Модель не сформувала коректний виклик пошуку. Пошук не виконано; спробуй переформулювати запит.')
    if confirmed_actions:
        evidence.append('Підтверджені дії:\n' + _format_confirmed_task_actions(confirmed_actions))
    if any(item.get('status') != 'success' for item in task_attempts):
        evidence.append('Не вдалося додати одну чи більше задач. Перевір дошку та журнал перед повторною спробою.')
    if completion_errors:
        evidence.extend(completion_errors)
    if task_proposal_errors:
        evidence.extend(task_proposal_errors)
    if pending_action and pending_action['kind'] == 'add_task':
        evidence.append(f"Додати до списку задачу «{pending_action['task_title']}»? Напиши «так» або натисни «Підтвердити додавання».")
    elif pending_action:
        evidence.append(f"Позначити задачу #{pending_action['task_id']} «{pending_action['task_title']}» виконаною? Напиши «так» або натисни «Позначити виконаною».")
    if evidence:
        # Do not silently imply that an additional requested action also happened.
        user_lower = user_text.casefold()
        if not is_direct and not search_results and not malformed_search_unresolved and re.search(r'(знайди|знайти|пошукай|пошукати|пошук|погугл|search|find online|look up)', user_lower):
            evidence.append('Пошук у цьому повідомленні не виконувався.')
        if not task_attempts and not pending_action and _has_explicit_task_write_request(user_text, 'add_task'):
            evidence.append('Додавання задачі в цьому повідомленні не підтверджено.')
        answer = '\n\n'.join(evidence)
    elif _suspect_unverified_answer(user_text, answer):
        answer = ('Дія або результати не підтверджені інструментом у цьому повідомленні. '
                  'Перевір дошку й журнал; за потреби повтори прохання або додай задачу вручну.')
        emit(events, 'unverified_answer_guard', reason='possible_action_claim_or_request')
    if skipped_search_in_batch and not search_results:
        answer += '\n\nПошук у цьому повідомленні не виконувався.'

    return answer
