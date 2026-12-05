"""Bounded recovery from malformed tool output or unrequested task actions."""
import re
from copy import deepcopy
from .config import MAX_HISTORY_MESSAGES
from .events import emit, to_dict
from .response_guards import _looks_like_textual_search_call, _looks_like_textual_tool_call


def _recover_without_actions(client, model, messages, events):
    """Give the model one tool-free chance to answer after an unrequested write.

    No model-proposed tools are executed or parsed from text. The original user
    turn is retained, without adding a synthetic user message or memory event.
    """
    retry_messages = deepcopy(messages)
    retry_messages[0]['content'] += (
        '\nThe previous proposed task-list change was not executed because the '
        'user did not clearly ask to change the to-do list. Respond to their actual '
        'request, using the conversation context. Creating math exercises or '
        'other content is not the same as saving a to-do. Generate the requested '
        'content directly when appropriate, or ask a concise clarification. '
        'You have no tools on this retry; do not claim to have changed tasks or '
        'searched the web.'
    )
    payload = {'model':model, 'messages':retry_messages, 'stream':False, 'tools':[]}
    emit(events, 'ollama_request', purpose='action_recovery', payload=deepcopy(payload))
    try:
        response = client.chat(**payload)
        message = to_dict(response.message)
        emit(events, 'ollama_response', purpose='action_recovery', message=deepcopy(message))
        if message.get('tool_calls'):
            raise ValueError('Unexpected tool call while tools are disabled.')
        content = (message.get('content') or '').strip()
        if not content:
            raise ValueError('Empty recovery response.')
        if _looks_like_textual_tool_call(content) or _looks_like_textual_search_call(content):
            raise ValueError('Textual pseudo-tool-call in recovery response.')
        return content
    except Exception as exc:
        emit(events, 'action_recovery_error', error=f'{type(exc).__name__}: {str(exc)[:300]}')
        return 'Не вдалося сформувати відповідь без зміни списку задач. Уточни, що саме потрібно.'


def _retry_textual_content(client, model, messages, events):
    """Try once without tools to answer the original request, never execute text."""
    retry_messages = deepcopy(messages)
    retry_messages[0]['content'] += (
        '\nThe previous assistant reply printed a tool-like object instead of '
        'answering. Do not execute or output that object. Respond directly to the '
        'user using the conversation context. If exercises were requested, write '
        'the exercises. Tools are disabled: do not claim actions or web search.'
    )
    payload = {'model':model, 'messages':retry_messages, 'stream':False, 'tools':[]}
    emit(events, 'ollama_request', purpose='textual_tool_recovery', payload=deepcopy(payload))
    try:
        response = client.chat(**payload)
        message = to_dict(response.message)
        emit(events, 'ollama_response', purpose='textual_tool_recovery', message=deepcopy(message))
        content = message.get('content')
        if message.get('tool_calls') or not isinstance(content, str) or not content.strip():
            raise ValueError('No usable tool-free response')
        content = content.strip()
        if _looks_like_textual_tool_call(content) or _looks_like_textual_search_call(content):
            raise ValueError('Repeated textual pseudo-call')
        return content
    except Exception as exc:
        emit(events, 'textual_tool_recovery_failed', error=f'{type(exc).__name__}: {str(exc)[:300]}')
        return 'Не вдалося сформувати відповідь. Спробуй переформулювати прохання.'


def _recent_explicit_web_request(history, user_text):
    """Conservatively recognize a recent explicit web request for one retry.

    The current message or the immediately preceding user request may contain
    the request. A prior request is used only after an assistant question, to
    support a brief clarification reply. This heuristic is not intent proof.
    """
    denied = re.compile(r"\b(?:не\s+(?:(?:треба|потрібно|хочу)\s+)?(?:шукай|шукати|шукайте|знаходь)|do\s+not\s+search|don't\s+search)\b", re.I)
    if denied.search(user_text) or user_text.strip().casefold() in ('ні', 'no', '/скасувати'):
        return False
    def explicitly_requests_web(value):
        verb = re.search(r'(знайди|знайти|пошукай|пошукати|шукай|погугл|search\s+for|look\s+up|find\s+online)', value, re.I)
        web = re.search(r'(інтернет|мереж|онлайн|internet|online|веб|\bweb\b|сайт)', value, re.I)
        return bool(verb and web and not denied.search(value))
    if explicitly_requests_web(user_text):
        return True
    if not history or history[-1].get('role') != 'assistant' or '?' not in str(history[-1].get('content', '')):
        return False
    # Do not treat a new question or obvious new instruction as a clarification.
    if ('?' in user_text or len(user_text) > 200 or
            re.match(r'\s*(додай|заверши|закрий|розкажи|поясни|напиши|зміни|create|add|explain)\b', user_text, re.I)):
        return False
    previous_user = next((str(m.get('content', '')) for m in reversed(history[-MAX_HISTORY_MESSAGES:])
                          if m.get('role') == 'user'), '')
    return explicitly_requests_web(previous_user)


def _retry_structured_search(client, model, messages, store, events, *, execute_tool, tool_definitions):
    """Make one model retry restricted to a single native search_web call.

    Never parse or execute the model's textual pseudo-call. Even if the model
    violates the tool list, reject all non-search or multiple tool calls.
    """
    search_tools = [tool for tool in tool_definitions()
                    if tool.get('function', {}).get('name') == 'search_web']
    retry_messages = deepcopy(messages)
    # Keep the actual last user message last, without inventing another user turn.
    retry_messages[0]['content'] += (
        '\nThe previous attempt was not a valid tool call. If the user requested a web search, '
        'use one native search_web function call with a relevant query. '
        'Do not output a tool call as plain text. Do not call other tools. '
        'If a query cannot be formed, respond without a tool call.'
    )
    payload = {'model': model, 'messages': retry_messages, 'stream': False, 'tools': search_tools}
    emit(events, 'ollama_request', purpose='search_tool_retry', payload=deepcopy(payload))
    try:
        response = client.chat(**payload)
        message = to_dict(response.message)
        emit(events, 'ollama_response', purpose='search_tool_retry', message=deepcopy(message))
    except Exception as exc:
        emit(events, 'search_tool_retry_failed', reason='ollama_error', error=f'{type(exc).__name__}: {str(exc)[:300]}')
        return None
    calls = message.get('tool_calls') or []
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        emit(events, 'search_tool_retry_failed', reason='expected_one_native_call')
        return None
    function = calls[0].get('function')
    if not isinstance(function, dict) or function.get('name') != 'search_web':
        emit(events, 'search_tool_retry_failed', reason='unapproved_tool')
        return None
    args = function.get('arguments')
    if not isinstance(args, dict):
        emit(events, 'search_tool_retry_failed', reason='invalid_arguments')
        return None
    result = execute_tool('search_web', args, store)
    emit(events, 'tool_call', name='search_web', arguments=deepcopy(args),
         result=result, source='search_tool_retry')
    return result
