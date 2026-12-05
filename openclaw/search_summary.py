"""Bounded, tool-free summarization of untrusted search snippets."""
import json
import re
from copy import deepcopy
from urllib.parse import urlparse
from .events import emit, to_dict
from .prompts import SEARCH_SUMMARY_PROMPT

def _safe_search_url(value):
    """Render only ordinary HTTP(S) search URLs without embedded credentials."""
    url = str(value or '').strip()
    if len(url) > 2048 or any(ch.isspace() or ord(ch) < 32 or ch in '<>\\[]()"' for ch in url):
        return ''
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            return ''
    except ValueError:
        return ''
    return url


def _search_rows(results, limit=5):
    """Collect a bounded selection of real search hits for summary and source display."""
    rows = []
    for result in results:
        if not isinstance(result, dict) or result.get('status') != 'success':
            continue
        candidates = result.get('results')
        if not isinstance(candidates, list):
            continue
        for item in candidates:
            if not isinstance(item, dict):
                continue
            title = str(item.get('title') or '')[:250]
            snippet = str(item.get('snippet') or '')[:500]
            url = _safe_search_url(item.get('url'))
            if title or snippet or url:
                rows.append({'title':title, 'snippet':snippet, 'url':url})
            if len(rows) >= limit:
                return rows
    return rows


def _render_search_sources(rows):
    """Render source links only from validated tool results, not from model text."""
    links = []
    for row in rows:
        if row['url']:
            # Titles are third-party text and may themselves contain invented URLs.
            links.append(f"- Джерело {len(links) + 1}: {row['url']}")
    return ('Джерела з пошуку:\n' + '\n'.join(links) if links else
            'У результатах немає придатних посилань. Фрагменти доступні в Under the Hood.')


def summarize_search_results(client, model, question, results, events, profile=None):
    """Produce one tool-free model summary and deterministic source links.

    Snippets and output remain untrusted. Checks reject obvious links or
    pseudo-calls, not hallucinated numbers or all prompt-injection attempts.
    On failure, keep real source links visible and do not manufacture a summary.
    """
    rows = _search_rows(results)
    if not rows:
        return None
    source_text = _render_search_sources(rows)
    fallback = ('Пошук повернув результати, але модель не сформувала підсумок. '
                'Перевір джерела; повні фрагменти доступні в Under the Hood.\n\n' + source_text)
    if client is None or not model:
        emit(events, 'search_summary_failed', reason='model_unavailable')
        return fallback
    # Only persona and style are shared with the local summary model. Do not
    # forward user identity, profile details, chat history, memories or URLs.
    profile = profile if isinstance(profile, dict) else {}
    persona = {key: str(profile.get(key) or '')[:2000] for key in
               ('agent_name', 'agent_role', 'instructions')}
    data = {'question':str(question)[:2000], 'persona_and_style':persona, 'snippets':[
        {'title':row['title'], 'snippet':row['snippet']} for row in rows]}
    payload = {'model':model, 'messages':[{'role':'system','content':SEARCH_SUMMARY_PROMPT},
                                        {'role':'user','content':json.dumps(data,ensure_ascii=False)}],
               'stream':False, 'tools':[], 'options':{'temperature':0}}
    emit(events, 'ollama_request', purpose='search_summary', payload=deepcopy(payload))
    try:
        response = client.chat(**payload)
        message = to_dict(response.message)
        emit(events, 'ollama_response', purpose='search_summary', message=deepcopy(message))
        if message.get('tool_calls'):
            raise ValueError('Unexpected tool call in tool-free summary')
        content = message.get('content')
        if not isinstance(content, str) or not content.strip() or len(content) > 4000:
            raise ValueError('Empty or oversized summary')
        content = content.strip()
        if (content.startswith(('{', '[', '```'))
                or re.search(r'https?://|www\.|!\[|\]\s*\(|<\s*(?:a|img)\b|\[\s*\d+\s*\]', content, re.I)
                or re.search(r'\b(?:[a-z0-9-]+\.)+(?:com|org|net|ua|gov|edu|io)\b', content, re.I)
                or re.search(r'[\"\'](?:name|function)[\"\']\s*:', content, re.I)
                or re.search(r'\{\s*(?:snippet|title|url)\s*\}', content, re.I)):
            raise ValueError('Link, citation marker, placeholder or textual tool call in summary')
        emit(events, 'search_summary_ready', snippet_count=len(rows))
        return ('Підсумок моделі за пошуковими фрагментами (може містити помилки; '
                'перевір джерела, сторінки не відкривалися):\n\n' + content + '\n\n' + source_text)
    except Exception as exc:
        emit(events, 'search_summary_failed', reason='invalid_output_or_model_error',
             error=f'{type(exc).__name__}: {str(exc)[:300]}')
        return fallback
