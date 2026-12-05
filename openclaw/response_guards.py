"""Narrow checks for unsupported claims and textual pseudo-tool calls."""
import re
from .task_intent import _has_explicit_task_write_request

def _suspect_unverified_answer(user_text, answer):
    """Narrow heuristic for unverified action claims, not ordinary exercise text.

    This cannot detect every hallucinated action or fabricated fact. In
    particular, the word "завдання" may refer to an exercise rather than a
    stored to-do, so it is not sufficient evidence of a database claim.
    """
    user = user_text.casefold()
    text = answer.casefold()
    action = r'(?:додан|додав|додала|добавлен|створен|створив|створила|записан|added|created)'
    todo = r'(?:задач|таск|to[ -]?do|task|список справ|списку справ|дошк)'
    task_claim = bool(re.search(action + r'.{0,80}' + todo + '|' + todo + r'.{0,80}' + action, text, re.S))
    # A created math problem is not necessarily a database task. Only soften
    # this heuristic; it does not prove that an action claim is truthful.
    exercise_context = bool(re.search(r'(дроб|математ|приклад|вправ|алгебр|рівнян|fraction|exercise|\d+\s*/\s*\d+)', user + ' ' + text))
    board_reference = bool(re.search(r'(?:спис(?:ок|ку)\s+(?:справ|задач)|(?:у|в|до)\s+спис(?:ок|ку)|дошк|to[ -]?do|task\s+list)', text))
    if exercise_context and not board_reference and not _has_explicit_task_write_request(user_text, 'add_task'):
        task_claim = False
    short_add_claim = _has_explicit_task_write_request(user_text, 'add_task') and bool(re.search(action, text))
    completion = r'(?:завершен|виконан|закрит|позначен|completed|marked.{0,10}done)'
    completion_claim = bool(re.search(completion + r'.{0,80}' + todo + '|' + todo + r'.{0,80}' + completion, text, re.S))
    short_done_claim = _has_explicit_task_write_request(user_text, 'mark_task_done') and bool(re.search(completion, text))
    search_claim = bool(re.search(r'(результат.{0,20}пошук|пошуковий запит|пошук.{0,30}(викон|пров|заверш)|search results|https?://)', text, re.S))
    requested_search = bool(re.search(r'(знайди|знайти|пошукай|пошукати|пошук|шукай|погугл|search|find online|look up)', user))
    short_search_claim = requested_search and bool(re.search(r'(знайшов|знайшла|знайдено|i found)', text))
    if exercise_context and not re.search(r'(інтернет|онлайн|веб|пошук|шукай|online|search)', user):
        short_search_claim = False
    return task_claim or short_add_claim or completion_claim or short_done_claim or search_claim or short_search_claim


def _looks_like_textual_search_call(text):
    """Detect a common JSON-like search tool call printed as assistant prose.

    This is a narrow heuristic, not a parser or an authorization to execute it.
    """
    return bool(re.search(r"[\"']name[\"']\s*:\s*[\"']search_web[\"']", text, re.I))


def _looks_like_textual_tool_call(text):
    """Recognize a narrow JSON-like name plus arguments/parameters shape.

    This is only a heuristic: it never parses or executes the printed text and
    may miss other pseudo-call formats. Legitimate JSON requested by the user is
    handled separately by the caller.
    """
    return bool(re.search(r'[\"\']name[\"\']\s*:\s*[\"\'][^\"\']{1,120}[\"\']', text, re.I)
                and re.search(r'[\"\'](?:arguments|parameters)[\"\']\s*:', text, re.I))
