"""Conservative task-write recognition and direct chat command parsing.

These heuristics are not semantic classifiers or authorization on their own.
"""
import re

def _has_explicit_task_write_request(text, action):
    """Conservatively recognize language about saving or completing a to-do.

    This is not a semantic classifier. A matching model-proposed write still
    requires user confirmation. Unrecognized requests are handled without writes.
    """
    value = text.casefold()
    if action == 'add_task':
        verb = r'(?:додай|добав|створи|запиши|занеси|add|create)'
        target = r'(?:задач|таск|to[ -]?do|список\s+справ|списку\s+справ|дошк)'
        if not re.search(verb + r'.{0,90}' + target, value, re.S):
            return False
        exercise = re.search(r'(дроб|математ|приклад|вправ|алгебр|рівнян|fraction|exercise)', value)
        board = re.search(r'(спис(?:ок|ку)|дошк|to[ -]?do|task\s+list)', value)
        if exercise and not board and not re.search(r'(додай|добав|запиши|занеси|add)', value):
            return False
        return True
    if action in ('mark_task_done', 'complete_task_by_title'):
        return bool(re.search(r'(?:заверши|завершити|закрий|закрити|познач|виконав|виконала|completed|complete|mark.{0,10}done)', value))
    return False


def explicit_task_title(message):
    """Parse a single literal task after an explicit colon command.

    Only one-line, direct imperative commands qualify. The suffix is treated as
    the literal title, not as another instruction or a model-inferred task.
    """
    match = re.fullmatch(
        r'[ \t]*(?:додай|add)[ \t]+(?:(?:нову|new)[ \t]+)?'
        r'(?:задачу|таску|завдання|task)[ \t]*:[ \t]*([^\r\n]*)',
        message, flags=re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def explicit_completion_id(message):
    """Parse one explicit, unambiguous completion command containing a task ID.

    Parsing is not confirmation: an existing unfinished task must still be
    displayed and explicitly approved before any database update.
    """
    match = re.fullmatch(
        r'[ \t]*(?:заверши|закрий)[ \t]+(?:задачу|таску|завдання)'
        r'[ \t]+#([0-9]{1,19})[ \t]*[.!]?[ \t]*',
        message, flags=re.IGNORECASE,
    )
    return int(match.group(1)) if match else None
