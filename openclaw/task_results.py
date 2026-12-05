"""Read-only task resolution and display of verified task observations."""
import html
import re
import unicodedata
from .tools import SCHEMAS

def _format_confirmed_task_actions(actions):
    """Render successful task changes from tool results, not model-generated text."""
    lines = []
    for name, task in actions:
        label = f"#{task['id']} «{task['title']}»"
        if name == 'add_task':
            lines.append(f"Додано задачу {label}.")
        elif task.get('already_done'):
            lines.append(f"Задача {label} вже була завершена.")
        else:
            lines.append(f"Завершено задачу {label}.")
    return "\n".join(lines)


def _normalize_title(value):
    """Use the same title normalization as the persistent task store."""
    return ' '.join(unicodedata.normalize('NFKC', value).split()).casefold()


def _completion_proposal(name, args, store):
    """Resolve one completion request without performing a database write."""
    try:
        data = SCHEMAS[name].model_validate(args).model_dump()
        with store._connect() as db:
            if name == 'mark_task_done':
                rows = db.execute('SELECT id, title, done FROM tasks WHERE id = ?',
                                  (data['task_id'],)).fetchall()
                rows = [row for row in rows if not row['done']]
            else:
                rows = db.execute('SELECT id, title, done FROM tasks WHERE done = 0').fetchall()
                rows = [row for row in rows if _normalize_title(row['title']) == _normalize_title(data['title'])]
        if len(rows) != 1:
            return None, 'Задачу не знайдено серед незавершених або є кілька збігів. Уточни ID на дошці.'
        row = rows[0]
        return {'kind': 'mark_task_done', 'task_id': row['id'], 'task_title': row['title']}, None
    except Exception:
        return None, 'Не вдалося перевірити задачу для завершення. Жодної зміни не виконано.'


def _render_task_snapshot(result):
    """Render only a validated list_tasks snapshot, without trusting model prose.

    SQLite currently returns at most 100 items. Counts therefore describe the
    snapshot, not necessarily every item in a larger database.
    """
    if not isinstance(result, dict) or result.get('status') != 'success':
        return 'Не вдалося прочитати список задач. Перевір дошку та журнал.'
    tasks = result.get('tasks')
    if not isinstance(tasks, list) or any(
        not isinstance(item, dict) or type(item.get('id')) is not int
        or item['id'] <= 0 or not isinstance(item.get('title'), str)
        or type(item.get('done')) is not bool for item in tasks
    ):
        return 'Інструмент повернув некоректний список задач. Перевір дошку та журнал.'
    if not tasks:
        return 'Список задач порожній (результат list_tasks).'

    def safe_title(value):
        # Neutralize HTML and Markdown so a task title cannot disguise a status.
        value = html.escape(' '.join(value.split()), quote=False)
        return re.sub(r'([\\`*_{}\[\]()#+.!|>~-])', r'\\\1', value)

    pending = [item for item in tasks if not item['done']]
    completed = [item for item in tasks if item['done']]
    lines = ['Список задач за результатом list_tasks (стан на момент читання):']
    for label, group in (('Незавершені', pending), ('Завершені', completed)):
        lines.append(f"\n{label}: {len(group)}")
        lines.extend(f"- #{item['id']} — {safe_title(item['title'])}" for item in group)
    if len(tasks) >= 100:
        lines.append('\nПоказано до 100 задач; старіші записи можуть не потрапити до списку.')
    return '\n'.join(lines)
