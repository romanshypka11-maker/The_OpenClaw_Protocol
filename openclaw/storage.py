"""SQLite is the authoritative store for tasks and profile settings."""
import sqlite3
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)')

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add_task(self, title):
        title = title.strip()
        if not title or len(title) > 250:
            raise ValueError('Назва задачі має містити від 1 до 250 символів.')
        with self._connect() as db:
            cur = db.execute('INSERT INTO tasks (title, created_at) VALUES (?, ?)', (title, datetime.now(timezone.utc).isoformat()))
            task_id = cur.lastrowid
        return {'id': task_id, 'title': title, 'done': False}

    def list_tasks(self, limit=100):
        with self._connect() as db:
            rows = db.execute('SELECT id, title, done, created_at FROM tasks ORDER BY done, id DESC LIMIT ?', (limit,)).fetchall()
        return [{**dict(row), 'done': bool(row['done'])} for row in rows]

    def get_task(self, task_id):
        """Read one task without the list view's 100-row limit."""
        with self._connect() as db:
            row = db.execute('SELECT id, title, done, created_at FROM tasks WHERE id = ?', (task_id,)).fetchone()
        return {**dict(row), 'done': bool(row['done'])} if row else None

    def complete_task_if_unchanged(self, task_id, expected_title):
        """Atomically complete only the exact unfinished task the user approved."""
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT id, title, done FROM tasks WHERE id = ?', (task_id,)).fetchone()
            if row is None or row['done'] or row['title'] != expected_title:
                return None
            db.execute('UPDATE tasks SET done = 1 WHERE id = ?', (task_id,))
            return {'id': row['id'], 'title': row['title'], 'done': True, 'already_done': False}

    def complete_task_by_title(self, title):
        """Complete one exact normalized title atomically; never guess between duplicates."""
        def normalize(value):
            return ' '.join(unicodedata.normalize('NFKC', value).split()).casefold()

        with self._connect() as db:
            # Match and update under one write lock, so duplicate checks cannot race a writer.
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute(
                'SELECT id, title, done FROM tasks WHERE done = 0 ORDER BY id DESC'
            ).fetchall()
            target = normalize(title)
            matches = [row for row in rows if normalize(row['title']) == target]
            if not matches:
                return {'status': 'error', 'message': (
                    'No unfinished task with that exact title was found. '
                    'Use list_tasks or ask for the exact title or ID.'
                )}
            if len(matches) > 1:
                return {
                    'status': 'error',
                    'message': 'Several unfinished tasks match. Ask the user to choose an ID.',
                    'candidates': [{'id': row['id'], 'title': row['title']} for row in matches[:10]],
                    'match_count': len(matches),
                }
            row = matches[0]
            db.execute('UPDATE tasks SET done = 1 WHERE id = ?', (row['id'],))
            return {'status': 'success', 'task': {
                'id': row['id'], 'title': row['title'], 'done': True, 'already_done': False,
            }}

    def mark_task_done(self, task_id):
        with self._connect() as db:
            row = db.execute('SELECT id, title, done FROM tasks WHERE id = ?', (task_id,)).fetchone()
            if row is None: return None
            db.execute('UPDATE tasks SET done = 1 WHERE id = ?', (task_id,))
        return {'id': row['id'], 'title': row['title'], 'done': True, 'already_done': bool(row['done'])}

    def get_settings(self):
        with self._connect() as db: return {r['key']: r['value'] for r in db.execute('SELECT key,value FROM settings')}

    def save_settings(self, values):
        with self._connect() as db:
            db.executemany('INSERT INTO settings(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', list(values.items()))
