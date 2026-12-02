"""SQLite is the authoritative store for tasks and profile settings."""
import sqlite3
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
