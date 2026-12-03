"""Exercise readable task-board button labels and preserved confirmation behavior."""
import ast
from pathlib import Path
from types import SimpleNamespace

import ollama
import streamlit as st
from streamlit.testing.v1 import AppTest

import openclaw.memory
from openclaw import config
from openclaw.storage import Store


class Memory:
    def __init__(self, *args, **kwargs): pass
    def retrieve(self, text): return []
    def list_all(self): return []
    def save(self, fact): return {'saved': True, 'id': 'test'}


class Client:
    def chat(self, **payload):
        return SimpleNamespace(message={'role':'assistant', 'content':'{"kind":"discuss","message":"Що далі?","query":""}'})


def test_board_uses_full_width_buttons_and_still_requires_confirmation(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: Client())
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    first = store.add_task('Підготувати тестові приклади з дробів')
    second = store.add_task('Підготувати презентацію для бази даних')
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run(timeout=30)
    assert not at.exception
    first_button = at.button(key=f"complete_{first['id']}")
    second_button = at.button(key=f"complete_{second['id']}")
    assert first_button.label == 'Завершити' and second_button.label == 'Завершити'
    tree = ast.parse((Path(__file__).resolve().parents[1] / 'app.py').read_text())
    task_buttons = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == 'button'
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == 'Завершити']
    assert len(task_buttons) == 1
    assert any(kw.arg == 'use_container_width' and isinstance(kw.value, ast.Constant)
               and kw.value.value is True for kw in task_buttons[0].keywords)
    first_button.click().run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action['task_id'] == first['id']
    assert not store.get_task(first['id'])['done'] and not store.get_task(second['id'])['done']
    at.button(key='cancel_pending_action').click().run(timeout=30)
    assert at.session_state.pending_action is None
    assert not store.get_task(first['id'])['done']
    st.cache_resource.clear()
