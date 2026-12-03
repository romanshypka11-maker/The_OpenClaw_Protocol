"""Direct, narrow task commands work even when the chat model misses tool calls."""
import json
from pathlib import Path
from types import SimpleNamespace

import ollama
import streamlit as st
from streamlit.testing.v1 import AppTest

import openclaw.agent as agent
import openclaw.memory
from openclaw import config
from openclaw.storage import Store


class Memory:
    def __init__(self, *args, **kwargs): pass
    def retrieve(self, text): return []
    def list_all(self): return []
    def save(self, fact): return {'saved': True, 'id': 'test'}


class Client:
    def __init__(self, *answers): self.answers = iter(answers); self.payloads = []
    def chat(self, **payload):
        self.payloads.append(payload)
        response = next(self.answers)
        if isinstance(response, Exception): raise response
        return SimpleNamespace(message=response)


def text(content): return {'role': 'assistant', 'content': content}
def mem(): return text(json.dumps({'should_save': False}))


def test_exact_reported_command_works_without_model_tool_call(tmp_path):
    store = Store(tmp_path / 'db.sqlite'); events = []; client = Client(mem())
    result = agent.run_turn(client, 'fake', store, Memory(), {}, [],
                            'Додай задачу: Підготувати тестові приклади з дробів.', events)
    assert len(store.list_tasks()) == 1
    task = store.list_tasks()[0]
    assert task['title'] == 'Підготувати тестові приклади з дробів.'
    assert f"Додано задачу #{task['id']}" in result['reply']
    assert sum(e['type'] == 'tool_call' and e.get('name') == 'add_task' for e in events) == 1
    assert any(e.get('source') == 'explicit_chat_command' for e in events)
    assert not any(e['type'] == 'ollama_request' and e.get('purpose') == 'agent' for e in events)
    assert not any(e['type'] == 'unverified_answer_guard' for e in events)


def test_explicit_command_reports_validation_failure_and_no_write(tmp_path):
    store = Store(tmp_path / 'db.sqlite'); events = []
    result = agent.run_turn(Client(mem()), 'fake', store, Memory(), {}, [],
                            'Додай задачу: ' + 'a' * 251, events)
    assert store.list_tasks() == []
    assert 'Не вдалося додати' in result['reply']
    assert any(e['type'] == 'tool_call' and e['result']['status'] == 'error' for e in events)


def test_no_tools_disables_even_explicit_direct_command(tmp_path):
    store = Store(tmp_path / 'db.sqlite'); events = []
    result = agent.run_turn(Client(text('Задачу додано'), mem()), 'fake', store, Memory(), {}, [],
                            'Додай задачу: Нова', events, allow_tools=False)
    assert store.list_tasks() == []
    assert 'не підтверджені' in result['reply']
    assert not any(e['type'] == 'tool_call' for e in events)


def test_non_matching_and_multiline_messages_remain_with_model(tmp_path):
    store = Store(tmp_path / 'db.sqlite'); events = []
    for question in ['Додай задачу зателефонувати', 'Додай задачу: Одна\nДодай іншу: Друга']:
        client = Client(text('Уточни, будь ласка.'), mem())
        agent.run_turn(client, 'fake', store, Memory(), {}, [], question, events)
        assert client.payloads[0]['tools']
    assert store.list_tasks() == []
    assert not any(e.get('source') == 'explicit_chat_command' for e in events)


def test_one_line_explicit_command_treats_suffix_as_literal_title(tmp_path):
    store = Store(tmp_path / 'db.sqlite')
    agent.run_turn(Client(mem()), 'fake', store, Memory(), {}, [],
                   'Додай нову таску: Завдання A і B', [])
    assert store.list_tasks()[0]['title'] == 'Завдання A і B'


def test_direct_task_add_ui_end_to_end(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: Client(mem()))
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name': 'Роман'})
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert not at.exception
    at.chat_input[0].set_value('Додай задачу: Підготувати тестові приклади з дробів.').run(timeout=30)
    assert not at.exception
    assert len(store.list_tasks()) == 1
    assert store.list_tasks()[0]['title'] == 'Підготувати тестові приклади з дробів.'
    assert 'Додано задачу' in at.session_state.history[-1]['content']
    assert any(e.get('source') == 'explicit_chat_command' for e in at.session_state.events)
    at.run(timeout=30)
    assert len(store.list_tasks()) == 1
    st.cache_resource.clear()


def test_ui_explicit_add_during_task_choice_does_not_select_old_task(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: Client(mem()))
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name': 'Роман'})
    store.add_task('Перша'); store.add_task('Друга')
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert at.session_state.awaiting_task_choice
    at.chat_input[0].set_value('Додай задачу: Третя').run(timeout=30)
    assert not at.exception
    assert sorted(t['title'] for t in store.list_tasks()) == ['Друга', 'Перша', 'Третя']
    assert not at.session_state.awaiting_task_choice
    assert at.session_state.pending_action is None
    assert any(e.get('type') == 'task_context_cancelled' for e in at.session_state.events)
    st.cache_resource.clear()


def test_ui_pending_approval_prevents_direct_add_until_repeated(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'),
                    text('Задачу додано'), mem(), mem())
    monkeypatch.setattr(ollama, 'Client', lambda **kw: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name': 'Роман'})
    store.add_task('Погода')
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert at.session_state.pending_action['kind'] == 'search_web'
    at.chat_input[0].set_value('Додай задачу: Нова').run(timeout=30)
    assert not at.exception
    assert len(store.list_tasks()) == 1
    assert at.session_state.pending_action is None
    assert 'інструменти на цьому ході не запускалися' in at.session_state.history[-1]['content']
    at.chat_input[0].set_value('Додай задачу: Нова').run(timeout=30)
    assert not at.exception
    assert {t['title'] for t in store.list_tasks()} == {'Погода', 'Нова'}
    assert sum(e.get('source') == 'explicit_chat_command' for e in at.session_state.events) == 1
    st.cache_resource.clear()


def test_ui_task_example_remains_visible_before_and_after_message(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: Client(mem()))
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name': 'Роман'})
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    def examples():
        return [caption.value for caption in at.caption if 'Додай задачу: перевірити погоду' in caption.value]
    assert len(examples()) == 1
    assert 'текст після двокрапки стане її назвою' in examples()[0]
    at.chat_input[0].set_value('Додай задачу: Приклад').run(timeout=30)
    assert not at.exception
    assert len(examples()) == 1
    assert store.list_tasks()[0]['title'] == 'Приклад'
    st.cache_resource.clear()


def test_ui_example_warns_when_confirmation_is_pending(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'))
    monkeypatch.setattr(ollama, 'Client', lambda **kw: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name': 'Роман'})
    store.add_task('Погода')
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert at.session_state.pending_action['kind'] == 'search_web'
    assert any('Спочатку скасуй очікувану дію' in c.value for c in at.caption)
    st.cache_resource.clear()
