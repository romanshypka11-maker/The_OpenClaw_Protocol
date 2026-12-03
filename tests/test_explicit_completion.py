"""Exact task-ID completion requests create proposals, not immediate writes."""
from pathlib import Path
from types import SimpleNamespace

import ollama
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import openclaw.agent as agent
import openclaw.memory
from openclaw import config
from openclaw.storage import Store
from openclaw.task_proposals import execute_confirmed_action


class Memory:
    def __init__(self, *args, **kwargs): pass
    def retrieve(self, text): return []
    def list_all(self): return []
    def save(self, fact): return {'saved': True, 'id': 'fake'}


class Client:
    def __init__(self, *answers): self.answers = iter(answers); self.payloads = []
    def chat(self, **payload):
        self.payloads.append(payload)
        return SimpleNamespace(message=next(self.answers))


def text(content): return {'role': 'assistant', 'content': content}
def mem(): return text('{"should_save":false}')


@pytest.mark.parametrize('command', ['заверши задачу #1', 'Заверши задачу #1',
                                     'Закрий таску #1.', 'заверши завдання #1!'])
def test_exact_command_proposes_only_then_user_confirms(tmp_path, command):
    store = Store(tmp_path / 'db.sqlite'); task = store.add_task('Важлива задача')
    events = []; client = Client(mem())
    result = agent.run_turn(client, 'fake', store, Memory(), {}, [], command, events)
    assert result['pending_action'] == {'kind':'mark_task_done', 'task_id':task['id'], 'task_title':task['title']}
    assert task['title'] in result['reply'] and 'Позначити' in result['reply']
    assert not store.get_task(task['id'])['done']
    assert result['completed_tasks'] == []
    assert any(e['type'] == 'task_completion_proposed' and e.get('source') == 'explicit_chat_command' for e in events)
    assert not any(e['type'] == 'tool_call' and e.get('name') == 'mark_task_done' for e in events)
    assert not any(e['type'] == 'ollama_request' and e.get('purpose') == 'agent' for e in events)
    outcome = execute_confirmed_action(result['pending_action'], store, events)
    assert outcome['completed_task']['id'] == task['id']
    assert store.get_task(task['id'])['done']
    assert any(e['type'] == 'tool_call' and e.get('name') == 'mark_task_done' for e in events)


def test_unknown_done_or_zero_id_do_not_create_pending(tmp_path):
    store = Store(tmp_path / 'db.sqlite'); task = store.add_task('Завершена')
    store.mark_task_done(task['id'])
    for command in ('Заверши задачу #999', 'Заверши задачу #1', 'Заверши задачу #0'):
        events = []
        result = agent.run_turn(Client(mem()), 'fake', store, Memory(), {}, [], command, events)
        assert result['pending_action'] is None
        assert not any(e['type'] == 'tool_call' and e.get('name') == 'mark_task_done' for e in events)
        assert any(e['type'] == 'task_completion_proposed' and e['result']['status'] == 'error' for e in events)


def test_no_tools_does_not_create_direct_completion_proposal(tmp_path):
    store = Store(tmp_path / 'db.sqlite'); task = store.add_task('Задача')
    events = []
    result = agent.run_turn(Client(text('Задачу завершено.'), mem()), 'fake', store, Memory(), {}, [],
                            'Заверши задачу #1', events, allow_tools=False)
    assert result['pending_action'] is None
    assert not store.get_task(task['id'])['done']
    assert not any(e['type'] in ('tool_call', 'task_completion_proposed') for e in events)


@pytest.mark.parametrize('command', ['Заверши задачу #1 та додай задачу',
                                     'Як завершити задачу #1?', 'Заверши задачу #1\nі #2'])
def test_other_text_is_not_silently_parsed_as_direct_command(command):
    assert agent.explicit_completion_id(command) is None


def test_ui_choice_then_direct_command_and_decline(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: Client(mem()))
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    one = store.add_task('Перша'); other = store.add_task('Друга')
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert at.session_state.awaiting_task_choice
    assert any('Заверши задачу #9' in c.value for c in at.caption)
    at.chat_input[0].set_value(f'заверши задачу #{one["id"]}').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action['task_id'] == one['id']
    assert not store.get_task(one['id'])['done'] and not store.get_task(other['id'])['done']
    at.button(key='cancel_pending_action').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_action is None
    assert not store.get_task(one['id'])['done']
    st.cache_resource.clear()


def test_ui_pending_search_cancels_first_before_completion_command(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'),
                    text('Задачу завершено.'), mem(), mem())
    monkeypatch.setattr(ollama, 'Client', lambda **kw: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    task = store.add_task('Погода')
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert at.session_state.pending_action['kind'] == 'search_web'
    at.chat_input[0].set_value('Заверши задачу #1').run(timeout=30)
    assert not at.exception and at.session_state.pending_action is None
    assert not store.get_task(task['id'])['done']
    at.chat_input[0].set_value('Заверши задачу #1').run(timeout=30)
    assert not at.exception and at.session_state.pending_action['kind'] == 'mark_task_done'
    assert not store.get_task(task['id'])['done']
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception and store.get_task(task['id'])['done']
    st.cache_resource.clear()
