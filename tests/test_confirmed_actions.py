"""Regression tests for evidence-based answers and explicit completion consent."""
from pathlib import Path
from types import SimpleNamespace

import ollama
import streamlit as st
from streamlit.testing.v1 import AppTest

import openclaw.agent as agent
import openclaw.memory
import openclaw.task_proposals as proposals
from openclaw import config
from openclaw.storage import Store
from openclaw.tools import execute_tool


class FakeMemory:
    def __init__(self, *args, **kwargs): pass
    def list_all(self): return []
    def retrieve(self, text): return []
    def save(self, fact): return {'saved': True, 'id': 'fake'}


class Client:
    def __init__(self, *messages): self.messages = iter(messages); self.payloads = []
    def chat(self, **payload):
        self.payloads.append(payload)
        msg = next(self.messages)
        if isinstance(msg, Exception): raise msg
        return SimpleNamespace(message=msg)


def text(value): return {'role': 'assistant', 'content': value}
def call(name, args): return {'function': {'name': name, 'arguments': args}}
def calls(*values): return {'role': 'assistant', 'content': '', 'tool_calls': list(values)}
def mem(): return text('{"should_save":false}')


def run(client, store, question, events=None, **options):
    return agent.run_turn(client, 'fake', store, FakeMemory(), {}, [], question,
                          events if events is not None else [], **options)


def test_false_add_and_fake_search_are_not_shown_for_reported_case(tmp_path):
    store = Store(tmp_path / 'x.sqlite')
    events = []
    response = run(Client(text('Додана нова задача: "Підготувати сина до контрольної".'), mem()),
                   store, 'додай нову таску підготувати сина до контрольної', events)
    assert not store.list_tasks()
    assert 'не підтверджені' in response['reply']
    assert any(e['type'] == 'unverified_answer_guard' for e in events)
    response = run(Client(text('Результати пошуку: https://fake.example/tests'), mem()),
                   store, 'так', [])
    assert 'fake.example' not in response['reply']
    assert 'не підтверджені' in response['reply']


def test_successful_search_uses_tool_urls_not_model_output(tmp_path, monkeypatch):
    store = Store(tmp_path / 'x.sqlite')
    events = []
    def fake(name, args, store):
        assert name == 'search_web'
        return {'status': 'success', 'results': [
            {'title': 'Знайдено', 'url': 'https://source.example/page', 'snippet': 'Реальний фрагмент'}]}
    monkeypatch.setattr(agent, 'execute_tool', fake)
    result = run(Client(calls(call('search_web', {'query': 'тести дроби'})),
                        text('Результати: https://imaginary.example/something'),
                        text('Реальний фрагмент.'), mem()),
                 store, 'Знайди тести', events)
    assert 'https://source.example/page' in result['reply']
    assert 'Реальний фрагмент' in result['reply']
    assert 'imaginary.example' not in result['reply']
    assert any(e['type'] == 'tool_call' and e['name'] == 'search_web' for e in events)
    assert result['pending_action'] is None


def test_completion_by_id_does_not_write_before_approval(tmp_path):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Важлива')
    events = []
    result = run(Client(calls(call('mark_task_done', {'task_id': task['id']})), mem()),
                 store, 'Заверши задачу', events)
    assert not store.get_task(task['id'])['done']
    assert result['pending_action']['task_id'] == task['id']
    assert not any(e['type'] == 'tool_call' and e.get('name') == 'mark_task_done' for e in events)
    completion = proposals.execute_confirmed_action(result['pending_action'], store, events)
    assert completion['completed_task']['id'] == task['id']
    assert store.get_task(task['id'])['done']
    assert any(e['type'] == 'tool_call' and e.get('name') == 'mark_task_done' for e in events)


def test_title_duplicates_and_unknown_id_never_propose_or_complete(tmp_path):
    store = Store(tmp_path / 'x.sqlite')
    first = store.add_task('Погода'); store.add_task('ПОГОДА')
    for tool in [call('complete_task_by_title', {'title':'погода'}),
                 call('mark_task_done', {'task_id':999})]:
        result = run(Client(calls(tool), mem()), store, 'заверши задачу', [])
        assert result['pending_action'] is None
        assert 'Уточни ID' in result['reply']
    assert not store.get_task(first['id'])['done']


def test_confirmation_rejects_changed_title_atomically(tmp_path):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Погода')
    action = {'kind': 'mark_task_done', 'task_id':task['id'], 'task_title':task['title']}
    with store._connect() as db:
        db.execute('UPDATE tasks SET title=? WHERE id=?', ('Інша', task['id']))
    result = proposals.execute_confirmed_action(action, store, [])
    assert result['completed_task'] is None
    assert not store.get_task(task['id'])['done']


def test_older_task_over_100_can_be_confirmed(tmp_path):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Стара')
    for i in range(101): store.add_task(f'Нова {i}')
    result = run(Client(calls(call('mark_task_done', {'task_id':task['id']})), mem()),
                 store, 'Заверши задачу', [])
    assert result['pending_action']['task_id'] == task['id']
    assert proposals.execute_confirmed_action(result['pending_action'], store, [])['completed_task']['id'] == task['id']


def make_ui(tmp_path, monkeypatch, client, task_titles=()):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', FakeMemory)
    store = Store(tmp_path / 'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    for title in task_titles: store.add_task(title)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert not at.exception
    return at, store


def test_ui_edited_search_is_exactly_sent_by_button(tmp_path, monkeypatch):
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'))
    at, store = make_ui(tmp_path, monkeypatch, client, ['Погода'])
    sent = []
    def dispatch(name, args, store):
        sent.append((name, dict(args)))
        return execute_tool(name, args, store, search_fn=lambda query: [])
    monkeypatch.setattr(proposals, 'execute_tool', dispatch)
    next(x for x in at.text_input if x.label == 'Пошуковий запит').set_value('погода Київ 8 грудня')
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    assert sent == [('search_web', {'query':'погода Київ 8 грудня'})]
    assert not store.list_tasks()[0]['done']
    assert at.session_state.pending_action is None
    st.cache_resource.clear()


def test_ui_empty_search_does_not_consume_action(tmp_path, monkeypatch):
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'))
    at, store = make_ui(tmp_path, monkeypatch, client, ['Погода'])
    next(x for x in at.text_input if x.label == 'Пошуковий запит').set_value(' ')
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action['kind'] == 'search_web'
    assert not any(e['type'] == 'tool_call' and e.get('name') == 'search_web' for e in at.session_state.events)
    st.cache_resource.clear()


def test_ui_board_manual_add_and_completion_gate(tmp_path, monkeypatch):
    at, store = make_ui(tmp_path, monkeypatch, Client())
    next(x for x in at.text_input if x.label == 'Нова задача').set_value('Тестова задача')
    next(x for x in at.button if x.label == 'Додати задачу').click().run(timeout=30)
    assert not at.exception
    task = store.list_tasks()[0]; assert task['title'] == 'Тестова задача'
    at.button(key=f"complete_{task['id']}").click().run(timeout=30)
    assert not at.exception and not store.get_task(task['id'])['done']
    assert at.session_state.pending_action['kind'] == 'mark_task_done'
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception and store.get_task(task['id'])['done']
    st.cache_resource.clear()


def test_ui_chat_completion_waits_for_independent_approval(tmp_path, monkeypatch):
    # Start with no proactive boot proposal, then add a test task to the store.
    client = Client(calls(call('mark_task_done', {'task_id':1})), mem())
    at, store = make_ui(tmp_path, monkeypatch, client)
    task = store.add_task('Тест')
    at.chat_input[0].set_value('Познач задачу виконаною').run(timeout=30)
    assert not at.exception and not store.get_task(task['id'])['done']
    assert at.session_state.pending_action['task_id'] == task['id']
    at.chat_input[0].set_value('ні').run(timeout=30)
    assert not at.exception and not store.get_task(task['id'])['done']
    assert at.session_state.pending_action is None
    st.cache_resource.clear()


def test_false_completion_claim_is_not_displayed(tmp_path):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Погода')
    result = run(Client(text('Задачу успішно завершено.'), mem()), store, 'Заверши задачу', [])
    assert 'не підтверджені' in result['reply']
    assert not store.get_task(task['id'])['done']


def test_mixed_add_and_missing_search_reports_omission(tmp_path):
    store = Store(tmp_path / 'x.sqlite')
    result = run(Client(calls(call('add_task', {'title':'Нова'})), text('Все зроблено.'), mem()),
                 store, 'Додай задачу Нова та знайди матеріали', [])
    assert 'Додати до списку задачу «Нова»?' in result['reply']
    assert result['pending_action']['kind'] == 'add_task'
    assert store.list_tasks() == []
    assert 'Пошук у цьому повідомленні не виконувався' in result['reply']


def test_ui_edited_search_is_used_for_chat_confirmation(tmp_path, monkeypatch):
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'))
    at, store = make_ui(tmp_path, monkeypatch, client, ['Погода'])
    sent = []
    monkeypatch.setattr(proposals, 'execute_tool', lambda name, args, store:
        sent.append(dict(args)) or {'status':'success', 'results':[]})
    next(x for x in at.text_input if x.label == 'Пошуковий запит').set_value('погода Київ')
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception
    assert sent == [{'query':'погода Київ'}]
    st.cache_resource.clear()


def test_ui_new_request_invalidates_pending_and_cannot_fake_add(tmp_path, monkeypatch):
    client = Client(text('{"kind":"search","query":"погода Львів","message":""}'),
                    text('Додана нова задача: підготувати сина до контрольної'), mem())
    at, store = make_ui(tmp_path, monkeypatch, client, ['Погода'])
    at.chat_input[0].set_value('додай нову таску підготувати сина до контрольної').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action is None
    assert len(store.list_tasks()) == 1
    assert client.payloads[1]['tools'] == []
    assert 'не підтверджені' in at.session_state.history[-1]['content']
    assert 'Попередню пропозицію скасовано' in at.session_state.history[-1]['content']
    st.cache_resource.clear()


def test_atomic_completion_does_not_touch_changed_title_after_check(tmp_path, monkeypatch):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Початкова')
    action = {'kind':'mark_task_done', 'task_id':task['id'], 'task_title':task['title']}
    original = store.get_task
    def change_after_read(task_id):
        snapshot = original(task_id)
        with store._connect() as db:
            db.execute('UPDATE tasks SET title = ? WHERE id = ?', ('Змінена', task_id))
        return snapshot
    monkeypatch.setattr(store, 'get_task', change_after_read)
    result = proposals.execute_confirmed_action(action, store, [])
    assert result['completed_task'] is None
    assert not original(task['id'])['done']


def test_disabled_tools_reject_unexpected_completion(tmp_path):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Тест')
    events = []
    result = run(Client(calls(call('mark_task_done', {'task_id': task['id']})), mem()),
                 store, 'Привіт', events, allow_tools=False)
    assert not store.get_task(task['id'])['done']
    assert result['pending_action'] is None
    assert not any(e['type'] == 'tool_call' for e in events)


def test_proposal_text_cannot_pass_obvious_fake_search_as_verified(tmp_path):
    store = Store(tmp_path / 'x.sqlite'); task = store.add_task('Тести')
    client = Client(text('{"kind":"discuss","query":"","message":"Знайшла результати https://fake.example/"}'))
    events = []
    result = proposals.propose_task_help(client, 'fake', task, events)
    assert 'fake.example' not in result['message']
    assert result['pending_action'] is None
    assert any(e['type'] == 'unverified_answer_guard' for e in events)
