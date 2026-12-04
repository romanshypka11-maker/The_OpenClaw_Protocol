"""Test task proposals and explicit confirmation without a live model or search."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openclaw.storage import Store
import openclaw.task_proposals as proposals
from openclaw.tools import execute_tool


class FakeClient:
    """Replay scripted responses while retaining the actual Ollama payloads."""
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.payloads = []

    def chat(self, **payload):
        self.payloads.append(payload)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(message={'role': 'assistant', 'content': json.dumps(answer, ensure_ascii=False)})


def task(store, title='Перевірити погоду у Львові завтра'):
    return store.add_task(title)


def test_proposal_is_tool_free_and_never_modifies_store(tmp_path):
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    client = FakeClient({'kind': 'search', 'query': 'погода Львів завтра', 'message': ''})
    events = []
    proposal = proposals.propose_task_help(client, 'fake', item, events)
    assert proposal['pending_action']['query'] == 'погода Львів завтра'
    assert 'відредагуй запит' in proposal['message']
    assert 'tools' not in client.payloads[0]
    assert store.list_tasks()[0]['done'] is False
    assert not any(e['type'] == 'tool_call' for e in events)
    assert any(e['type'] == 'task_proposal' and e['proposal_kind'] == 'search' for e in events)


@pytest.mark.parametrize('answer', [
    {'kind': 'search', 'query': '', 'message': ''},
    {'kind': 'search', 'query': 'abc', 'message': '', 'unexpected': True},
    {'kind': 'mark_task_done', 'query': '', 'message': ''},
    {'kind': 'clarify', 'query': '', 'message': ''},
])
def test_invalid_proposals_never_schedule_actions(tmp_path, answer):
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    events = []
    result = proposals.propose_task_help(FakeClient(answer), 'fake', item, events)
    assert result['pending_action'] is None
    assert result['clarification'] is None
    assert not store.list_tasks()[0]['done']
    assert any(e['type'] == 'task_proposal_error' for e in events)


def test_tool_call_from_proposal_model_is_rejected(tmp_path):
    class UnexpectedClient:
        def chat(self, **payload):
            return SimpleNamespace(message={'role': 'assistant', 'content': '',
                'tool_calls': [{'function': {'name': 'mark_task_done', 'arguments': {'task_id': 1}}}]})
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    events = []
    result = proposals.propose_task_help(UnexpectedClient(), 'fake', item, events)
    assert result['pending_action'] is None
    assert not store.list_tasks()[0]['done']
    assert any(e['type'] == 'task_proposal_error' for e in events)
    assert not any(e['type'] == 'tool_call' for e in events)


def test_search_and_completion_are_two_different_confirmations(tmp_path, monkeypatch):
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    events = []
    def dispatch(name, args, store):
        return execute_tool(name, args, store, search_fn=lambda q: [
            {'title': 'Прогноз', 'url': 'https://example.org/', 'snippet': 'Фрагмент'}])
    monkeypatch.setattr(proposals, 'execute_tool', dispatch)
    action = {'kind': 'search_web', 'task_id': item['id'], 'task_title': item['title'], 'query': 'погода Львів завтра'}
    class SummaryClient:
        def chat(self, **payload):
            assert payload['tools'] == []
            return SimpleNamespace(message={'role':'assistant','content':'Фрагмент'})
    result = proposals.execute_confirmed_action(action, store, events, client=SummaryClient(), model='fake')
    assert 'Фрагмент' in result['reply'] and 'https://example.org/' in result['reply']
    assert not store.list_tasks()[0]['done']
    assert result['next_action']['kind'] == 'mark_task_done'
    assert any(e['type'] == 'tool_call' and e['name'] == 'search_web' for e in events)
    result2 = proposals.execute_confirmed_action(result['next_action'], store, events)
    assert store.list_tasks()[0]['done']
    assert result2['completed_task']['id'] == item['id']
    assert any(e['type'] == 'tool_call' and e['name'] == 'mark_task_done' for e in events)


@pytest.mark.parametrize('kind', ['error', 'empty'])
def test_search_error_or_empty_never_proposes_completion(tmp_path, monkeypatch, kind):
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    def search(query):
        if kind == 'error':
            raise TimeoutError('offline')
        return []
    monkeypatch.setattr(proposals, 'execute_tool', lambda n, a, s: execute_tool(n, a, s, search_fn=search))
    action = {'kind':'search_web', 'task_id':item['id'], 'task_title':item['title'], 'query':'погода Львів'}
    result = proposals.execute_confirmed_action(action, store, [])
    assert result['next_action'] is None
    assert not store.list_tasks()[0]['done']
    assert ('не вдалося' if kind == 'error' else 'не знайдено') in result['reply'].casefold()


def test_stale_task_is_not_searched(tmp_path, monkeypatch):
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    store.mark_task_done(item['id'])
    monkeypatch.setattr(proposals, 'execute_tool', lambda *args: pytest.fail('must not execute'))
    action = {'kind':'search_web', 'task_id':item['id'], 'task_title':item['title'], 'query':'погода Львів'}
    events = []
    result = proposals.execute_confirmed_action(action, store, events)
    assert 'не виконано' in result['reply']
    assert result['next_action'] is None
    assert any(e['type'] == 'pending_action_rejected' for e in events)


def test_task_choice_is_validated_against_actual_options(tmp_path):
    store = Store(tmp_path / 'db.sqlite3')
    one, two = task(store, 'Перевірити погоду'), task(store, 'Співбесіда')
    events = []
    client = FakeClient({'task_id': one['id']}, {'task_id': 999})
    assert proposals.choose_task_from_message(client, 'fake', [one, two], 'почни з погоди', events)['id'] == one['id']
    assert proposals.choose_task_from_message(client, 'fake', [one, two], 'інше', events) is None
    assert all('tools' not in payload for payload in client.payloads)


def run_ui(tmp_path, monkeypatch, client, tasks):
    """Start Streamlit with a temporary database, a fake model and fake memory."""
    import ollama
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from openclaw import config
    import openclaw.memory

    class FakeMemory:
        def __init__(self, *args, **kwargs): pass
        def list_all(self): return []
        def retrieve(self, text): return []
        def save(self, fact): return {'saved': True, 'id': 'test'}

    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kwargs: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', FakeMemory)
    store = Store(tmp_path / 'app.sqlite3')
    store.save_settings({'user_name': 'Роман'})
    created = [store.add_task(title) for title in tasks]
    app_path = Path(__file__).resolve().parents[1] / 'app.py'
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception
    return at, store, created


def test_ui_two_tasks_choice_then_yes_search_then_yes_completion(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient(
        {'task_id': 1},
        {'kind':'search', 'query':'погода Львів завтра', 'message':''},
        {'kind':'discuss', 'query':'', 'message':'З чого хочеш почати підготовку?'},
    )
    at, store, created = run_ui(tmp_path, monkeypatch, client,
        ['Перевірити погоду', 'Підготуватися до співбесіди'])
    assert at.session_state.awaiting_task_choice
    assert 'Перевірити погоду' in at.session_state.history[-1]['content']
    calls = []
    def dispatch(name, args, store):
        calls.append((name, args))
        return execute_tool(name, args, store, search_fn=lambda q: [
            {'title':'Прогноз', 'url':'https://example.org/', 'snippet':'Погода'}])
    monkeypatch.setattr(proposals, 'execute_tool', dispatch)
    at.chat_input[0].set_value('почни з погоди').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action['task_id'] == created[0]['id']
    assert calls == [] and not any(t['done'] for t in store.list_tasks())
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception
    assert calls == [('search_web', {'query':'погода Львів завтра'})]
    assert not any(t['done'] for t in store.list_tasks())
    assert at.session_state.pending_action['kind'] == 'mark_task_done'
    assert 'Позначити цю задачу виконаною' in at.session_state.history[-1]['content']
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception
    assert {t['id']:t['done'] for t in store.list_tasks()} == {created[0]['id']:True, created[1]['id']:False}
    assert any(e['type'] == 'tool_call' and e.get('name') == 'mark_task_done' and e['result']['status'] == 'success' for e in at.session_state.events)
    assert at.session_state.pending_action is None
    st.cache_resource.clear()


def test_ui_single_task_asks_city_then_proposes_exact_query(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient(
        {'kind':'clarify', 'message':'Для якого міста та дати потрібен прогноз?', 'query':''},
        {'kind':'search', 'message':'', 'query':'погода Львів 4 грудня'},
    )
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Перевірити погоду для поїздки'])
    assert at.session_state.task_clarification['task_id'] == created[0]['id']
    assert at.session_state.pending_action is None
    assert 'міста' in at.session_state.history[-1]['content']
    at.chat_input[0].set_value('Львів, 4 грудня').run(timeout=30)
    assert not at.exception
    assert at.session_state.task_clarification is None
    assert at.session_state.pending_action['query'] == 'погода Львів 4 грудня'
    assert not store.list_tasks()[0]['done']
    assert not any(e['type'] == 'tool_call' for e in at.session_state.events)
    assert all('tools' not in payload for payload in client.payloads)
    st.cache_resource.clear()


def test_ui_no_cancels_and_does_not_execute(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient({'kind':'search', 'message':'', 'query':'погода Львів'})
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Перевірити погоду Львів'])
    assert at.session_state.pending_action is not None
    monkeypatch.setattr(proposals, 'execute_tool', lambda *a: pytest.fail('must not execute'))
    at.chat_input[0].set_value('ні').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action is None
    assert not store.list_tasks()[0]['done']
    assert 'не виконано' in at.session_state.history[-1]['content']
    st.cache_resource.clear()


def test_ui_two_tasks_yes_does_not_select_or_call_tools(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient()
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Погода', 'Співбесіда'])
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action is None
    assert 'Обери' in at.session_state.history[-1]['content']
    assert not client.payloads
    assert not any(t['done'] for t in store.list_tasks())
    st.cache_resource.clear()


def test_ambiguous_response_invalidates_search_and_disables_tools(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient(
        {'kind':'search', 'message':'', 'query':'погода Львів'},
        'Python — це мова програмування.',
        {'should_save': False},
    )
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Перевірити погоду Львів'])
    monkeypatch.setattr(proposals, 'execute_tool', lambda *a: pytest.fail('must not execute proposed action'))
    at.chat_input[0].set_value('Що таке Python?').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action is None
    assert client.payloads[1]['tools'] == []
    assert 'Попередню пропозицію скасовано' in at.session_state.history[-1]['content']
    assert not store.list_tasks()[0]['done']
    st.cache_resource.clear()


def test_ui_button_confirmation_executes_exact_query_once(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient({'kind':'search', 'message':'', 'query':'погода Львів'})
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Перевірити погоду Львів'])
    seen = []
    def dispatch(name, args, store):
        seen.append((name, args))
        return execute_tool(name, args, store, search_fn=lambda q: [])
    monkeypatch.setattr(proposals, 'execute_tool', dispatch)
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    assert seen == [('search_web', {'query':'погода Львів'})]
    assert at.session_state.pending_action is None
    assert not store.list_tasks()[0]['done']
    at.run(timeout=30)
    assert seen == [('search_web', {'query':'погода Львів'})]
    st.cache_resource.clear()


def test_prompt_no_tools_cannot_execute_unexpected_calls(tmp_path):
    import openclaw.agent as agent
    class MaliciousClient:
        def __init__(self): self.calls = 0
        def chat(self, **payload):
            self.calls += 1
            if self.calls == 1:
                assert payload['tools'] == []
                return SimpleNamespace(message={'role':'assistant','content':'',
                    'tool_calls':[{'function':{'name':'mark_task_done', 'arguments':{'task_id':1}}}]})
            return SimpleNamespace(message={'role':'assistant','content':'{"should_save":false}'})
    class Memory:
        def retrieve(self, text): return []
    store = Store(tmp_path / 'db.sqlite3')
    item = task(store)
    events = []
    result = agent.run_turn(MaliciousClient(), 'fake', store, Memory(), {}, [],
                            'Продовжимо', events, allow_tools=False)
    assert not store.list_tasks()[0]['done']
    assert result['completed_tasks'] == []
    assert not any(e['type'] == 'tool_call' for e in events)


def test_ambiguous_yes_allows_later_task_choice_without_action(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient({'task_id': 1}, {'kind':'search', 'message':'', 'query':'погода Львів'})
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Погода Львів', 'Співбесіда'])
    at.chat_input[0].set_value('так').run(timeout=30)
    assert at.session_state.awaiting_task_choice
    assert not client.payloads
    at.chat_input[0].set_value('почни з погоди').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action['kind'] == 'search_web'
    assert at.session_state.pending_action['task_id'] == created[0]['id']
    assert not any(event['type'] == 'tool_call' for event in at.session_state.events)
    st.cache_resource.clear()


def test_yes_during_clarification_is_not_consent(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient({'kind':'clarify', 'message':'Для якого міста?', 'query':''})
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Погода для поїздки'])
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action is None
    assert at.session_state.task_clarification is not None
    assert len(client.payloads) == 1
    assert not any(event['type'] == 'tool_call' for event in at.session_state.events)
    st.cache_resource.clear()


def test_search_empty_ui_never_prompts_completion(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient({'kind':'search', 'message':'', 'query':'погода Львів'})
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Погода Львів'])
    monkeypatch.setattr(proposals, 'execute_tool', lambda n, a, s: execute_tool(n, a, s, search_fn=lambda q: []))
    at.chat_input[0].set_value('так').run(timeout=30)
    assert at.session_state.pending_action is None
    assert 'не знайдено' in at.session_state.history[-1]['content']
    assert not store.list_tasks()[0]['done']
    st.cache_resource.clear()


def test_multiple_clarification_turns_keep_bounded_user_details(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient(
        {'kind':'clarify', 'message':'Яке місто?', 'query':''},
        {'kind':'clarify', 'message':'На яку дату?', 'query':''},
        {'kind':'search', 'message':'', 'query':'погода Львів 4 грудня'},
    )
    at, store, _ = run_ui(tmp_path, monkeypatch, client, ['Погода для поїздки'])
    at.chat_input[0].set_value('Львів').run(timeout=30)
    assert not at.exception
    assert at.session_state.task_clarification['details'] == ['Львів']
    at.chat_input[0].set_value('4 грудня').run(timeout=30)
    assert not at.exception
    prompt_data = json.loads(client.payloads[-1]['messages'][1]['content'])
    assert prompt_data['user_replies'] == ['Львів', '4 грудня']
    assert at.session_state.pending_action['query'] == 'погода Львів 4 грудня'
    assert not any(event['type'] == 'tool_call' for event in at.session_state.events)
    st.cache_resource.clear()


def test_board_selection_makes_proposal_without_executing_tool(tmp_path, monkeypatch):
    import streamlit as st
    client = FakeClient({'kind':'search', 'message':'', 'query':'погода у Львові'})
    at, store, created = run_ui(tmp_path, monkeypatch, client, ['Погода Львів', 'Співбесіда'])
    at.selectbox[0].select(created[0]['id']).run(timeout=30)
    next(button for button in at.button if button.label == 'Попросити допомогу').click().run(timeout=30)
    assert not at.exception
    assert at.session_state.pending_action['task_id'] == created[0]['id']
    assert at.session_state.pending_action['query'] == 'погода у Львові'
    assert not any(event['type'] == 'tool_call' for event in at.session_state.events)
    assert not any(t['done'] for t in store.list_tasks())
    st.cache_resource.clear()
