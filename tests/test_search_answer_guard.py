"""Offline regression tests for search failures, empty results and mixed tool actions."""
import json
from types import SimpleNamespace

import pytest

import openclaw.agent as agent
from openclaw.storage import Store
from openclaw.tools import execute_tool


class FakeMemory:
    """Keep tests independent of Ollama embeddings and ChromaDB."""
    def retrieve(self, text):
        return []

    def save(self, fact):
        return {'saved': True, 'id': 'test'}


class FakeClient:
    """Replay model responses without making network requests."""
    def __init__(self, *responses):
        self.responses = iter(responses)

    def chat(self, **payload):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(message=response)


def tool_call(name, arguments):
    return {'function': {'name': name, 'arguments': arguments}}


def model_calls(*calls):
    return {'role': 'assistant', 'content': '', 'tool_calls': list(calls)}


def model_text(text):
    return {'role': 'assistant', 'content': text}


def memory_decision():
    return model_text(json.dumps({'should_save': False}))


def run(client, store, events=None):
    if events is None:
        events = []
    return agent.run_turn(client, 'fake', store, FakeMemory(), {}, [],
                          'Знайди матеріали та виконай дію', events)


def install_search_responses(monkeypatch, responses):
    responses = iter(responses)

    def search(query):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    def dispatch(name, args, store):
        return execute_tool(name, args, store, search_fn=search)

    monkeypatch.setattr(agent, 'execute_tool', dispatch)


def test_search_error_suppresses_unconfirmed_claim(tmp_path, monkeypatch):
    install_search_responses(monkeypatch, [RuntimeError('offline')])
    client = FakeClient(model_calls(tool_call('search_web', {'query': 'тести'})),
                        model_text('Знайшов тести.'), memory_decision())
    events = []
    result = run(client, Store(tmp_path / 'db.sqlite3'), events)
    assert result['reply'] == 'Не вдалося виконати пошук. Спробуй ще раз пізніше.'
    assert 'Знайшов' not in result['reply']
    assert any(e['type'] == 'tool_call' and e['result']['status'] == 'error' for e in events)
    assert any(e['type'] == 'ollama_response' and e['message'].get('content') == 'Знайшов тести.' for e in events)
    assert any(e['type'] == 'search_answer_guard' and e['outcome'] == 'error' for e in events)


def test_successful_search_with_no_results_is_not_reported_as_failure(tmp_path, monkeypatch):
    install_search_responses(monkeypatch, [[]])
    events = []
    client = FakeClient(model_calls(tool_call('search_web', {'query': 'тести'})),
                        model_text('Я знайшов матеріали.'), memory_decision())
    result = run(client, Store(tmp_path / 'db.sqlite3'), events)
    assert result['reply'] == 'Пошук завершився, але результатів не знайдено.'
    assert any(e['type'] == 'search_answer_guard' and e['outcome'] == 'empty' for e in events)


def test_error_then_empty_mixed_outcome(tmp_path, monkeypatch):
    install_search_responses(monkeypatch, [TimeoutError('offline'), []])
    calls = model_calls(tool_call('search_web', {'query': 'один'}),
                        tool_call('search_web', {'query': 'два'}))
    events = []
    result = run(FakeClient(calls, model_text('Знайшов.'), memory_decision()),
                 Store(tmp_path / 'db.sqlite3'), events)
    assert 'частина пошуків завершилася помилкою' in result['reply']
    assert 'решта не повернула результатів' in result['reply']
    assert any(e['type'] == 'search_answer_guard' and e['outcome'] == 'error_and_empty' for e in events)


def test_later_successful_retry_renders_real_hits(tmp_path, monkeypatch):
    install_search_responses(monkeypatch, [TimeoutError('offline'),
        [{'title': 'Result', 'url': 'https://example.com', 'snippet': 'Data'}]])
    client = FakeClient(model_calls(tool_call('search_web', {'query': 'тести'})),
                        model_calls(tool_call('search_web', {'query': 'тести'})),
                        model_text('Знайшов результат.'), memory_decision())
    events = []
    result = run(client, Store(tmp_path / 'db.sqlite3'), events)
    assert 'https://example.com' in result['reply'] and 'Data' in result['reply']
    assert 'Знайшов результат.' not in result['reply']
    assert not any(e['type'] == 'search_answer_guard' for e in events)


def test_guard_keeps_confirmed_task_changes_in_mixed_request(tmp_path, monkeypatch):
    install_search_responses(monkeypatch, [TimeoutError('offline')])
    store = Store(tmp_path / 'db.sqlite3')
    existing = store.add_task('Попередня')
    calls = model_calls(tool_call('search_web', {'query': 'тести'}),
                        tool_call('add_task', {'title': 'Нова'}),
                        tool_call('mark_task_done', {'task_id': existing['id']}))
    events = []
    result = run(FakeClient(calls, model_text('Знайшов усі матеріали.'), memory_decision()), store, events)
    assert 'Не вдалося виконати пошук' in result['reply']
    assert 'Підтверджені дії:' in result['reply']
    assert 'Додано задачу #2 «Нова»' in result['reply']
    assert 'Позначити задачу #1 «Попередня» виконаною?' in result['reply']
    assert 'Знайшов усі' not in result['reply']
    assert result['completed_tasks'] == []
    assert result['pending_action']['task_id'] == existing['id']
    assert {t['title']: t['done'] for t in store.list_tasks()} == {'Нова': False, 'Попередня': False}


def test_successful_action_remains_visible_if_ollama_fails_afterwards(tmp_path):
    store = Store(tmp_path / 'db.sqlite3')
    client = FakeClient(model_calls(tool_call('add_task', {'title': 'Нова'})),
                        RuntimeError('Ollama offline'))
    result = run(client, store)
    assert 'Не вдалося отримати відповідь Ollama' in result['reply']
    assert 'Додано задачу #1 «Нова»' in result['reply']
    assert store.list_tasks()[0]['title'] == 'Нова'


def test_missing_search_call_triggers_unverified_guard(tmp_path):
    events = []
    client = FakeClient(model_text('Це звичайна відповідь.'), memory_decision())
    result = run(client, Store(tmp_path / 'db.sqlite3'), events)
    assert 'не підтверджені' in result['reply']
    assert any(e['type'] == 'unverified_answer_guard' for e in events)
    assert not any(e['type'] == 'search_answer_guard' for e in events)


def test_already_completed_task_is_not_claimed_as_new(tmp_path, monkeypatch):
    install_search_responses(monkeypatch, [TimeoutError('offline')])
    store = Store(tmp_path / 'db.sqlite3')
    task = store.add_task('Погода')
    store.mark_task_done(task['id'])
    calls = model_calls(tool_call('search_web', {'query': 'тести'}),
                        tool_call('mark_task_done', {'task_id': task['id']}))
    result = run(FakeClient(calls, model_text('Готово'), memory_decision()), store)
    assert 'не знайдено серед незавершених' in result['reply']
    assert result['pending_action'] is None
    assert result['completed_tasks'] == []


def test_ui_displays_guarded_answer_and_keeps_profile(tmp_path, monkeypatch):
    import ollama
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from openclaw import config
    import openclaw.memory

    class FakeUiMemory(FakeMemory):
        def __init__(self, *args, **kwargs):
            pass
        def list_all(self):
            return []

    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', FakeUiMemory)
    client = FakeClient(model_calls(tool_call('search_web', {'query': 'тести'})),
                        model_text('Знайшов тести.'), memory_decision())
    monkeypatch.setattr(ollama, 'Client', lambda **kwargs: client)
    install_search_responses(monkeypatch, [RuntimeError('offline')])
    store = Store(tmp_path / 'app.sqlite3')
    store.save_settings({'user_name': 'Роман', 'agent_name': 'Luma'})
    at = AppTest.from_file(str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
    assert not at.exception
    at.chat_input[0].set_value('Знайди тести').run(timeout=30)
    assert not at.exception
    assert 'Не вдалося виконати пошук' in at.session_state.history[-1]['content']
    assert 'Знайшов тести' not in at.session_state.history[-1]['content']
    assert any(event.get('type') == 'search_answer_guard' for event in at.session_state.events)
    assert store.get_settings()['user_name'] == 'Роман'
    st.cache_resource.clear()
