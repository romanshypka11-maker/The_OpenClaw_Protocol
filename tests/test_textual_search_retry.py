"""Bounded native-tool retry for model-generated textual search pseudo-calls."""
from pathlib import Path
from types import SimpleNamespace

import ollama
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import openclaw.agent as agent
import openclaw.memory
import openclaw.task_proposals as proposals
from openclaw import config
from openclaw.storage import Store


class Memory:
    def __init__(self, *args, **kwargs): pass
    def retrieve(self, text): return []
    def list_all(self): return []
    def save(self, fact): return {'saved': True, 'id': 'test'}


class Client:
    def __init__(self, *messages): self.messages = iter(messages); self.payloads = []
    def chat(self, **payload):
        self.payloads.append(payload)
        result = next(self.messages)
        if isinstance(result, Exception): raise result
        return SimpleNamespace(message=result)


def text(content): return {'role': 'assistant', 'content': content}
def memory(): return text('{"should_save":false}')
def tool(name, arguments): return {'function': {'name': name, 'arguments': arguments}}
def calls(*items): return {'role':'assistant', 'content':'', 'tool_calls': list(items)}


MALFORMED = 'søkerебут{"name": "search_web", "arguments": {"query": "RAW_DO_NOT_EXECUTE"}}'
HISTORY = [
    {'role':'user', 'content':'Знайди в інтернеті українські тести з математики для 7 класу на тему дробів.'},
    {'role':'assistant', 'content':'Які типи завдань вас цікавлять?'},
]


def run(client, store, events, user='додавання дробів', history=HISTORY, **kwargs):
    return agent.run_turn(client, 'fake', store, Memory(), {}, history, user, events, **kwargs)


def test_actual_reported_case_retries_native_call_only_and_renders_tool_results(tmp_path, monkeypatch):
    store = Store(tmp_path / 'db.sqlite'); seen = []; events = []
    def dispatch(name, args, store):
        seen.append((name, args))
        return {'status':'success', 'results':[{'title':'Матеріали', 'url':'https://example.org/tests', 'snippet':'Додавання дробів'}]}
    monkeypatch.setattr(agent, 'execute_tool', dispatch)
    client = Client(text(MALFORMED), calls(tool('search_web', {'query':'тести з додавання дробів'})), text('Знайдено матеріали з дробів.'), memory())
    result = run(client, store, events)
    assert seen == [('search_web', {'query':'тести з додавання дробів'})]
    assert 'RAW_DO_NOT_EXECUTE' not in result['reply'] and 'søker' not in result['reply']
    assert 'https://example.org/tests' in result['reply']
    retry = client.payloads[1]
    assert [t['function']['name'] for t in retry['tools']] == ['search_web']
    assert retry['messages'][-1]['role'] == 'user'
    assert retry['messages'][-1]['content'] == 'додавання дробів'
    assert 'previous attempt was not a valid tool call' in retry['messages'][0]['content']
    assert MALFORMED not in str(retry['messages'])
    assert any(e['type'] == 'textual_tool_call_guard' for e in events)
    assert any(e['type'] == 'tool_call' and e.get('source') == 'search_tool_retry' for e in events)
    assert len(client.payloads) == 4  # initial, native retry, summary, memory decision


def test_second_textual_call_fails_cleanly_without_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('raw text must never run'))
    events = []; client = Client(text(MALFORMED), text(MALFORMED), memory())
    result = run(client, Store(tmp_path/'db.sqlite'), events)
    assert 'коректний виклик пошуку' in result['reply'] and 'не виконано' in result['reply']
    assert 'RAW_DO_NOT_EXECUTE' not in result['reply']
    assert sum(e.get('purpose') == 'search_tool_retry' and e['type'] == 'ollama_request' for e in events) == 1
    assert not any(e['type'] == 'tool_call' for e in events)


@pytest.mark.parametrize('retry', [
    calls(tool('mark_task_done', {'task_id':1})),
    calls(tool('search_web', {'query':'дані'}), tool('add_task', {'title':'Непрохана'})),
    calls(tool('search_web', 'not structured arguments')),
    text('Можу пошукати.'),
    RuntimeError('offline'),
])
def test_wrong_native_calls_or_error_are_rejected(tmp_path, monkeypatch, retry):
    store = Store(tmp_path/'db.sqlite'); task = store.add_task('Важлива')
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('disallowed call'))
    events = []
    result = run(Client(text(MALFORMED), retry, memory()), store, events)
    assert 'Пошук не виконано' in result['reply']
    assert not store.get_task(task['id'])['done'] and len(store.list_tasks()) == 1
    assert not any(e['type'] == 'tool_call' for e in events)
    assert any(e['type'] == 'search_tool_retry_failed' for e in events)


@pytest.mark.parametrize('history,user,allow_tools', [
    ([], 'Привіт', True),
    (HISTORY, 'Не шукай, дякую', True),
    (HISTORY, 'додавання дробів', False),
    ([], 'Знайди тести на дроби', True),  # no explicit external-web cue: fail closed
])
def test_no_unambiguous_web_request_or_disabled_tools_skips_retry(tmp_path, monkeypatch, history, user, allow_tools):
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('must not execute'))
    events = []; client = Client(text(MALFORMED), memory())
    result = run(client, Store(tmp_path/'db.sqlite'), events, user=user, history=history, allow_tools=allow_tools)
    assert 'Пошук не виконано' in result['reply']
    assert not any(e.get('purpose') == 'search_tool_retry' for e in events)
    assert not any(e['type'] == 'tool_call' for e in events)


@pytest.mark.parametrize('search_result, expected', [
    ({'status':'success', 'results':[]}, 'результатів не знайдено'),
    ({'status':'error', 'message':'offline'}, 'Не вдалося виконати пошук'),
])
def test_native_retry_empty_or_error_is_honest(tmp_path, monkeypatch, search_result, expected):
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: search_result)
    result = run(Client(text(MALFORMED), calls(tool('search_web', {'query':'дроби'})), memory()),
                 Store(tmp_path/'db.sqlite'), [])
    assert expected in result['reply']
    assert 'RAW_DO_NOT_EXECUTE' not in result['reply']


def test_prior_real_search_is_not_retried(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(agent, 'execute_tool', lambda n, a, s: seen.append(a) or
                        {'status':'success', 'results':[{'title':'T', 'url':'https://example.org/', 'snippet':'S'}]})
    events=[]; client=Client(calls(tool('search_web', {'query':'перший запит'})), text(MALFORMED), memory())
    result = run(client, Store(tmp_path/'db.sqlite'), events)
    assert len(seen) == 1 and 'https://example.org/' in result['reply']
    assert not any(e.get('purpose') == 'search_tool_retry' for e in events)


def test_proactive_text_pseudocall_is_suppressed_without_running_tools(tmp_path):
    import json
    store=Store(tmp_path/'db.sqlite'); task=store.add_task('Тести')
    proposal = json.dumps({'kind':'discuss', 'query':'', 'message':MALFORMED})
    events=[]; client=Client(text(proposal))
    result=proposals.propose_task_help(client, 'fake', task, events)
    assert result['pending_action'] is None
    assert 'RAW_DO_NOT_EXECUTE' not in result['message']
    assert any(e['type'] == 'unverified_answer_guard' for e in events)
    assert not any(e['type'] == 'tool_call' for e in events)


def test_ui_clarification_then_retry_shows_real_result(tmp_path, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    client=Client(text(MALFORMED), calls(tool('search_web', {'query':'додавання дробів 7 клас'})), text('Матеріали з дробів.'), memory())
    monkeypatch.setattr(ollama, 'Client', lambda **kwargs: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    monkeypatch.setattr(agent, 'execute_tool', lambda n,a,s: {'status':'success',
        'results':[{'title':'Матеріал', 'url':'https://example.org/test', 'snippet':'Дроби'}]})
    store=Store(tmp_path/'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run(timeout=30)
    at.session_state.history = list(HISTORY)
    at.chat_input[0].set_value('додавання дробів').run(timeout=30)
    assert not at.exception
    assert 'https://example.org/test' in at.session_state.history[-1]['content']
    assert 'RAW_DO_NOT_EXECUTE' not in at.session_state.history[-1]['content']
    assert any(e.get('source') == 'search_tool_retry' for e in at.session_state.events)
    st.cache_resource.clear()


def test_retry_respects_tool_call_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, 'MAX_TOOL_CALLS', 0)
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('call budget exceeded'))
    events=[]; client=Client(text(MALFORMED), memory())
    result=run(client, Store(tmp_path/'db.sqlite'), events)
    assert 'Пошук не виконано' in result['reply']
    assert not any(e.get('purpose') == 'search_tool_retry' for e in events)


def test_retry_allows_a_current_explicit_internet_search(tmp_path, monkeypatch):
    seen=[]
    monkeypatch.setattr(agent, 'execute_tool', lambda n,a,s: seen.append(a) or {'status':'success','results':[]})
    events=[]; client=Client(text(MALFORMED), calls(tool('search_web', {'query':'математика'})), memory())
    result=run(client, Store(tmp_path/'db.sqlite'), events, user='Знайди в інтернеті тести з математики', history=[])
    assert seen == [{'query':'математика'}]
    assert 'результатів не знайдено' in result['reply']


@pytest.mark.parametrize('answer', ['не треба шукати', 'не потрібно шукати', 'ні', '/скасувати'])
def test_negative_clarification_does_not_trigger_retry(tmp_path, monkeypatch, answer):
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('declined request'))
    events=[]
    result=run(Client(text(MALFORMED), memory()), Store(tmp_path/'db.sqlite'), events, user=answer)
    assert 'Пошук не виконано' in result['reply']
    assert not any(e.get('purpose') == 'search_tool_retry' for e in events)


def test_new_question_is_not_treated_as_consent_for_previous_search(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('changed topic'))
    events=[]
    run(Client(text(MALFORMED), memory()), Store(tmp_path/'db.sqlite'), events,
        user='Яка погода в Словаччині?')
    assert not any(e.get('purpose') == 'search_tool_retry' for e in events)


def test_search_web_code_reference_is_not_explicit_internet_search(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, 'execute_tool', lambda *args: pytest.fail('code question'))
    events=[]
    run(Client(text(MALFORMED), memory()), Store(tmp_path/'db.sqlite'), events,
        user='Знайди помилку в коді search_web', history=[])
    assert not any(e.get('purpose') == 'search_tool_retry' for e in events)
