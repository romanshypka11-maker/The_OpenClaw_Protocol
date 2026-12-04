"""Textual pseudo-tools are not executed, while explicitly requested JSON remains text."""
import pytest
from openclaw import agent
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, mem, text


PSEUDO='{"name": "generate_math_exercises", "parameters": {"title": "Додавання дробів", "n": "10"}}'


def run(client, store, prompt, events, **kwargs):
    return agent.run_turn(client,'fake',store,FakeMemory(),{},[],prompt,events,**kwargs)


def test_reported_math_pseudocall_retries_without_tools(tmp_path, monkeypatch):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    monkeypatch.setattr(agent,'execute_tool',lambda *a: pytest.fail('Text must never be executed'))
    client=Client(text(PSEUDO),text('Ось вправи на дроби: 1/2 + 1/3.'),mem())
    result=run(client,store,'Скинь приклади на додавання дробів',events)
    assert '1/2 + 1/3' in result['reply'] and PSEUDO not in result['reply']
    assert client.payloads[1]['tools']==[] and client.payloads[1]['messages'][-1]['content']=='Скинь приклади на додавання дробів'
    assert not store.list_tasks() and not any(e['type']=='tool_call' for e in events)
    assert any(e['type']=='textual_tool_call_guard' for e in events)
    assert sum(e.get('purpose')=='textual_tool_recovery' and e['type']=='ollama_request' for e in events)==1


@pytest.mark.parametrize('retry',[text(PSEUDO),calls(call('add_task',{'title':'помилкова'})),
                                  text(''), RuntimeError('offline')])
def test_failed_or_non_tool_free_retry_falls_back_and_never_writes(tmp_path, retry, monkeypatch):
    store=Store(tmp_path/'db.sqlite3');events=[]
    monkeypatch.setattr(agent,'execute_tool',lambda *a: pytest.fail('No tools on recovery'))
    result=run(Client(text(PSEUDO),retry,mem()),store,'Сформуй вправи з дробами',events)
    assert 'Не вдалося сформувати відповідь' in result['reply']
    assert not store.list_tasks() and result['pending_action'] is None
    assert any(e['type']=='textual_tool_recovery_failed' for e in events)


def test_explicit_user_json_request_preserves_json_as_text(tmp_path):
    client=Client(text(PSEUDO),mem());events=[]
    result=run(client,Store(tmp_path/'x.sqlite'),'Покажи приклад JSON виклику інструмента',events)
    assert result['reply']==PSEUDO
    assert not any(e.get('purpose')=='textual_tool_recovery' for e in events)
    assert not any(e['type']=='tool_call' for e in events)


def test_explicit_json_search_example_is_not_treated_as_a_search(tmp_path):
    source='{"name":"search_web", "arguments":{"query":"weather"}}'
    events=[]; client=Client(text(source),mem())
    result=run(client,Store(tmp_path/'x.sqlite'),'Покажи приклад JSON для виклику',events)
    assert source == result['reply']
    assert not any(e.get('purpose')=='search_tool_retry' or e['type']=='tool_call' for e in events)


def test_ui_math_pseudocall_then_tool_free_retry_without_writing_tasks(tmp_path,monkeypatch):
    import streamlit as st
    from test_confirmed_actions import make_ui
    client=Client(text(PSEUDO),text('1. 1/2 + 1/3\n2. 1/4 + 1/4'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Мені потрібно 10 завдань на додавання дробів').run(timeout=30)
    assert not at.exception and '1/2 + 1/3' in at.session_state.history[-1]['content']
    assert store.list_tasks()==[] and at.session_state.pending_action is None
    assert client.payloads[1]['tools']==[]
    assert any(e.get('purpose')=='textual_tool_recovery' for e in at.session_state.events)
    st.cache_resource.clear()
