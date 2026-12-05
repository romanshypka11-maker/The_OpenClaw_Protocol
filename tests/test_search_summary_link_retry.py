"""A single, guarded model retry for disallowed search-summary citations."""
import json

import pytest
import streamlit as st
from openclaw import agent, task_proposals
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, make_ui, mem, text
from test_search_summary import RESULT


@pytest.mark.parametrize('draft', [
    'Документація на [python.org](http://python.org).',
    '[Документація](https://invented.example)',
    'За даними [1], є інформація.',
    'Документація fake.com',
    'Сайт https://invented.example',
    '![image](https://invented.example/image)',
])
def test_link_or_citation_retries_once_and_uses_only_real_tool_links(draft):
    events=[]
    client=Client(text(draft), text('Документація описує можливості мови.'))
    profile={'agent_role':'Викладач', 'instructions':'Українською', 'user_info':'SECRET'}
    reply=agent.summarize_search_results(client, 'fake', 'Питання', [RESULT], events, profile=profile)
    assert 'Документація описує' in reply
    assert 'https://docs.example.org/list' in reply
    assert 'invented.example' not in reply and 'http://python.org' not in reply and 'fake.com' not in reply
    assert len(client.payloads)==2 and all(p['tools']==[] for p in client.payloads)
    assert client.payloads[0]['messages'][1] == client.payloads[1]['messages'][1]
    assert json.loads(client.payloads[1]['messages'][1]['content'])['persona_and_style']['instructions']=='Українською'
    assert 'SECRET' not in str(client.payloads[1])
    assert draft not in str(client.payloads[1])
    assert [e['purpose'] for e in events if e['type']=='ollama_request']==['search_summary','search_summary_retry']
    assert any(e['type']=='search_summary_retry' and e['reason']=='link_or_citation' for e in events)
    assert not any(e['type']=='search_summary_failed' for e in events)


@pytest.mark.parametrize('second', [
    text('Знову https://invented.example'),
    text('Знову [3]'),
    text('{"name":"mark_task_done","arguments":{}}'),
    text(''),
    calls(call('search_web',{'query':'secret'})),
    RuntimeError('offline'),
])
def test_retry_failure_falls_back_without_a_third_request(second):
    events=[]; client=Client(text('Сайт https://wrong.example'), second)
    reply=agent.summarize_search_results(client,'fake','Питання',[RESULT],events)
    assert 'підсумок не вдалося показати' in reply
    assert 'https://docs.example.org/list' in reply
    assert 'wrong.example' not in reply and 'invented.example' not in reply
    assert len(client.payloads)==2
    assert any(e['type']=='search_summary_failed' for e in events)
    assert not any(e['type']=='tool_call' for e in events)


@pytest.mark.parametrize('initial', [
    text(''), text('{"name":"search_web","arguments":{"query":"https://bad.example"}}'),
    text('```https://bad.example```'), text('{snippet} https://bad.example'),
    calls(call('search_web',{'query':'secret'})), RuntimeError('offline'),
])
def test_non_link_error_or_tool_call_does_not_retry(initial):
    events=[]; client=Client(initial)
    reply=agent.summarize_search_results(client,'fake','Питання',[RESULT],events)
    assert 'підсумок не вдалося показати' in reply
    assert len(client.payloads)==1
    assert not any(e['type']=='search_summary_retry' for e in events)


def test_normal_chat_retry_preserves_separate_memory_proposal(tmp_path, monkeypatch):
    store=Store(tmp_path/'db'); events=[]
    monkeypatch.setattr(agent, 'execute_tool', lambda *a: RESULT)
    client=Client(calls(call('search_web',{'query':'Python'})), text('Результат.'),
                  text('[сайт](http://invented.example)'), text('Корисні дані.'),
                  text('{"should_save":true,"fact":"Вивчає Python"}'))
    result=agent.run_turn(client,'fake',store,FakeMemory(),{},[],'Я вивчаю Python. Знайди Python',events)
    assert 'Корисні дані.' in result['reply'] and 'invented.example' not in result['reply']
    assert result['memory_proposal']=='Вивчає Python'
    assert sum(e['type']=='tool_call' and e['name']=='search_web' for e in events)==1


def test_ui_normal_search_retry_and_sources(tmp_path, monkeypatch):
    client=Client(calls(call('search_web',{'query':'python'})), text('Результат.'),
                  text('Сайт [Python](http://python.org).'), text('Ось документація.'), mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    monkeypatch.setattr(agent,'execute_tool',lambda *a: RESULT)
    at.chat_input[0].set_value('Знайди в інтернеті Python').run(timeout=30)
    assert not at.exception
    assert 'Ось документація.' in at.session_state.history[-1]['content']
    assert 'https://docs.example.org/list' in at.session_state.history[-1]['content']
    assert any(e.get('purpose')=='search_summary_retry' for e in at.session_state.events)
    st.cache_resource.clear()


def test_ui_proactive_retry_does_not_complete_task(tmp_path, monkeypatch):
    client=Client(text('{"kind":"search","query":"python","message":""}'),
                  text('Джерело https://invented.example'), text('Короткий підсумок.'))
    at,store=make_ui(tmp_path,monkeypatch,client,['Навчання'])
    monkeypatch.setattr(task_proposals,'execute_tool',lambda *a: RESULT)
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    assert 'Короткий підсумок.' in at.session_state.history[-1]['content']
    assert not store.list_tasks()[0]['done'] and at.session_state.pending_action['kind']=='mark_task_done'
    assert sum(e['type']=='tool_call' and e.get('name')=='search_web' for e in at.session_state.events)==1
    st.cache_resource.clear()
