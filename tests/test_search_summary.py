"""Model summaries use bounded snippets; tool results remain the source of links."""
from types import SimpleNamespace

import pytest
import streamlit as st
from openclaw import agent, task_proposals
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, make_ui, mem, text


RESULT = {'status':'success', 'results':[
    {'title':'Офіційна документація', 'url':'https://docs.example.org/list',
     'snippet':'Списки зберігають послідовність елементів.'},
    {'title':'Інша сторінка', 'url':'https://user:pass@example.org/private', 'snippet':'Дані'},
]}


def test_direct_summary_is_tool_free_bounded_and_sources_from_actual_result():
    events=[]; client=Client(text('Списки зберігають елементи в послідовності.'))
    reply=agent.summarize_search_results(client,'fake','Поясни списки', [RESULT],events)
    assert 'Списки зберігають елементи' in reply
    assert 'може містити помилки' in reply and 'сторінки не відкривалися' in reply
    assert 'https://docs.example.org/list' in reply and 'user:pass' not in reply
    payload=client.payloads[0]
    assert payload['tools']==[] and payload['options']['temperature']==0
    assert 'Списки зберігають послідовність' in payload['messages'][1]['content']
    assert 'https://docs.example.org/list' not in payload['messages'][1]['content']
    assert any(e['type']=='search_summary_ready' for e in events)


@pytest.mark.parametrize('response', [
    text('Джерело https://invented.example/weather'),
    text('Джерело fake.com для прогнозу.'),
    text('[джерело](https://invented.example)'),
    text('![image](https://invented.example/img)'),
    text('{"name":"mark_task_done","arguments":{"task_id":1}}'),
    text('{"should_save":true}'),
    text('Згідно з джерелом [99].'),
    text(''),
    calls(call('mark_task_done',{'task_id':1})),
    RuntimeError('offline'),
])
def test_unsafe_or_failed_summary_falls_back_to_real_sources(response):
    events=[]
    reply=agent.summarize_search_results(Client(response),'fake','Поясни списки',[RESULT],events)
    assert 'підсумок не вдалося показати' in reply
    assert 'https://docs.example.org/list' in reply
    assert 'invented.example' not in reply and 'mark_task_done' not in reply
    assert any(e['type']=='search_summary_failed' for e in events)
    assert not any(e['type']=='tool_call' for e in events)


def test_successful_search_summarized_once_after_agent_loop(tmp_path, monkeypatch):
    store=Store(tmp_path/'db.sqlite3'); events=[]; executed=[]
    monkeypatch.setattr(agent,'execute_tool',lambda name,args,store: executed.append((name,args)) or RESULT)
    client=Client(calls(call('search_web',{'query':'python lists'})),
                  text('Відповідь моделі до окремого підсумку.'),
                  text('Списки зберігають послідовність елементів.'), mem())
    result=agent.run_turn(client,'fake',store,FakeMemory(),{},[],'Знайди списки',events)
    assert result['reply'].count('Списки зберігають послідовність елементів.')==1
    assert 'Відповідь моделі до окремого підсумку' not in result['reply']
    assert 'https://docs.example.org/list' in result['reply']
    assert executed==[('search_web',{'query':'python lists'})]
    assert [e['purpose'] for e in events if e['type']=='ollama_request'].count('search_summary')==1
    assert store.list_tasks()==[]


def test_summary_may_hallucinate_numbers_despite_prompt_and_warns():
    # This test documents the tradeoff: structure validation cannot establish truth.
    result={'status':'success','results':[{'title':'Погода','url':'https://weather.example/',
                                           'snippet':'Прогноз на завтра.'}]}
    events=[]; client=Client(text('Температура 12 °C.'))
    answer=agent.summarize_search_results(client,'fake','Яка погода?',[result],events)
    assert '12 °C' in answer and 'може містити помилки' in answer
    assert '12' not in client.payloads[0]['messages'][1]['content']


def test_no_summary_on_empty_or_failed_search(tmp_path, monkeypatch):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    monkeypatch.setattr(agent,'execute_tool',lambda *a: {'status':'error','message':'offline'})
    client=Client(calls(call('search_web',{'query':'погода'})),text('Вигаданий прогноз.'),mem())
    answer=agent.run_turn(client,'fake',store,FakeMemory(),{},[],'Знайди погоду',events)
    assert 'Не вдалося виконати пошук' in answer['reply']
    assert not any(e.get('purpose')=='search_summary' for e in events)
    assert 'Вигаданий прогноз' not in answer['reply']


def test_summary_failure_cannot_rewrite_successful_add_or_completion(tmp_path, monkeypatch):
    store=Store(tmp_path/'db.sqlite3'); task=store.add_task('Погода'); events=[]
    monkeypatch.setattr(task_proposals,'execute_tool',lambda *a: RESULT)
    pending={'kind':'search_web','task_id':task['id'],'task_title':task['title'],'query':'погода'}
    response=task_proposals.execute_confirmed_action(pending,store,events,
        client=Client(calls(call('mark_task_done',{'task_id':task['id']}))),model='fake')
    assert 'підсумок не вдалося показати' in response['reply']
    assert response['next_action']['kind']=='mark_task_done'
    assert not store.get_task(task['id'])['done']
    assert not any(e['type']=='tool_call' and e.get('name')=='mark_task_done' for e in events)


def test_app_proactive_approved_search_displays_summary_but_keeps_completion_separate(tmp_path, monkeypatch):
    client=Client(text('{"kind":"search","query":"погода Львів","message":""}'),
                  text('Даних про температуру у фрагментах недостатньо.'))
    at,store=make_ui(tmp_path,monkeypatch,client,['Погода'])
    monkeypatch.setattr(task_proposals,'execute_tool',lambda *a: RESULT)
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    reply=at.session_state.history[-1]['content']
    assert 'Даних про температуру' in reply and 'https://docs.example.org/list' in reply
    assert at.session_state.pending_action['kind']=='mark_task_done'
    assert not store.list_tasks()[0]['done']
    assert any(e.get('purpose')=='search_summary' for e in at.session_state.events)
    at.button(key='cancel_pending_action').click().run(timeout=30)
    assert not at.exception and not store.list_tasks()[0]['done']
    st.cache_resource.clear()


def test_app_normal_search_shows_summary_and_real_links(tmp_path, monkeypatch):
    client=Client(calls(call('search_web',{'query':'python list'})),text('Результат пошуку.'),
                  text('Списки зберігають послідовність елементів.'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    monkeypatch.setattr(agent,'execute_tool',lambda *a: RESULT)
    at.chat_input[0].set_value('Знайди в інтернеті списки Python').run(timeout=30)
    assert not at.exception
    assert 'Списки зберігають' in at.session_state.history[-1]['content']
    assert 'https://docs.example.org/list' in at.session_state.history[-1]['content']
    assert store.list_tasks()==[]
    st.cache_resource.clear()


def test_model_failure_after_search_keeps_actual_sources(tmp_path, monkeypatch):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    monkeypatch.setattr(agent,'execute_tool',lambda *a: RESULT)
    client=Client(calls(call('search_web',{'query':'python list'})),RuntimeError('offline'),mem())
    result=agent.run_turn(client,'fake',store,FakeMemory(),{},[],'Знайди Python',events)
    assert 'підсумок не вдалося показати' in result['reply'] and 'https://docs.example.org/list' in result['reply']
    assert not any(e.get('purpose')=='search_summary' for e in events)
    assert any(e['type']=='ollama_error' for e in events)


def test_source_titles_cannot_introduce_extra_links():
    result={'status':'success','results':[{'title':'Fake https://attacker.example/',
             'url':'https://safe.example/path','snippet':'Корисна інформація.'}]}
    answer=agent.summarize_search_results(Client(text('Корисна інформація.')),'fake','Питання',[result],[])
    assert 'https://safe.example/path' in answer and 'attacker.example' not in answer


def test_normal_search_preserves_separate_memory_decision(tmp_path, monkeypatch):
    class RememberingMemory(FakeMemory):
        def __init__(self): self.saved=[]
        def save(self,fact): self.saved.append(fact); return {'saved':True, 'id':'test'}
    monkeypatch.setattr(agent,'execute_tool',lambda *a: RESULT)
    client=Client(calls(call('search_web',{'query':'Python'})),text('Відповідь.'),
                  text('Підсумок.'),text('{"should_save":true,"fact":"Користувач вивчає Python"}'))
    memory=RememberingMemory();events=[]
    result=agent.run_turn(client,'fake',Store(tmp_path/'db.sqlite3'),memory,{},[],
                          'Знайди інформацію про Python, який я вивчаю',events)
    assert memory.saved==[] and result['memory_proposal']=='Користувач вивчає Python'
    assert any(e['type']=='memory_proposed' for e in events)
    assert not any(e['type']=='memory_write' for e in events)
