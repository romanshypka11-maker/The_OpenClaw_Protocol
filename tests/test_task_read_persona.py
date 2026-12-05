"""Exercise truthful task snapshots and persona propagation with fake models."""
import json

import pytest
import streamlit as st
from openclaw import agent, task_proposals
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, make_ui, mem, text
from test_search_summary import RESULT

PROFILE = {'agent_name': 'Лума', 'agent_role': 'Викладач для початківця',
           'instructions': 'Відповідай українською, не більше двох речень.',
           'user_name': 'Приватне ім’я', 'user_info': 'Приватний профіль'}


def agent_turn(client, store, question, events, profile=None):
    return agent.run_turn(client, 'fake', store, FakeMemory(), profile or {}, [], question, events)


def test_mixed_status_list_comes_from_tool_not_misleading_model(tmp_path):
    store = Store(tmp_path / 'db'); first = store.add_task('Відкрита'); second = store.add_task('Готова')
    store.mark_task_done(second['id'])
    events = []
    client = Client(calls(call('list_tasks', {})), text('Усі дві задачі незавершені.'), mem())
    result = agent_turn(client, store, 'Які задачі?', events)
    reply = result['reply']
    assert 'Незавершені: 1' in reply and 'Завершені: 1' in reply
    assert f"#{first['id']} — Відкрита" in reply and f"#{second['id']} — Готова" in reply
    assert reply.index('Відкрита') < reply.index('Завершені: 1') < reply.index('Готова')
    assert 'Усі дві задачі' not in reply and 'не підтверджені' not in reply
    assert any(e['type'] == 'tool_call' and e['name'] == 'list_tasks' and e['result']['status'] == 'success' for e in events)
    assert any(e['type'] == 'task_list_rendered' for e in events)
    # The model did receive the actual observation, even though its answer was replaced.
    assert any(m.get('role') == 'tool' and m.get('tool_name') == 'list_tasks' for m in client.payloads[1]['messages'])


def test_empty_and_failed_list_do_not_show_model_claims(tmp_path, monkeypatch):
    store=Store(tmp_path/'db')
    result=agent_turn(Client(calls(call('list_tasks', {})),text('Є таємна задача'),mem()),store,'Список',[])
    assert 'порожній' in result['reply'] and 'таємна' not in result['reply']
    monkeypatch.setattr(agent,'execute_tool',lambda *a: {'status':'error','message':'offline'})
    result=agent_turn(Client(calls(call('list_tasks', {})),text('Все добре'),mem()),store,'Список',[])
    assert 'Не вдалося прочитати' in result['reply'] and 'Все добре' not in result['reply']


def test_model_failure_after_read_keeps_observation(tmp_path):
    store=Store(tmp_path/'db'); store.add_task('Тест')
    result=agent_turn(Client(calls(call('list_tasks',{})),RuntimeError('offline'),mem()),store,'Список',[])
    assert 'Тест' in result['reply'] and 'Не вдалося отримати подальшу відповідь' in result['reply']


def test_list_and_search_both_present_in_same_turn(tmp_path, monkeypatch):
    store=Store(tmp_path/'db'); store.add_task('Тест')
    original=agent.execute_tool
    monkeypatch.setattr(agent,'execute_tool',lambda n,a,s: RESULT if n=='search_web' else original(n,a,s))
    client=Client(calls(call('list_tasks',{}),call('search_web',{'query':'пошуковий запит'})),
                  text('Хибний список'),text('Підсумок.'),mem())
    result=agent_turn(client,store,'Покажи задачі та знайди інформацію',[])
    assert 'Незавершені: 1' in result['reply'] and 'Підсумок.' in result['reply']
    assert 'https://docs.example.org/list' in result['reply'] and 'Хибний список' not in result['reply']


def test_latest_failed_read_does_not_display_stale_snapshot(tmp_path, monkeypatch):
    store=Store(tmp_path/'db'); store.add_task('Стара')
    original=agent.execute_tool; count=[]
    def dispatch(n,a,s):
        count.append(1)
        return original(n,a,s) if len(count)==1 else {'status':'error'}
    monkeypatch.setattr(agent,'execute_tool',dispatch)
    client=Client(calls(call('list_tasks',{})),calls(call('list_tasks',{})),text('Все добре'),mem())
    result=agent_turn(client,store,'Список',[])
    assert 'Не вдалося прочитати' in result['reply'] and 'Стара' not in result['reply']


def test_list_validation_and_markup_escape():
    assert 'некоректний' in agent._render_task_snapshot({'status':'success','tasks':[{'id':1,'title':'A','done':'false'}]})
    reply=agent._render_task_snapshot({'status':'success','tasks':[{'id':1,'title':'[link](https://fake.test)\n# ✅','done':False}]})
    assert r'\[link\]\(https://fake\.test\)' in reply
    assert '\n# ✅' not in reply


def test_limit_discloses_counts_are_not_entire_database(tmp_path):
    store=Store(tmp_path/'db')
    for i in range(101): store.add_task(str(i))
    result=agent_turn(Client(calls(call('list_tasks',{})),text('Є 100'),mem()),store,'Список',[])
    assert 'Незавершені: 100' in result['reply'] and 'до 100 задач' in result['reply']


def test_normal_search_passes_only_persona_style_and_snippets(tmp_path, monkeypatch):
    store=Store(tmp_path/'db'); events=[]
    monkeypatch.setattr(agent,'execute_tool',lambda *args: RESULT)
    client=Client(calls(call('search_web',{'query':'python'})),text('Результат'),text('Короткий підсумок.'),mem())
    result=agent_turn(client,store,'Знайди Python',events,PROFILE)
    payload=next(e['payload'] for e in events if e.get('purpose')=='search_summary' and e['type']=='ollama_request')
    data=json.loads(payload['messages'][1]['content'])
    assert data['persona_and_style']=={k:PROFILE[k] for k in ('agent_name','agent_role','instructions')}
    assert 'Приватний профіль' not in str(payload) and 'Приватне ім’я' not in str(payload)
    assert payload['tools']==[] and 'Короткий підсумок' in result['reply']
    assert 'evidence and safety rules' in payload['messages'][0]['content']


def test_proactive_confirmed_search_passes_persona(tmp_path, monkeypatch):
    store=Store(tmp_path/'db'); item=store.add_task('Пошук'); events=[]
    monkeypatch.setattr(task_proposals,'execute_tool',lambda *a: RESULT)
    action={'kind':'search_web','task_id':item['id'],'task_title':item['title'],'query':'Python'}
    result=task_proposals.execute_confirmed_action(action,store,events,client=Client(text('Підсумок.')),model='fake',profile=PROFILE)
    payload=next(e['payload'] for e in events if e.get('purpose')=='search_summary' and e['type']=='ollama_request')
    assert json.loads(payload['messages'][1]['content'])['persona_and_style']['instructions']==PROFILE['instructions']
    assert not store.get_task(item['id'])['done'] and result['next_action']['kind']=='mark_task_done'


def test_ui_list_snapshot_corrects_model_misread(tmp_path,monkeypatch):
    client=Client(calls(call('list_tasks',{})),text('Усі завершені'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    one=store.add_task('Нова'); two=store.add_task('Готова'); store.mark_task_done(two['id'])
    at.chat_input[0].set_value('Які задачі?').run(timeout=30)
    assert not at.exception
    reply=at.session_state.history[-1]['content']
    assert 'Незавершені: 1' in reply and 'Завершені: 1' in reply
    assert 'Усі завершені' not in reply and store.get_task(one['id'])['done'] is False
    st.cache_resource.clear()


def test_ui_proactive_search_uses_saved_style(tmp_path,monkeypatch):
    client=Client(text('{"kind":"search","query":"python","message":""}'),text('Стислий підсумок.'))
    at,store=make_ui(tmp_path,monkeypatch,client,['Навчання'])
    store.save_settings(PROFILE)
    monkeypatch.setattr(task_proposals,'execute_tool',lambda *a: RESULT)
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    event=next(e for e in at.session_state.events if e.get('purpose')=='search_summary' and e['type']=='ollama_request')
    data=json.loads(event['payload']['messages'][1]['content'])
    assert data['persona_and_style']['instructions']==PROFILE['instructions']
    assert 'Стислий підсумок' in at.session_state.history[-1]['content']
    assert not store.list_tasks()[0]['done']
    st.cache_resource.clear()


def test_ui_fake_model_direct_response_and_explicit_search(tmp_path,monkeypatch):
    client=Client(text('Привіт!'),mem(),calls(call('search_web',{'query':'новини'})),
                  text('Результат'),text('Підсумок.'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    monkeypatch.setattr(agent,'execute_tool',lambda *a: RESULT)
    at.chat_input[0].set_value('Напиши коротке привітання').run(timeout=30)
    assert not at.exception and at.session_state.history[-1]['content']=='Привіт!'
    assert not any(e['type']=='tool_call' for e in at.session_state.events)
    at.chat_input[0].set_value('Знайди актуальні новини').run(timeout=30)
    assert not at.exception and 'Підсумок.' in at.session_state.history[-1]['content']
    assert any(e['type']=='tool_call' and e['name']=='search_web' for e in at.session_state.events)
    st.cache_resource.clear()


def test_ui_normal_search_uses_saved_style(tmp_path,monkeypatch):
    client=Client(calls(call('search_web',{'query':'python'})),text('Пошуковий результат'),
                  text('Стислий підсумок.'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    store.save_settings(PROFILE)
    monkeypatch.setattr(agent,'execute_tool',lambda *a: RESULT)
    at.chat_input[0].set_value('Знайди Python').run(timeout=30)
    assert not at.exception
    event=next(e for e in at.session_state.events if e.get('purpose')=='search_summary' and e['type']=='ollama_request')
    data=json.loads(event['payload']['messages'][1]['content'])
    assert data['persona_and_style']['agent_role']==PROFILE['agent_role']
    assert data['persona_and_style']['instructions']==PROFILE['instructions']
    assert 'Стислий підсумок' in at.session_state.history[-1]['content']
    st.cache_resource.clear()
