"""Real router integration with scripted, tool-free local model responses."""
import json
import pytest
import streamlit as st

from openclaw import agent, intent_router
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, make_ui, mem, text

pytestmark = pytest.mark.real_router

HITS = [{'id':'1', 'text':'I live in Lviv', 'distance':0.46, 'metadata':{}}]
SEARCH = {'status':'success','results':[{'title':'Restaurant guide','url':'https://example.org/guide','snippet':'There are cafes in Lviv.'}]}


class Memory(FakeMemory):
    def __init__(self,hits=None,error=None):
        self.hits=HITS if hits is None else hits; self.error=error
    def retrieve(self,question):
        if self.error: raise self.error
        return self.hits


def route(kind='normal',memory=False,web=False,tasks=False):
    return text(json.dumps({'route':kind,'needs_memory':memory,'needs_web':web,'needs_tasks':tasks}))


def run(client,store,question,events,memory=None,history=None):
    return agent.run_turn(client,'fake',store,memory or Memory(),{'instructions':'Українською'},history or [],question,events)


@pytest.mark.parametrize('question', ['Де я живу?', 'На якій мові я програмую?', 'Яке місто я називав?'])
def test_semantic_memory_only_route_has_no_search_or_task_tools(tmp_path,monkeypatch,question):
    monkeypatch.setattr(agent,'execute_tool',lambda *a: pytest.fail('memory-only tool call'))
    client=Client(route('memory_only',memory=True), text('Згідно із записом, ви живете у Львові.'))
    events=[]; result=run(client,Store(tmp_path/'db'),question,events)
    assert 'живете у Львові' in result['reply'] and 'I live in Lviv' not in result['reply']
    assert all(p['tools']==[] for p in client.payloads)
    assert [e['purpose'] for e in events if e['type']=='ollama_request']==['intent_routing','memory_recall']
    assert not any(e['type']=='tool_call' for e in events)


def test_memory_only_empty_and_failure_are_different(tmp_path):
    for memory in (Memory([]), Memory(error=RuntimeError('offline'))):
        client=Client(route('memory_only',memory=True)); events=[]
        result=run(client,Store(tmp_path/'db'),'Де я живу?',events,memory=memory)
        assert len(client.payloads)==1 and not any(e['type']=='tool_call' for e in events)
        if memory.error:
            assert 'Не вдалося перевірити' in result['reply'] and result['retrieval_failed']
        else:
            assert 'Для цього запиту' in result['reply'] and not result['retrieval_failed']


@pytest.mark.parametrize('router_response',[
    text('not json'), text('{"route":"memory_only"}'),
    text('{"route":"memory_only","needs_memory":true,"needs_web":true,"needs_tasks":false}'),
    calls(call('search_web',{'query':'not authorized'})), RuntimeError('offline'),
    route('uncertain'),
])
def test_router_failure_or_uncertainty_falls_back_to_agent(tmp_path,router_response):
    client=Client(router_response,text('Зрозуміло.'),mem());events=[]
    result=run(client,Store(tmp_path/'db'),'Поясни простими словами',events)
    assert result['reply']=='Зрозуміло.' and client.payloads[1]['tools']
    assert not any(e['type']=='tool_call' for e in events)
    assert any(e['type'] in ('intent_router_fallback','intent_router_decision') for e in events)


def test_wrong_memory_only_decision_cannot_swallow_obvious_search(tmp_path,monkeypatch):
    seen=[]; monkeypatch.setattr(agent,'execute_tool',lambda n,a,s:seen.append((n,a)) or SEARCH)
    client=Client(route('memory_only',memory=True), calls(call('search_web',{'query':'кафе у Львові'})),
                  text('Знайдено.'),text('Є кафе у Львові.'),mem())
    events=[];question='Що ти пам’ятаєш про моє місто і пошукай заклади в інтернеті?'
    result=run(client,Store(tmp_path/'db'),question,events)
    assert seen==[('search_web',{'query':'кафе у Львові'})] and 'https://example.org/guide' in result['reply']
    assert any(e['type']=='intent_router_fallback' and e['reason']=='explicit_tool_signal' for e in events)


def test_wrong_memory_only_decision_cannot_swallow_obvious_task_write(tmp_path):
    client=Client(route('memory_only',memory=True), calls(call('add_task',{'title':'Купити молоко'})),mem())
    events=[];store=Store(tmp_path/'db')
    result=run(client,store,'Де я живу і додай задачу купити молоко',events)
    assert result['pending_action']['task_title']=='Купити молоко' and store.list_tasks()==[]
    assert any(e['type']=='intent_router_fallback' for e in events)


def test_task_list_with_mixed_status_ignores_false_model_claim(tmp_path):
    store=Store(tmp_path/'db');store.add_task('Не виконана'); done=store.add_task('Завершена');store.mark_task_done(done['id'])
    client=Client(route('normal',tasks=True),calls(call('list_tasks',{})),text('Всі задачі виконано.'),mem())
    events=[];result=run(client,store,'Які мої задачі?',events)
    assert 'Незавершені: 1' in result['reply'] and 'Завершені: 1' in result['reply']
    assert 'Всі задачі виконано' not in result['reply']
    assert not any(e['type']=='incidental_task_list_hidden' for e in events)


def test_incidental_list_does_not_overwrite_non_task_answer(tmp_path):
    store=Store(tmp_path/'db');store.add_task('Не пов’язана')
    client=Client(route('normal',memory=True),calls(call('list_tasks',{})),text('За пам’яттю, ви живете у Львові.'),mem())
    events=[];result=run(client,store,'Нагадай мені моє місто проживання',events)
    assert 'живете у Львові' in result['reply'] and 'I live in Lviv' not in result['reply']
    assert 'Не пов’язана' not in result['reply']
    assert any(e['type']=='incidental_task_list_hidden' and e['model_answer_shown'] for e in events)


def test_incidental_list_never_displays_unverified_task_claim(tmp_path):
    store=Store(tmp_path/'db');store.add_task('Не пов’язана')
    client=Client(route('normal',memory=True),calls(call('list_tasks',{})),text('Всі задачі виконано.'),mem())
    events=[];result=run(client,store,'Нагадай мені моє місто проживання',events)
    assert 'Всі задачі виконано' not in result['reply'] and 'I live in Lviv' not in result['reply']
    assert any(e['type']=='incidental_task_list_hidden' and not e['model_answer_shown'] for e in events)


def test_memory_and_web_are_separate_in_summary_and_tool_query(tmp_path,monkeypatch):
    seen=[];monkeypatch.setattr(agent,'execute_tool',lambda n,a,s: seen.append((n,a)) or SEARCH)
    client=Client(route('normal',memory=True,web=True), calls(call('search_web',{'query':'кафе у Львові'})),
                  text('Результат.'),text('{"indices":[0]}'),text('За пам’яттю ви живете у Львові. Фрагмент згадує кав’ярні.'),mem())
    events=[];result=run(client,Store(tmp_path/'db'),'Які є заклади у моєму місті?',events)
    assert 'кафе у Львові'==seen[0][1]['query'] and seen[0][0]=='search_web'
    assert 'I live in Lviv' not in result['reply'] and 'https://example.org/guide' in result['reply']
    summary=next(e['payload'] for e in events if e['type']=='ollama_request' and e.get('purpose')=='search_summary')
    data=json.loads(summary['messages'][1]['content'])
    assert data['retrieved_memories']==['I live in Lviv'] and data['snippets'][0]['snippet']=='There are cafes in Lviv.'
    assert 'Never claim memories came from search results' in summary['messages'][0]['content']
    assert summary['tools']==[]


def test_search_error_does_not_erase_retrieved_records(tmp_path,monkeypatch):
    monkeypatch.setattr(agent,'execute_tool',lambda *a:{'status':'error','message':'offline'})
    client=Client(route('normal',memory=True,web=True),calls(call('search_web',{'query':'кафе'})),text('Шукаю.'),mem())
    events=[];result=run(client,Store(tmp_path/'db'),'Які заклади у моєму місті?',events)
    assert 'Не вдалося виконати пошук' in result['reply'] and 'I live in Lviv' not in result['reply']


def test_ui_memory_semantic_route_after_proactive_prompt(tmp_path,monkeypatch):
    monkeypatch.setattr(FakeMemory,'retrieve',lambda self,q:HITS)
    client=Client(route('memory_only',memory=True),text('Ви живете у Львові.'))
    at,store=make_ui(tmp_path,monkeypatch,client,['Задача A','Задача B'])
    at.chat_input[0].set_value('Де я живу?').run(timeout=30)
    assert not at.exception and 'живете у Львові' in at.session_state.history[-1]['content']
    assert not any(e['type']=='tool_call' for e in at.session_state.events)
    assert any(e.get('purpose')=='intent_routing' for e in at.session_state.events)
    st.cache_resource.clear()


def test_router_input_history_is_bounded_and_data_only(tmp_path):
    client=Client(route('normal')); events=[]
    decision=intent_router.classify_intent(client,'fake','Привіт',[{'role':'user','content':'x'*800}]*8,events)
    assert decision.route=='normal' and client.payloads[0]['tools']==[]
    data=json.loads(client.payloads[0]['messages'][1]['content'])
    assert len(data['recent_history'])==4 and len(data['recent_history'][0]['content'])==500
    assert 'untrusted data' in client.payloads[0]['messages'][0]['content']


def test_direct_command_and_known_recall_keep_existing_paths(tmp_path):
    store=Store(tmp_path/'db');events=[];client=Client(mem())
    result=run(client,store,'Додай задачу: Перевірка',events)
    assert store.list_tasks()[0]['title']=='Перевірка'
    assert not any(e.get('purpose')=='intent_routing' for e in events)
    events=[];client=Client(text('У вас є записи про Львів.'))
    run(client,store,'Що ти памятаєш про мене?',events)
    assert not any(e.get('purpose')=='intent_routing' for e in events)


def test_failed_or_wrong_router_never_claims_explicit_search_was_done(tmp_path):
    client=Client(route('memory_only',memory=True),text('Звісно, ось відповідь.'),mem())
    events=[];result=run(client,Store(tmp_path/'db'),'Знайди в інтернеті новини',events)
    assert 'Пошук у цьому повідомленні не виконувався.' in result['reply']
    assert not any(e['type']=='tool_call' and e.get('name')=='search_web' for e in events)


def test_tool_loop_error_still_exposes_actual_memory_and_source_results(tmp_path,monkeypatch):
    monkeypatch.setattr(agent,'execute_tool',lambda *a:SEARCH)
    client=Client(route('normal',memory=True,web=True),calls(call('search_web',{'query':'кафе'})),RuntimeError('offline'),mem())
    events=[];result=run(client,Store(tmp_path/'db'),'Які заклади у моєму місті?',events)
    assert 'I live in Lviv' not in result['reply'] and 'https://example.org/guide' in result['reply']
    assert 'підсумок не вдалося показати' in result['reply']


def test_mixed_memory_and_requested_task_list_preserves_both_without_false_status(tmp_path):
    store=Store(tmp_path/'db');store.add_task('Відкрита');done=store.add_task('Завершена');store.mark_task_done(done['id'])
    client=Client(route('normal',memory=True,tasks=True),calls(call('list_tasks',{})),
                  text('Усі задачі завершені, а ви живете у Львові.'),text('За пам’яттю ви живете у Львові.'),mem())
    events=[]; result=run(client,store,'Де я живу і які мої задачі?',events)
    assert 'Незавершені: 1' in result['reply'] and 'Завершені: 1' in result['reply']
    assert 'живете у Львові' in result['reply'] and 'Усі задачі завершені' not in result['reply']
