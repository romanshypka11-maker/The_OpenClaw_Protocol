"""Memory proposals, selected search context and consent end-to-end with fakes."""
import json
import pytest
import streamlit as st

from openclaw import agent
from openclaw.memory_proposal import propose_memory
from openclaw.memory_selection import select_memories
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, mem, text
from test_memory_confirmation import ui, proposal
from test_intent_routing import HITS, SEARCH, Memory, route, run

pytestmark = pytest.mark.real_router


@pytest.mark.parametrize('question', [
    'Скільки років було Тарасу Григоровичу Шевченку коли він помер ?',
    'Скільки років було Тарасу Григоровичу Шевченку коли він помер',
    'Найди якісь сценарії для вертепу',
    'Поясни що таке Python',
    'What is the weather?',
])
def test_hallucinated_memory_for_question_or_request_is_blocked(question):
    events=[]
    result=propose_memory(Client(proposal('Тарасу Шевченку було 57 років')),'fake',question,events)
    assert result is None
    assert any(e['type']=='memory_proposal_blocked' for e in events)
    assert not any(e['type']=='memory_proposed' for e in events)


@pytest.mark.parametrize('message,fact', [
    ('Я вивчаю Python', 'Користувач вивчає Python'),
    ('Я живу у Львові, яка завтра погода?', 'Користувач живе у Львові'),
    ('Запам’ятай: Тарас Шевченко народився 1814 року', 'Тарас Шевченко народився 1814 року'),
    ('Знайди сценарій і запам’ятай: я живу у Львові', 'Користувач живе у Львові'),
])
def test_stated_personal_and_explicit_memory_candidates_are_not_silenced(message,fact):
    events=[]; result=propose_memory(Client(proposal(fact)),'fake',message,events)
    assert result==fact and any(e['type']=='memory_proposed' for e in events)
    assert not any(e['type']=='memory_write' for e in events)


def test_memory_model_tool_call_is_rejected():
    events=[]; client=Client(calls(call('add_task',{'title':'oops'})))
    assert propose_memory(client,'fake','Я вивчаю Python',events) is None
    assert any(e['type']=='memory_error' for e in events)
    assert not any(e['type']=='tool_call' for e in events)


@pytest.mark.parametrize('response',[
    text('not json'), text('{"indices":[-1]}'), text('{"indices":[4]}'),
    text('{"indices":[0,0]}'), text('{"indices":["0"]}'),
    calls(call('search_web',{'query':'oops'})), RuntimeError('offline'),
])
def test_memory_selection_invalid_response_falls_back_to_no_records(response):
    events=[]
    assert select_memories(Client(response),'fake','моє місто',HITS,events)==[]
    assert any(e['type']=='memory_selection_failed' for e in events)
    assert not any(e['type']=='tool_call' for e in events)


def test_memory_selection_uses_only_existing_selected_records():
    hits=HITS+[{'text':'The user likes Python'}]
    events=[]; client=Client(text('{"indices":[0]}'))
    assert select_memories(client,'fake','Моє місто',hits,events)==[HITS[0]]
    assert client.payloads[0]['tools']==[]
    assert any(e['type']=='memory_selection' and e['indices']==[0] for e in events)


def test_search_not_needing_memory_omits_it_from_summary(tmp_path,monkeypatch):
    monkeypatch.setattr(agent,'execute_tool',lambda *a: SEARCH)
    client=Client(route('normal',web=True),calls(call('search_web',{'query':'вертеп'})),
                  text('Готово'),text('Є сценарії.'),mem())
    events=[]; result=run(client,Store(tmp_path/'db'),'Найди якісь сценарії для вертепу',events)
    payload=next(e['payload'] for e in events if e.get('purpose')=='search_summary')
    assert 'retrieved_memories' not in json.loads(payload['messages'][1]['content'])
    assert not any(e.get('purpose')=='memory_selection' for e in events)
    assert 'I live in Lviv' not in result['reply'] and 'https://example.org/guide' in result['reply']
    assert any(e['type']=='memory_retrieval' and e['results']==HITS for e in events)


def test_selection_failure_keeps_search_result_but_no_memory(tmp_path,monkeypatch):
    monkeypatch.setattr(agent,'execute_tool',lambda *a: SEARCH)
    client=Client(route('normal',memory=True,web=True),calls(call('search_web',{'query':'кафе'})),
                  text('Готово'),text('invalid selection'),text('Знайдено кафе.'),mem())
    events=[]; result=run(client,Store(tmp_path/'db'),'Знайди кафе у моєму місті',events)
    payload=next(e['payload'] for e in events if e.get('purpose')=='search_summary')
    assert 'retrieved_memories' not in json.loads(payload['messages'][1]['content'])
    assert 'https://example.org/guide' in result['reply'] and 'I live in Lviv' not in result['reply']
    assert any(e['type']=='memory_selection_failed' for e in events)


def test_search_memory_selector_filters_irrelevant_hits(tmp_path,monkeypatch):
    monkeypatch.setattr(agent,'execute_tool',lambda *a: SEARCH)
    hits=HITS+[{'text':'The user likes Python'}]
    client=Client(route('normal',memory=True,web=True),calls(call('search_web',{'query':'кафе Львів'})),
                  text('Готово'),text('{"indices":[0]}'),text('Кафе у Львові.'),mem())
    events=[];result=run(client,Store(tmp_path/'db'),'Знайди кафе у моєму місті',events,memory=Memory(hits))
    payload=next(e['payload'] for e in events if e.get('purpose')=='search_summary')
    data=json.loads(payload['messages'][1]['content'])
    assert data['retrieved_memories']==['I live in Lviv'] and data['snippets']
    assert 'Python' not in result['reply'] and 'https://example.org/guide' in result['reply']


def test_memory_recall_prompt_explains_first_and_third_person(tmp_path):
    client=Client(route('memory_only',memory=True),text('За збереженим записом ти живеш у Львові.'))
    events=[];result=run(client,Store(tmp_path/'db'),'Де я живу?',events)
    assert 'Львові' in result['reply'] and 'I live in Lviv' not in result['reply']
    assert 'first-person' in client.payloads[1]['messages'][0]['content']
    assert any(e['type']=='memory_retrieval' and e['results']==HITS for e in events)


def test_ui_board_completion_proposes_memory_only_after_confirmation(tmp_path,monkeypatch):
    at,store,memory=ui(tmp_path,monkeypatch,Client())
    task=store.add_task('Перевірити документи')
    at.run(timeout=30)
    at.button(key=f"complete_{task['id']}").click().run(timeout=30)
    assert not store.get_task(task['id'])['done'] and at.session_state.pending_memory is None
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception and store.get_task(task['id'])['done'] and memory.list_all()==[]
    assert at.session_state.pending_memory['fact']=='Користувач завершив задачу «Перевірити документи».'
    assert not any(e['type']=='memory_write' for e in at.session_state.events)
    at.button(key='confirm_memory').click().run(timeout=30)
    assert [r['text'] for r in memory.list_all()]==['Користувач завершив задачу «Перевірити документи».']
    assert len([e for e in at.session_state.events if e['type']=='memory_write'])==1
    st.cache_resource.clear()


def test_ui_completed_task_is_queued_after_existing_candidate_and_independently_rejected(tmp_path,monkeypatch):
    client=Client(route('normal'),text('Добре'),proposal('Користувач вивчає Python'))
    at,store,memory=ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Я вивчаю Python').run(timeout=30)
    task=store.add_task('Надіслати звіт');at.run(timeout=30)
    at.button(key=f"complete_{task['id']}").click().run(timeout=30)
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert at.session_state.pending_memory['fact']=='Користувач вивчає Python'
    assert len(at.session_state.memory_queue)==1 and memory.list_all()==[]
    at.button(key='confirm_memory').click().run(timeout=30)
    assert at.session_state.pending_memory['fact']=='Користувач завершив задачу «Надіслати звіт».'
    assert [r['text'] for r in memory.list_all()]==['Користувач вивчає Python']
    at.button(key='reject_memory').click().run(timeout=30)
    assert at.session_state.pending_memory is None and len(memory.list_all())==1
    st.cache_resource.clear()


def test_ui_chat_approval_completes_task_but_does_not_approve_memory(tmp_path,monkeypatch):
    client=Client(mem())
    at,store,memory=ui(tmp_path,monkeypatch,client)
    task=store.add_task('Подати форму')
    at.chat_input[0].set_value(f"Заверши задачу #{task['id']}").run(timeout=30)
    assert not store.get_task(task['id'])['done']
    at.chat_input[0].set_value('так').run(timeout=30)
    assert store.get_task(task['id'])['done'] and memory.list_all()==[]
    assert at.session_state.pending_memory['fact']=='Користувач завершив задачу «Подати форму».'
    st.cache_resource.clear()


def test_ui_cancel_or_failed_completion_never_proposes_memory(tmp_path,monkeypatch):
    at,store,memory=ui(tmp_path,monkeypatch,Client())
    task=store.add_task('Не завершити');at.run(timeout=30)
    at.button(key=f"complete_{task['id']}").click().run(timeout=30)
    at.button(key='cancel_pending_action').click().run(timeout=30)
    assert not store.get_task(task['id'])['done'] and at.session_state.pending_memory is None
    at.button(key=f"complete_{task['id']}").click().run(timeout=30)
    store.mark_task_done(task['id'])
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_memory is None and memory.list_all()==[]
    st.cache_resource.clear()


def test_router_misclassifies_explicit_remember_request_still_proposes_memory(tmp_path):
    client=Client(route('memory_only',memory=True),text('Зрозуміло.'),proposal('Користувач любить каву'))
    events=[]; result=run(client,Store(tmp_path/'db'),'Запам’ятай: я люблю каву',events)
    assert result['memory_proposal']=='Користувач любить каву'
    assert not any(e['type']=='memory_recall' for e in events)
    assert any(e['type']=='intent_router_fallback' and e['reason']=='explicit_tool_signal' for e in events)
    assert not any(e['type']=='memory_write' for e in events)


def test_mixed_task_snapshot_rejects_model_task_prose_in_memory_response(tmp_path):
    store=Store(tmp_path/'db');store.add_task('Відкрита')
    client=Client(route('normal',memory=True,tasks=True),calls(call('list_tasks',{})),
                  text('Інформація.'),text('Всі задачі виконані. Ви живете у Львові.'),mem())
    events=[];result=run(client,store,'Де я живу і які мої задачі?',events)
    assert 'Незавершені: 1' in result['reply'] and 'Всі задачі виконані' not in result['reply']
    assert any(e['type']=='mixed_memory_answer_blocked' or (e['type']=='memory_recall' and e.get('outcome')=='model_error') for e in events)


def test_negative_recall_answer_gets_one_tool_free_retry_with_original_records(tmp_path):
    client=Client(route('memory_only',memory=True),
                  text('За збереженими записами я нічого не бачу, що стосується місця вашого проживання.'),
                  text('За записом ти живеш у Львові.'))
    events=[];result=run(client,Store(tmp_path/'db'),'Де я живу?',events)
    assert 'живеш у Львові' in result['reply'] and len(client.payloads)==3
    assert client.payloads[2]['tools']==[]
    assert json.loads(client.payloads[2]['messages'][1]['content'])['retrieved_records']==['I live in Lviv']
    assert 'нічого не бачу' not in str(client.payloads[2])
    assert any(e['type']=='memory_recall_retry' for e in events)


def test_negative_recall_retry_failure_preserves_negative_not_raw_data(tmp_path):
    client=Client(route('memory_only',memory=True),text('Інформації у записах недостатньо.'),RuntimeError('offline'))
    events=[]; result=run(client,Store(tmp_path/'db'),'Де я живу?',events)
    assert 'недостатньо' in result['reply'] and 'I live in Lviv' not in result['reply']
    assert any(e['type']=='memory_recall_retry_failed' for e in events)
