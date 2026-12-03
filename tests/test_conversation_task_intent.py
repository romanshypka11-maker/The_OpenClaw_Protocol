"""Safety and conversation regressions for exercise generation and to-do proposals."""
from openclaw import agent, task_proposals
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, make_ui, mem, run, text
import streamlit as st

EXERCISES = 'Створив 10 завдань на дроби: 1. 1/2 + 1/3. 2. 1/4 + 1/5.'


def test_exercises_and_followup_are_not_task_writes(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    result=run(Client(text(EXERCISES), mem()), store,
               'Мені потрібно 10 завдань на додавання дробів для тесту з математики', events)
    assert result['reply']==EXERCISES and store.list_tasks()==[]
    history=[{'role':'user','content':'Мені потрібно 10 завдань на додавання дробів для тесту з математики'},
             {'role':'assistant','content':'Звісно, можу допомогти.'}]
    client=Client(text(EXERCISES), mem())
    result=agent.run_turn(client,'fake',store,FakeMemory(),{},history,'сформуй ці завдання',[])
    assert result['reply']==EXERCISES and store.list_tasks()==[]
    assert client.payloads[0]['messages'][-2]['content']=='Звісно, можу допомогти.'


def test_unrequested_model_add_is_blocked_and_recovered_without_tools(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    client=Client(calls(call('add_task',{'title':'Підготувати тест із дробів'})),text(EXERCISES),mem())
    result=run(client,store,'Мені потрібно 10 завдань на додавання дробів для тесту з математики',events)
    assert result['reply']==EXERCISES and store.list_tasks()==[] and not result['task_changed']
    assert result['pending_action'] is None and client.payloads[1]['tools']==[]
    assert any(e['type']=='task_action_blocked' for e in events)
    assert not any(e['type']=='tool_call' and e.get('name')=='add_task' for e in events)


def test_recovery_does_not_execute_second_model_call(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    client=Client(calls(call('add_task',{'title':'Хибна'})),
                  calls(call('add_task',{'title':'Інша'})),mem())
    result=run(client,store,'сформуй ці завдання',events)
    assert store.list_tasks()==[] and result['pending_action'] is None
    assert 'не вдалося сформувати' in result['reply'].lower()
    assert any(e['type']=='action_recovery_error' for e in events)


def test_non_direct_model_add_requires_confirmation_exact_title(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    result=run(Client(calls(call('add_task',{'title':'Підготувати приклади'})),mem()),
               store,'Додай задачу підготувати приклади',events)
    assert store.list_tasks()==[] and result['pending_action']=={'kind':'add_task','task_title':'Підготувати приклади'}
    action=task_proposals.execute_confirmed_action(result['pending_action'],store,events)
    assert [x['title'] for x in store.list_tasks()]==['Підготувати приклади']
    assert 'Додано задачу #1' in action['reply']
    assert sum(e['type']=='tool_call' and e.get('name')=='add_task' for e in events)==1


def test_ui_non_direct_add_cancel_and_button_confirmation(tmp_path, monkeypatch):
    client=Client(calls(call('add_task',{'title':'Купити каву'})),mem(),
                  calls(call('add_task',{'title':'Купити чай'})),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Додай задачу купити каву').run(timeout=30)
    assert not at.exception and store.list_tasks()==[]
    assert at.session_state.pending_action['task_title']=='Купити каву'
    at.button(key='cancel_pending_action').click().run(timeout=30)
    assert not at.exception and store.list_tasks()==[] and at.session_state.pending_action is None
    at.chat_input[0].set_value('Додай задачу купити чай').run(timeout=30)
    assert not at.exception and store.list_tasks()==[]
    assert at.button(key='confirm_pending_action').label=='Підтвердити додавання'
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception and [x['title'] for x in store.list_tasks()]==['Купити чай']
    assert at.session_state.pending_action is None
    st.cache_resource.clear()


def test_ui_exercise_request_and_followup_after_rejected_write(tmp_path, monkeypatch):
    client=Client(calls(call('add_task',{'title':'Підготувати тест із дробів'})),text(EXERCISES),mem(),
                  text('Ще приклади дробів: 1/3 + 1/6.'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Мені потрібно 10 завдань на додавання дробів для тесту з математики').run(timeout=30)
    assert not at.exception and at.session_state.history[-1]['content']==EXERCISES
    assert store.list_tasks()==[] and at.session_state.pending_action is None
    at.chat_input[0].set_value('сформуй ці завдання').run(timeout=30)
    assert not at.exception and '1/3 + 1/6' in at.session_state.history[-1]['content']
    assert store.list_tasks()==[]
    st.cache_resource.clear()


def test_later_calls_in_proposal_batch_do_not_execute(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    result=run(Client(calls(call('add_task',{'title':'Одна'}),
                            call('add_task',{'title':'Друга'}),
                            call('search_web',{'query':'чай'})),mem()),
               store,'Додай задачу та знайди чай',events)
    assert result['pending_action']['task_title']=='Одна' and store.list_tasks()==[]
    assert 'Пошук у цьому повідомленні не виконувався' in result['reply']
    assert not any(e['type']=='tool_call' for e in events)


def test_board_claim_even_in_math_context_is_guarded(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); events=[]
    result=run(Client(text('Додав задачу про дроби до списку.'),mem()),store,
               'Сформуй вправи на дроби',events)
    assert 'не підтверджені' in result['reply'] and store.list_tasks()==[]


def test_unrequested_completion_is_blocked(tmp_path):
    store=Store(tmp_path/'db.sqlite3'); task=store.add_task('Приклади')
    result=run(Client(calls(call('mark_task_done',{'task_id':task['id']})),
                      text('Ось приклад: 1/2 + 1/2 = 1.'),mem()),
               store,'Розв’яжи приклад з дробами',[])
    assert result['pending_action'] is None and not store.get_task(task['id'])['done']
    assert '1/2' in result['reply']


def test_create_math_tasks_and_find_math_result_without_guard(tmp_path):
    store=Store(tmp_path/'x.sqlite')
    result=run(Client(text('Створив 10 задач з математики: 1. 1/2 + 1/3.'),mem()),
               store,'Створи 10 задач на додавання дробів',[])
    assert '1/2 + 1/3' in result['reply'] and store.list_tasks()==[]
    result=run(Client(text('Знайшов результат: 1/2 + 1/2 = 1.'),mem()),
               store,'Знайди результат додавання дробів',[])
    assert '1/2 + 1/2' in result['reply']


def test_ui_new_message_cancels_add_and_disables_tools_for_turn(tmp_path, monkeypatch):
    client=Client(calls(call('add_task',{'title':'Перший'})),mem(),
                  text('Звичайна відповідь.'),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Додай задачу перший').run(timeout=30)
    assert at.session_state.pending_action['kind']=='add_task' and store.list_tasks()==[]
    at.chat_input[0].set_value('Розкажи жарт').run(timeout=30)
    assert not at.exception and at.session_state.pending_action is None and store.list_tasks()==[]
    assert client.payloads[2]['tools']==[]
    assert 'Попередню пропозицію скасовано' in at.session_state.history[-1]['content']
    st.cache_resource.clear()


def test_ui_chat_yes_adds_only_displayed_title(tmp_path, monkeypatch):
    client=Client(calls(call('add_task',{'title':'Купити чай'})),mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Додай задачу купити чай').run(timeout=30)
    assert store.list_tasks()==[]
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception and [x['title'] for x in store.list_tasks()]==['Купити чай']
    assert 'Додано задачу' in at.session_state.history[-1]['content']
    st.cache_resource.clear()


def test_math_prompt_leaves_proactive_task_selection(tmp_path, monkeypatch):
    from test_proactive_topic_switch import ui
    client=Client(text(EXERCISES),mem())
    at,store,tasks=ui(tmp_path,monkeypatch,client,['Перша','Друга'])
    assert at.session_state.awaiting_task_choice
    at.chat_input[0].set_value('Мені потрібно 10 завдань на додавання дробів для тесту з математики').run(timeout=30)
    assert not at.exception and at.session_state.history[-1]['content']==EXERCISES
    assert len(store.list_tasks())==2 and not at.session_state.awaiting_task_choice
    assert at.session_state.pending_action is None
    st.cache_resource.clear()
