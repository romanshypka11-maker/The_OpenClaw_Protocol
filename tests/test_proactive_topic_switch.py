"""New questions must not be consumed as selections of proactive task suggestions."""
from pathlib import Path
from types import SimpleNamespace

import ollama
import streamlit as st
from streamlit.testing.v1 import AppTest

import openclaw.agent as agent
import openclaw.memory
from openclaw import config
from openclaw.storage import Store
from openclaw.task_proposals import is_independent_request


class Memory:
    def __init__(self, *args, **kwargs): pass
    def retrieve(self, text): return []
    def list_all(self): return []
    def save(self, fact): return {'saved':True, 'id':'test'}


class Client:
    def __init__(self, *answers): self.answers=iter(answers); self.payloads=[]
    def chat(self, **payload):
        self.payloads.append(payload)
        answer=next(self.answers)
        if isinstance(answer, Exception): raise answer
        return SimpleNamespace(message=answer)


def text(value): return {'role':'assistant','content':value}
def mem(): return text('{"should_save":false}')
def search_call(query):
    return {'role':'assistant','content':'','tool_calls':[{'function':{'name':'search_web','arguments':{'query':query}}}]}


def ui(tmp_path, monkeypatch, client, titles):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: client)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', Memory)
    store=Store(tmp_path/'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    tasks=[store.add_task(title) for title in titles]
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run(timeout=30)
    assert not at.exception
    return at, store, tasks


def test_unrelated_weather_question_runs_chat_from_task_selection(tmp_path, monkeypatch):
    query='погода Львів завтра'; seen=[]
    client=Client(search_call(query), text('Знайшов.'), mem())
    at, store, tasks=ui(tmp_path, monkeypatch, client, ['Презентація', 'Приклади з дробів'])
    assert at.session_state.awaiting_task_choice
    def dispatch(name, args, store):
        seen.append((name,args))
        return {'status':'success', 'results':[{'title':'Прогноз','url':'https://example.org/weather','snippet':'Фрагмент'}]}
    monkeypatch.setattr(agent, 'execute_tool', dispatch)
    question='Яка завтра буде погода у Львові ?'
    at.chat_input[0].set_value(question).run(timeout=30)
    assert not at.exception
    assert seen == [('search_web', {'query':query})]
    assert 'https://example.org/weather' in at.session_state.history[-1]['content']
    assert not at.session_state.awaiting_task_choice and at.session_state.pending_action is None
    assert not any(task['done'] for task in store.list_tasks())
    assert sum(m['role']=='user' and m['content']==question for m in at.session_state.history)==1
    assert not any(e.get('purpose') in ('task_selection','task_proposal') for e in at.session_state.events)
    assert any(e['type']=='task_context_cancelled' and e.get('source')=='independent_request' for e in at.session_state.events)
    assert 'earlier proactive task-choice prompt has been dismissed' in client.payloads[0]['messages'][0]['content']
    st.cache_resource.clear()


def test_unmatched_choice_falls_through_to_normal_chat_once(tmp_path, monkeypatch):
    client=Client(text('{"task_id":null}'), text('Python — це мова програмування.'), mem())
    at, store, _=ui(tmp_path, monkeypatch, client, ['Презентація', 'Дроби'])
    message='Мені цікава мова Python'
    at.chat_input[0].set_value(message).run(timeout=30)
    assert not at.exception
    assert at.session_state.history[-1]['content']=='Python — це мова програмування.'
    assert sum(m['role']=='user' and m['content']==message for m in at.session_state.history)==1
    assert not at.session_state.awaiting_task_choice and at.session_state.pending_action is None
    assert any(e['type']=='task_context_cancelled' and e.get('source')=='unmatched_choice' for e in at.session_state.events)
    assert all(not t['done'] for t in store.list_tasks())
    st.cache_resource.clear()


def test_independent_question_exits_clarification_without_taking_it_as_task_detail(tmp_path, monkeypatch):
    client=Client(text('{"kind":"clarify","message":"Для якої співбесіди?","query":""}'),
                  text('Python — мова програмування.'), mem())
    at, store, tasks=ui(tmp_path, monkeypatch, client, ['Підготуватися до співбесіди'])
    assert at.session_state.task_clarification is not None
    at.chat_input[0].set_value('Що таке Python?').run(timeout=30)
    assert not at.exception
    assert at.session_state.task_clarification is None and at.session_state.pending_action is None
    assert 'Python' in at.session_state.history[-1]['content']
    assert len([e for e in at.session_state.events if e.get('purpose')=='task_proposal' and e['type']=='ollama_request'])==1
    assert not store.get_task(tasks[0]['id'])['done']
    st.cache_resource.clear()


def test_task_selection_timeout_falls_back_to_chat(tmp_path, monkeypatch):
    client=Client(RuntimeError('selection unavailable'), text('Зрозуміло.'), mem())
    at, store, _=ui(tmp_path, monkeypatch, client, ['Перша', 'Друга'])
    at.chat_input[0].set_value('Мені цікава нова тема').run(timeout=30)
    assert not at.exception
    assert at.session_state.history[-1]['content']=='Зрозуміло.'
    assert any(e['type']=='task_choice_error' for e in at.session_state.events)
    assert not any(t['done'] for t in store.list_tasks())
    st.cache_resource.clear()


def test_independent_question_detection_is_conservative():
    assert is_independent_request('Яка завтра буде погода у Львові ?')
    assert is_independent_request('Знайди в інтернеті тести на дроби')
    assert is_independent_request('Розкажи жарт')
    assert not is_independent_request('так')
    assert not is_independent_request('почни з погоди')
    assert not is_independent_request('додавання дробів')
