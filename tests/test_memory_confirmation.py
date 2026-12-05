"""Memory writes require an explicit, separate UI button and persist on approval."""
from pathlib import Path
from types import SimpleNamespace

import ollama
import streamlit as st
from streamlit.testing.v1 import AppTest

from openclaw import agent, config
import openclaw.memory
from openclaw.memory import MemoryStore
from openclaw.storage import Store
from test_confirmed_actions import Client, call, calls, mem, text


class Embed:
    def embed(self, **kwargs): return {'embeddings': [[1.0, 0.0, 0.0]]}


def ui(tmp_path, monkeypatch, client, task_titles=()):
    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    memory = MemoryStore(tmp_path/'chroma', Embed(), 'fake-embed')
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', lambda *a, **kw: memory)
    monkeypatch.setattr(ollama, 'Client', lambda **kw: client)
    store = Store(tmp_path/'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    for title in task_titles: store.add_task(title)
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run(timeout=30)
    assert not at.exception
    return at, store, memory


def proposal(value):
    import json
    return text(json.dumps({'should_save':True, 'fact':value}, ensure_ascii=False))


def test_agent_returns_proposal_without_saving_any_fact(tmp_path):
    memory=MemoryStore(tmp_path/'chroma',Embed(),'fake-embed'); events=[]
    result=agent.run_turn(Client(text('Зрозуміло.'),proposal('user has a pet dog')),
                          'fake',Store(tmp_path/'db.sqlite'),memory,{},[],'Я вивчаю Python',events)
    assert result['memory_proposal']=='user has a pet dog'
    assert memory.list_all()==[]
    assert not any(e['type']=='memory_write' for e in events)
    assert any(e['type']=='memory_proposed' for e in events)


def test_ui_rejects_hallucinated_fact_without_chroma_write(tmp_path, monkeypatch):
    client=Client(text('Не знаю.'),proposal('user has a pet dog'))
    at,store,memory=ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Я вивчаю Python').run(timeout=30)
    assert not at.exception and memory.list_all()==[]
    assert at.session_state.pending_memory['fact']=='user has a pet dog'
    assert 'Я вивчаю Python' in at.session_state.pending_memory['source']
    at.button(key='reject_memory').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_memory is None and memory.list_all()==[]
    assert any(e['type']=='memory_proposal_cancelled' for e in at.session_state.events)
    st.cache_resource.clear()


def test_ui_confirm_saves_exact_fact_and_persists_across_new_memory_instance(tmp_path, monkeypatch):
    fact='Роман вивчає Python і любить приклади'
    at,store,memory=ui(tmp_path,monkeypatch,Client(text('Зрозуміло.'),proposal(fact)))
    at.chat_input[0].set_value('Запам’ятай: я вивчаю Python і люблю приклади').run(timeout=30)
    assert not at.exception and memory.list_all()==[]
    at.button(key='confirm_memory').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_memory is None
    assert [r['text'] for r in memory.list_all()]==[fact]
    assert [r['text'] for r in MemoryStore(tmp_path/'chroma',Embed(),'fake-embed').list_all()]==[fact]
    writes=[e for e in at.session_state.events if e['type']=='memory_write']
    assert len(writes)==1 and writes[0]['fact']==fact and writes[0]['source']=='memory_confirmation_button'
    # Another rerun or a normal message must not repeat the write.
    at.run(timeout=30)
    assert not at.exception and len(memory.list_all())==1
    st.cache_resource.clear()


def test_chat_yes_never_approves_memory_only(tmp_path, monkeypatch):
    client=Client(text('Зрозуміло.'),proposal('user likes travel'),text('Добре.'),mem())
    at,store,memory=ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Я подорожую').run(timeout=30)
    assert at.session_state.pending_memory and memory.list_all()==[]
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception and at.session_state.pending_memory and memory.list_all()==[]
    assert not any(e['type']=='memory_write' for e in at.session_state.events)
    st.cache_resource.clear()


def test_task_and_memory_confirmation_are_independent(tmp_path, monkeypatch):
    client=Client(calls(call('add_task',{'title':'Купити каву'})),proposal('Я люблю каву'))
    at,store,memory=ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Додай задачу і запам’ятай, що я люблю каву').run(timeout=30)
    assert not at.exception and at.session_state.pending_action['kind']=='add_task'
    assert at.session_state.pending_memory['fact']=='Я люблю каву'
    at.chat_input[0].set_value('так').run(timeout=30)
    assert not at.exception and len(store.list_tasks())==1 and memory.list_all()==[]
    assert at.session_state.pending_memory is not None
    at.button(key='reject_memory').click().run(timeout=30)
    assert memory.list_all()==[] and len(store.list_tasks())==1
    st.cache_resource.clear()


def test_new_candidate_does_not_replace_existing_pending_fact(tmp_path, monkeypatch):
    client=Client(text('Добре.'),proposal('Перший факт'),text('Так.'),proposal('Другий факт'))
    at,store,memory=ui(tmp_path,monkeypatch,client)
    at.chat_input[0].set_value('Факт один').run(timeout=30)
    at.chat_input[0].set_value('Факт два').run(timeout=30)
    assert not at.exception and memory.list_all()==[]
    assert at.session_state.pending_memory['fact']=='Перший факт'
    assert any(e['type']=='memory_proposal_queued' for e in at.session_state.events)
    assert at.session_state.memory_queue[0]['fact']=='Другий факт'
    at.button(key='reject_memory').click().run(timeout=30)
    assert at.session_state.pending_memory['fact']=='Другий факт' and memory.list_all()==[]
    st.cache_resource.clear()


def test_ui_failed_memory_write_keeps_candidate_for_retry(tmp_path, monkeypatch):
    at,store,memory=ui(tmp_path,monkeypatch,Client(text('Так.'),proposal('Факт')))
    at.chat_input[0].set_value('Запам’ятай факт').run(timeout=30)
    original=memory.save
    def failed(_): raise RuntimeError('offline')
    monkeypatch.setattr(memory,'save',failed)
    at.button(key='confirm_memory').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_memory['fact']=='Факт' and memory.list_all()==[]
    assert any(e['type']=='memory_error' and e['stage']=='confirmed_write' for e in at.session_state.events)
    monkeypatch.setattr(memory,'save',original)
    at.button(key='confirm_memory').click().run(timeout=30)
    assert not at.exception and [x['text'] for x in memory.list_all()]==['Факт']
    st.cache_resource.clear()


def test_memory_request_leaves_task_selection_and_proposes_fact(tmp_path, monkeypatch):
    client=Client(text('Зрозуміло.'),proposal('Роман вивчає Python'))
    at,store,memory=ui(tmp_path,monkeypatch,client,['Перша','Купити молоко'])
    assert at.session_state.awaiting_task_choice
    at.chat_input[0].set_value('Запам’ятай: я вивчаю Python').run(timeout=30)
    assert not at.exception and not at.session_state.awaiting_task_choice
    assert at.session_state.pending_action is None and at.session_state.pending_memory['fact']=='Роман вивчає Python'
    assert memory.list_all()==[] and not any(e.get('purpose')=='task_selection' for e in at.session_state.events)
    st.cache_resource.clear()


def test_clearing_chat_cancels_pending_memory_but_not_stored_records(tmp_path, monkeypatch):
    at,store,memory=ui(tmp_path,monkeypatch,Client(text('Так.'),proposal('Новий факт')))
    memory.save('Існуючий факт')
    at.chat_input[0].set_value('Запам’ятай новий факт').run(timeout=30)
    assert at.session_state.pending_memory
    next(b for b in at.button if b.label=='Очистити поточний чат').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_memory is None
    assert [r['text'] for r in memory.list_all()]==['Існуючий факт']
    st.cache_resource.clear()


def test_existing_duplicate_is_not_saved_again(tmp_path, monkeypatch):
    fact='Роман вивчає Python'
    at,store,memory=ui(tmp_path,monkeypatch,Client(text('Зрозуміло.'),proposal(fact)))
    memory.save(fact)
    at.chat_input[0].set_value('Запам’ятай: я вивчаю Python').run(timeout=30)
    at.button(key='confirm_memory').click().run(timeout=30)
    assert not at.exception and at.session_state.pending_memory is None
    assert len(memory.list_all())==1 and 'уже є' in at.session_state.memory_notice
    assert any(e['type']=='memory_write' and e['result'].get('reason')=='duplicate' for e in at.session_state.events)
    st.cache_resource.clear()


def test_non_confirmation_message_during_pending_action_only_proposes_memory(tmp_path, monkeypatch):
    client=Client(text('{"kind":"search","query":"погода Львів","message":""}'),
                  text('Гаразд.'),proposal('Роман вивчає Python'))
    at,store,memory=ui(tmp_path,monkeypatch,client,['Погода'])
    assert at.session_state.pending_action['kind']=='search_web'
    at.chat_input[0].set_value('Запам’ятай: я вивчаю Python').run(timeout=30)
    assert not at.exception and at.session_state.pending_action is None
    assert at.session_state.pending_memory['fact']=='Роман вивчає Python' and memory.list_all()==[]
    assert client.payloads[1]['tools']==[]
    assert not any(e['type']=='tool_call' for e in at.session_state.events)
    st.cache_resource.clear()
