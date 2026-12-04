"""Layout regression checks; actual scrolling is also checked in a browser."""
import ast
from pathlib import Path
import ollama
import streamlit as st
from streamlit.testing.v1 import AppTest
from openclaw import config
from openclaw.storage import Store
import openclaw.memory
from test_confirmed_actions import FakeMemory, Client


def test_two_bounded_containers_hold_chat_and_tasks_not_the_composer():
    tree=ast.parse((Path(__file__).resolve().parents[1]/'app.py').read_text())
    regions=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.With): continue
        for item in node.items:
            call=item.context_expr
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
                and call.func.attr=='container' and any(k.arg=='height' and isinstance(k.value,ast.Constant)
                                                        and k.value.value==420 for k in call.keywords)):
                regions.append(node)
    assert len(regions)==2
    def calls(region,name):
        return [n for n in ast.walk(region) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Attribute) and n.func.attr==name]
    assert sorted(len(calls(r,'chat_message')) for r in regions)==[0,1]
    assert not any(calls(r,'chat_input') for r in regions)
    assert any(any(isinstance(arg,ast.Constant) and arg.value=='Завершити' for c in calls(r,'button') for arg in c.args) for r in regions)


def test_many_messages_and_tasks_still_render_input_and_matching_buttons(tmp_path,monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr(config,'DATA_DIR',tmp_path)
    monkeypatch.setattr(ollama,'Client',lambda **kw: Client())
    monkeypatch.setattr(openclaw.memory,'MemoryStore',FakeMemory)
    store=Store(tmp_path/'app.sqlite3'); store.save_settings({'user_name':'Роман'})
    tasks=[store.add_task(f'Тестова задача {i}') for i in range(25)]
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run(timeout=30)
    at.session_state.history=[{'role':'user' if i%2 else 'assistant','content':f'Повідомлення {i}'} for i in range(50)]
    at.run(timeout=30)
    assert not at.exception and len(at.chat_message)==50 and len(at.chat_input)==1
    assert at.button(key=f"complete_{tasks[0]['id']}").label=='Завершити'
    assert at.button(key=f"complete_{tasks[-1]['id']}").label=='Завершити'
    at.button(key=f"complete_{tasks[0]['id']}").click().run(timeout=30)
    assert not at.exception and at.session_state.pending_action['task_id']==tasks[0]['id']
    assert not store.get_task(tasks[0]['id'])['done']
    st.cache_resource.clear()
