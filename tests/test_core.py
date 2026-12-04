import json
from types import SimpleNamespace
from openclaw.agent import run_turn
from openclaw.storage import Store
from openclaw.tools import execute_tool

class FakeMemory:
    def __init__(self): self.saved=[]; self.queries=[]
    def retrieve(self, text): self.queries.append(text); return []
    def save(self, fact): self.saved.append(fact); return {'saved':True, 'id':'mock'}

class FakeClient:
    def __init__(self, replies): self.replies=iter(replies); self.payloads=[]
    def chat(self, **kwargs):
        self.payloads.append(kwargs)
        return SimpleNamespace(message=next(self.replies))

def test_task_persistence_and_validation(tmp_path):
    store=Store(tmp_path/'tasks.db')
    assert execute_tool('add_task', {'title':'Погода'}, store)['status']=='success'
    assert Store(tmp_path/'tasks.db').list_tasks()[0]['title']=='Погода'
    assert execute_tool('mark_task_done', {'task_id':1}, store)['task']['done'] is True
    assert execute_tool('mark_task_done', {'task_id':999}, store)['status']=='error'
    assert execute_tool('mark_task_done', {'task_id':-1}, store)['status']=='error'
    assert execute_tool('run_shell', {'command':'ls'}, store)['status']=='error'

def test_agent_proposes_task_addition_and_processes_memory(tmp_path):
    store=Store(tmp_path/'tasks.db'); memory=FakeMemory(); events=[]
    client=FakeClient([
        {'role':'assistant','content':'','tool_calls':[{'function':{'name':'add_task','arguments':{'title':'Купити каву'}}}]},
        {'role':'assistant','content':json.dumps({'should_save':True,'fact':'Користувач любить каву'})},
    ])
    result=run_turn(client,'fake-model',store,memory,{},[],'Додай задачу і запам’ятай, що я люблю каву',events)
    assert 'Додати до списку задачу «Купити каву»?' in result['reply']
    assert result['pending_action']=={'kind':'add_task','task_title':'Купити каву'}
    assert result['task_changed'] is False and store.list_tasks()==[]
    assert memory.saved==[] and memory.queries
    assert result['memory_proposal']=='Користувач любить каву'
    assert any(e['type']=='memory_proposed' for e in events)
    assert not any(e['type']=='memory_write' for e in events)
    assert any(e['type']=='task_addition_proposed' for e in events)
    assert not any(e['type']=='tool_call' and e.get('name')=='add_task' for e in events)
    assert len([e for e in events if e['type']=='ollama_request'])==2


def test_web_search_error_is_not_success(tmp_path):
    def broken(_): raise TimeoutError('offline')
    result=execute_tool('search_web', {'query':'weather'}, Store(tmp_path/'x.db'), search_fn=broken)
    assert result['status']=='error'

def test_persistent_vector_store_with_fake_embeddings(tmp_path):
    from openclaw.memory import MemoryStore
    class FakeEmbed:
        def embed(self, **kwargs): return {'embeddings':[[1., 0., 0.]]}
    memory=MemoryStore(tmp_path/'chroma',FakeEmbed(),'mock-embed')
    assert memory.save('Я вивчаю Python')['saved']
    assert not memory.save('Я вивчаю Python')['saved']
    restored=MemoryStore(tmp_path/'chroma',FakeEmbed(),'mock-embed')
    assert restored.retrieve('Python')[0]['text']=='Я вивчаю Python'
    mid=restored.list_all()[0]['id']; restored.delete(mid)
    assert restored.list_all()==[]
