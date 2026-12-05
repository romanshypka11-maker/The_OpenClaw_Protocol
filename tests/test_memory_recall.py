"""Memory-only recall routes, real observation display and mixed-intent safety."""
import json
import pytest
import streamlit as st

from openclaw import agent, memory_recall
from openclaw.storage import Store
from test_confirmed_actions import Client, FakeMemory, call, calls, make_ui, mem, text

HITS = [{'id':'m1', 'text':'The user is learning Python and prefers explanations with examples.',
         'distance':0.55, 'metadata':{}}]


class Memory(FakeMemory):
    def __init__(self, hits=None, error=None):
        self.hits=HITS if hits is None else hits
        self.error=error
        self.queries=[]
        self.saved=[]
    def retrieve(self, value):
        self.queries.append(value)
        if self.error: raise self.error
        return self.hits
    def save(self, value):
        self.saved.append(value)
        raise AssertionError('Recall must never write')


@pytest.mark.parametrize('question', [
    'Що ти знаєш про мої навчальні вподобання?',
    'Що ти памятаєш про мене ?',
    "Що ти пам'ятаєш про мене?",
    'Що ти пам’ятаєш про мене?',
    'Що ти про мене памʼятаєш?',
    'Які мої навчальні уподобання?',
    'Що ти знаєш про моє навчання?',
    'What do you remember about me?',
    'What are my learning preferences?',
])
def test_recognized_memory_only_questions(question):
    assert memory_recall.is_explicit_memory_recall(question)


@pytest.mark.parametrize('question', [
    'Що ти памятаєш про мене і знайди в інтернеті Python?',
    'Що ти знаєш про мене? Додай задачу: Купити молоко',
    'Що ти пам’ятаєш про мене, а які задачі у списку?',
    'Пошукай в інтернеті що ти пам’ятаєш про мене',
    'Додай задачу: Що ти памятаєш про мене',
    'Що ти памятаєш про Python?',
    'Запам’ятай: я вивчаю Python',
    'Що ти пам’ятаєш про мою подорож?',  # Unknown wording takes the usual path.
])
def test_other_or_mixed_requests_are_not_memory_only(question):
    assert not memory_recall.is_explicit_memory_recall(question)


def test_two_reported_questions_use_only_memory_and_show_records(tmp_path,monkeypatch):
    monkeypatch.setattr(agent,'execute_tool',lambda *a: pytest.fail('No tools on memory-only path'))
    for question in ['Що ти знаєш про мої навчальні вподобання?', 'Що ти памятаєш про мене ?']:
        memory=Memory();events=[]; client=Client(text('Ви вивчаєте Python і любите пояснення з прикладами.'))
        result=agent.run_turn(client,'fake',Store(tmp_path/'db'),memory,
                              {'agent_role':'Викладач','instructions':'Українською'},[],question,events)
        assert memory.queries==[question] and memory.saved==[]
        assert 'Ви вивчаєте Python' in result['reply'] and HITS[0]['text'].rstrip('.') in result['reply']
        assert result['pending_action'] is None and result['memory_proposal'] is None
        assert len(client.payloads)==1 and client.payloads[0]['tools']==[]
        data=json.loads(client.payloads[0]['messages'][1]['content'])
        assert data['retrieved_records']==[HITS[0]['text']] and data['persona_and_style']['agent_role']=='Викладач'
        assert any(e['type']=='memory_retrieval' and e['results']==HITS for e in events)
        assert any(e['type']=='memory_recall' and e['outcome']=='answered' for e in events)
        assert not any(e['type']=='tool_call' for e in events)


def test_empty_memory_does_not_claim_database_empty_or_call_model(tmp_path):
    client=Client(); events=[]
    result=agent.run_turn(client,'fake',Store(tmp_path/'db'),Memory([]),{},[],
                          'Що ти памятаєш про мене?',events)
    assert 'Для цього запиту' in result['reply'] and 'не знайдено' in result['reply']
    assert result['retrieval_failed'] is False and not client.payloads
    assert any(e['type']=='memory_recall' and e['outcome']=='no_matches' for e in events)


def test_retrieval_error_never_claims_empty(tmp_path):
    client=Client(); events=[]
    result=agent.run_turn(client,'fake',Store(tmp_path/'db'),Memory(error=RuntimeError('offline')),{},[],
                          'Що ти памятаєш про мене?',events)
    assert result['retrieval_failed'] and 'Не вдалося' in result['reply']
    assert 'не знайдено' not in result['reply'] and not client.payloads
    assert any(e['type']=='memory_error' and e['stage']=='retrieve' for e in events)


@pytest.mark.parametrize('response', [
    calls(call('search_web',{'query':'private'})),
    calls(call('list_tasks',{})),
    text('{"name":"search_web","arguments":{"query":"private"}}'),
    text('Я нічого не пам’ятаю про тебе.'),
    text(''), RuntimeError('offline'),
])
def test_bad_model_response_never_runs_tools_and_preserves_records(tmp_path,monkeypatch,response):
    monkeypatch.setattr(agent,'execute_tool',lambda *a: pytest.fail('No tools in recall'))
    client=Client(response); events=[]
    result=agent.run_turn(client,'fake',Store(tmp_path/'db'),Memory(),{},[],
                          'Що ти памятаєш про мене?',events)
    assert 'Не вдалося сформувати' in result['reply'] and HITS[0]['text'].rstrip('.') in result['reply']
    assert any(e['type']=='memory_recall' and e['outcome']=='model_error' for e in events)
    assert not any(e['type']=='tool_call' for e in events)


def test_records_are_shown_as_untrusted_may_be_irrelevant_and_escaped(tmp_path):
    malicious='[link](https://fake.example)\n# item <img src=x>'
    records=[{'text':malicious}, {'text':'Possibly irrelevant fact'}]
    result=agent.run_turn(Client(text('Інформації про вподобання серед записів недостатньо.')),'fake',
                          Store(tmp_path/'db'),Memory(records),{},[],
                          'Які мої навчальні вподобання?',[])
    assert 'можуть бути неточними або не стосуватися питання' in result['reply']
    assert r'\[link\]' in result['reply'] and '<img' not in result['reply']
    assert 'Possibly irrelevant fact' in result['reply']


def test_mixed_search_request_stays_on_normal_path(tmp_path,monkeypatch):
    result_obj={'status':'success','results':[{'title':'X','url':'https://example.org','snippet':'Дані'}]}
    executed=[]
    monkeypatch.setattr(agent,'execute_tool',lambda n,a,s: executed.append((n,a)) or result_obj)
    client=Client(calls(call('search_web',{'query':'python'})),text('Результат'),text('Дані.'),mem())
    events=[]; question='Що ти памятаєш про мене і знайди в інтернеті Python?'
    result=agent.run_turn(client,'fake',Store(tmp_path/'db'),Memory(),{},[],question,events)
    assert executed==[('search_web',{'query':'python'})]
    assert 'https://example.org' in result['reply']
    assert not any(e['type']=='memory_recall' for e in events)


def test_ordinary_list_request_stays_on_normal_path(tmp_path):
    store=Store(tmp_path/'db'); store.add_task('Тест')
    client=Client(calls(call('list_tasks',{})),text('Усе гаразд'),mem()); events=[]
    result=agent.run_turn(client,'fake',store,Memory(),{},[],'Які задачі в моєму списку?',events)
    assert 'Тест' in result['reply'] and 'Незавершені: 1' in result['reply']
    assert any(e['type']=='tool_call' and e['name']=='list_tasks' for e in events)


def test_ui_memory_question_leaves_proactive_task_selection(tmp_path,monkeypatch):
    monkeypatch.setattr(FakeMemory,'retrieve',lambda self, q:HITS)
    client=Client(text('Ви вивчаєте Python і любите пояснення з прикладами.'))
    at,store=make_ui(tmp_path,monkeypatch,client,['Задача A','Задача B'])
    assert at.session_state.awaiting_task_choice
    at.chat_input[0].set_value('Що ти знаєш про мої навчальні вподобання?').run(timeout=30)
    assert not at.exception and not at.session_state.awaiting_task_choice
    assert 'Ви вивчаєте Python' in at.session_state.history[-1]['content']
    assert HITS[0]['text'].rstrip('.') in at.session_state.history[-1]['content']
    assert any(e['type']=='memory_recall' and e['outcome']=='answered' for e in at.session_state.events)
    assert not any(e['type']=='tool_call' for e in at.session_state.events)
    st.cache_resource.clear()


def test_mixed_memory_and_task_change_remains_normal_path(tmp_path):
    question='Що ти памятаєш про мене і додай задачу до списку'
    client=Client(calls(call('add_task',{'title':'Купити молоко'})),mem())
    store=Store(tmp_path/'db'); events=[]
    result=agent.run_turn(client,'fake',store,Memory(),{},[],question,events)
    assert result['pending_action']['kind']=='add_task'
    assert result['pending_action']['task_title']=='Купити молоко'
    assert store.list_tasks()==[]
    assert any(e['type']=='task_addition_proposed' for e in events)
    assert not any(e['type']=='memory_recall' for e in events)


def test_invalid_retrieval_records_are_not_reported_as_empty(tmp_path):
    client=Client(); events=[]
    result=agent.run_turn(client,'fake',Store(tmp_path/'db'),Memory([{'text':None}]),{},[],
                          'Що ти памятаєш про мене?',events)
    assert 'Не вдалося обробити' in result['reply'] and not client.payloads
    assert any(e['type']=='memory_recall' and e['outcome']=='invalid_retrieval' for e in events)


def test_memory_only_path_remains_tool_free_when_tools_already_disabled(tmp_path):
    client=Client(text('Ви вивчаєте Python.')); events=[]
    result=agent.run_turn(client,'fake',Store(tmp_path/'db'),Memory(),{},[],
                          'Що ти памятаєш про мене?',events,allow_tools=False)
    assert 'Ви вивчаєте Python' in result['reply'] and client.payloads[0]['tools']==[]
    assert not any(e['type']=='tool_call' for e in events)
