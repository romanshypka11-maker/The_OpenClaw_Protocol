"""Bounded retries for DDGS failures, without live internet or real models."""
import pytest
import streamlit as st
from ddgs.exceptions import DDGSException, TimeoutException

from openclaw import agent, task_proposals
from openclaw.storage import Store
from openclaw.tools import execute_tool
from test_confirmed_actions import Client, call, calls, make_ui, mem, text

HITS = [{'title':'Documentation', 'url':'https://docs.example.org/', 'snippet':'Useful information.'}]


def scripted_search(*outcomes):
    calls_seen=[]
    remaining=iter(outcomes)
    def search(query):
        calls_seen.append(query)
        outcome=next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return search, calls_seen


def run_search(tmp_path, fn, query='test query'):
    return execute_tool('search_web', {'query':query}, Store(tmp_path/'db'), search_fn=fn)


def test_first_success_has_no_retry(tmp_path):
    search, seen=scripted_search(HITS)
    result=run_search(tmp_path,search)
    assert seen==['test query'] and result['results']==HITS
    assert result['attempts']==[{'attempt':1,'status':'success','result_count':1}]


def test_ddgs_failure_then_success_retries_same_query_once(tmp_path):
    search, seen=scripted_search(DDGSException('private provider message'), HITS)
    result=run_search(tmp_path,search)
    assert seen==['test query','test query'] and result['status']=='success'
    assert result['results']==HITS
    assert result['attempts']==[{'attempt':1,'status':'error','error_type':'DDGSException'},
                                {'attempt':2,'status':'success','result_count':1}]
    assert 'private provider message' not in str(result)


def test_two_ddgs_errors_stop_after_second_attempt(tmp_path):
    search, seen=scripted_search(DDGSException('secret1'), DDGSException('secret2'), HITS)
    result=run_search(tmp_path,search)
    assert len(seen)==2 and result['status']=='error'
    assert result['attempts']==[{'attempt':1,'status':'error','error_type':'DDGSException'},
                                {'attempt':2,'status':'error','error_type':'DDGSException'}]
    assert 'secret' not in str(result) and 'results' not in result


def test_ddgs_timeout_subclass_is_retried(tmp_path):
    search,seen=scripted_search(TimeoutException('timeout'),HITS)
    result=run_search(tmp_path,search)
    assert result['status']=='success' and len(seen)==2
    assert result['attempts'][0]['error_type']=='TimeoutException'


def test_successful_empty_result_does_not_retry(tmp_path):
    search,seen=scripted_search([])
    result=run_search(tmp_path,search)
    assert result['status']=='success' and result['results']==[] and len(seen)==1
    assert result['attempts'][0]['result_count']==0


@pytest.mark.parametrize('exception',[RuntimeError('offline'), TimeoutError('offline'), ValueError('bad')])
def test_non_ddgs_errors_are_not_retried(tmp_path,exception):
    search,seen=scripted_search(exception,HITS)
    result=run_search(tmp_path,search)
    assert result['status']=='error' and len(seen)==1
    assert result['attempts'][0]['error_type']==type(exception).__name__


def test_second_non_ddgs_error_is_recorded_and_not_retried(tmp_path):
    search,seen=scripted_search(DDGSException('a'),RuntimeError('private'),HITS)
    result=run_search(tmp_path,search)
    assert result['status']=='error' and len(seen)==2
    assert [a['error_type'] for a in result['attempts']]==['DDGSException','RuntimeError']
    assert 'private' not in str(result)


def test_invalid_query_is_rejected_before_network_or_retry(tmp_path):
    search,seen=scripted_search(HITS)
    result=run_search(tmp_path,search,query='x')
    assert result['status']=='error' and not seen


def test_ui_normal_search_reports_both_attempts_and_model_summary(tmp_path,monkeypatch):
    client=Client(calls(call('search_web',{'query':'Python'})), text('Результат.'),
                  text('Корисні дані.'), mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    search,seen=scripted_search(DDGSException('temporary'),HITS)
    monkeypatch.setattr(agent,'execute_tool',lambda n,a,s:execute_tool(n,a,s,search_fn=search))
    at.chat_input[0].set_value('Знайди в інтернеті Python').run(timeout=30)
    assert not at.exception and seen==['Python','Python']
    assert 'Корисні дані.' in at.session_state.history[-1]['content']
    event=next(e for e in at.session_state.events if e['type']=='tool_call' and e.get('name')=='search_web')
    assert [a['status'] for a in event['result']['attempts']]==['error','success']
    assert event['result']['status']=='success'
    st.cache_resource.clear()


def test_ui_two_errors_show_failure_and_both_attempts(tmp_path,monkeypatch):
    client=Client(calls(call('search_web',{'query':'Python'})), text('Все знайдено.'), mem())
    at,store=make_ui(tmp_path,monkeypatch,client)
    search,seen=scripted_search(DDGSException('first'),DDGSException('second'))
    monkeypatch.setattr(agent,'execute_tool',lambda n,a,s:execute_tool(n,a,s,search_fn=search))
    at.chat_input[0].set_value('Знайди в інтернеті Python').run(timeout=30)
    assert not at.exception and len(seen)==2
    assert 'Не вдалося виконати пошук' in at.session_state.history[-1]['content']
    event=next(e for e in at.session_state.events if e['type']=='tool_call' and e.get('name')=='search_web')
    assert event['result']['status']=='error' and len(event['result']['attempts'])==2
    st.cache_resource.clear()


def test_ui_proactive_retry_remains_approval_gated(tmp_path,monkeypatch):
    client=Client(text('{"kind":"search","query":"python","message":""}'),text('Знайдено дані.'))
    at,store=make_ui(tmp_path,monkeypatch,client,['Навчання'])
    search,seen=scripted_search(DDGSException('temporary'),HITS)
    monkeypatch.setattr(task_proposals,'execute_tool',lambda n,a,s:execute_tool(n,a,s,search_fn=search))
    assert not seen
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception and seen==['python','python']
    event=next(e for e in at.session_state.events if e['type']=='tool_call' and e.get('name')=='search_web')
    assert event['source']=='button_confirmation' and len(event['result']['attempts'])==2
    assert not store.list_tasks()[0]['done']
    assert at.session_state.pending_action['kind']=='mark_task_done'
    st.cache_resource.clear()


def test_retry_can_end_with_a_successful_empty_result(tmp_path):
    search,seen=scripted_search(DDGSException('temporary'),[])
    result=run_search(tmp_path,search)
    assert result['status']=='success' and result['results']==[] and len(seen)==2
    assert result['attempts'][1]=={'attempt':2,'status':'success','result_count':0}
