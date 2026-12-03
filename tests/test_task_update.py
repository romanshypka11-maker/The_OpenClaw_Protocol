"""Regression tests for task completion; no live Ollama or network required."""
import json
from types import SimpleNamespace

from openclaw.agent import run_turn, system_message
from openclaw.storage import Store
from openclaw.tools import execute_tool, tool_definitions


class FakeMemory:
    def retrieve(self, text):
        return []
    def save(self, fact):
        return {'saved': True, 'id': 'test'}


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
    def chat(self, **kwargs):
        item = next(self.replies)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(message=item)


def test_tool_by_title_normalized_and_persistent(tmp_path):
    store = Store(tmp_path / 'tasks.db')
    task = store.add_task('Перевірити погоду')
    result = execute_tool('complete_task_by_title', {'title': '  перевірити   ПОГОДУ  '}, store)
    assert result['status'] == 'success'
    assert result['task']['id'] == task['id']
    assert Store(tmp_path / 'tasks.db').list_tasks()[0]['done'] is True
    assert 'complete_task_by_title' in [t['function']['name'] for t in tool_definitions()]


def test_tool_ambiguous_and_no_match_dont_change_tasks(tmp_path):
    store = Store(tmp_path / 'tasks.db')
    store.add_task('Перевірити погоду')
    store.add_task('Перевірити погоду')
    ambiguous = execute_tool('complete_task_by_title', {'title': 'Перевірити погоду'}, store)
    assert ambiguous['status'] == 'error'
    assert ambiguous['match_count'] == 2
    assert len(ambiguous['candidates']) == 2
    no_match = execute_tool('complete_task_by_title', {'title': 'Перевірити'}, store)
    assert no_match['status'] == 'error'
    assert all(not task['done'] for task in store.list_tasks())


def test_already_completed_not_completed_again_by_title(tmp_path):
    store = Store(tmp_path / 'tasks.db')
    task = store.add_task('Погода')
    store.mark_task_done(task['id'])
    result = execute_tool('complete_task_by_title', {'title': 'Погода'}, store)
    assert result['status'] == 'error'


def test_title_search_not_limited_to_latest_100(tmp_path):
    store = Store(tmp_path / 'tasks.db')
    old = store.add_task('Стара задача')
    for i in range(101):
        store.add_task(f'Інша задача {i}')
    assert old['id'] not in [t['id'] for t in store.list_tasks()]
    result = execute_tool('complete_task_by_title', {'title': 'Стара задача'}, store)
    assert result['status'] == 'success' and result['task']['id'] == old['id']


def test_agent_tracks_title_completion(tmp_path):
    store = Store(tmp_path / 'tasks.db')
    task = store.add_task('Погода')
    client = FakeClient([
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': 'complete_task_by_title', 'arguments': {'title': 'Погода'}}}]},
        {'role': 'assistant', 'content': json.dumps({'should_save': False})},
    ])
    events = []
    result = run_turn(client, 'fake', store, FakeMemory(), {}, [], 'Заверши Погода', events)
    assert result['completed_tasks'] == []
    assert result['task_changed'] is False
    assert result['pending_action']['task_id'] == task['id']
    assert store.get_task(task['id'])['done'] is False
    assert any(e['type'] == 'task_completion_proposed' for e in events)
    assert not any(e['type'] == 'tool_call' and e.get('name') == 'complete_task_by_title' for e in events)


def test_confirmation_proposal_survives_memory_decision_error(tmp_path):
    store = Store(tmp_path / 'tasks.db')
    task = store.add_task('Погода')
    client = FakeClient([
        {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': 'mark_task_done', 'arguments': {'task_id': task['id']}}}]},
        RuntimeError('offline'),
    ])
    result = run_turn(client, 'fake', store, FakeMemory(), {}, [], 'Заверши задачу', [])
    assert result['completed_tasks'] == []
    assert result['pending_action']['task_id'] == task['id']
    assert store.get_task(task['id'])['done'] is False


def test_system_prompt_formats_search_placeholder():
    assert '{snippet}' in system_message({}, [])
