"""Regression tests for reporting long-term memory retrieval failures."""
import json
from types import SimpleNamespace

from openclaw.agent import run_turn
from openclaw.storage import Store


class FakeClient:
    """Return scripted model messages and capture every chat payload."""
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.payloads = []

    def chat(self, **payload):
        self.payloads.append(payload)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(message=response)


class FakeMemory:
    def __init__(self, error=None, hits=None):
        self.error = error
        self.hits = hits or []

    def retrieve(self, query):
        if self.error:
            raise self.error
        return self.hits

    def save(self, fact):
        return {'saved': True, 'id': 'test'}


def responses():
    return (
        {'role': 'assistant', 'content': 'Підкажи, над яким проєктом працюємо?'},
        {'role': 'assistant', 'content': json.dumps({'should_save': False})},
    )


def test_retrieval_error_is_exposed_to_model_and_result(tmp_path):
    client = FakeClient(*responses())
    events = []
    result = run_turn(client, 'fake', Store(tmp_path / 'db.sqlite3'),
                      FakeMemory(error=RuntimeError('offline')), {'user_name': 'Роман'},
                      [{'role': 'user', 'content': 'Привіт'}], 'Продовжимо?', events)
    assert result['retrieval_failed'] is True
    assert result['reply'] == 'Підкажи, над яким проєктом працюємо?'
    system = client.payloads[0]['messages'][0]['content']
    assert 'Long-term memory retrieval failed for this request.' in system
    assert 'conversation history' in system and 'Роман' in system
    assert client.payloads[0]['messages'][1]['content'] == 'Привіт'
    assert client.payloads[1]['messages'][0]['content'] != system
    assert any(e['type'] == 'memory_error' and e['stage'] == 'retrieve' for e in events)


def test_empty_successful_retrieval_is_not_error(tmp_path):
    client = FakeClient(*responses())
    events = []
    result = run_turn(client, 'fake', Store(tmp_path / 'db.sqlite3'), FakeMemory(),
                      {}, [], 'Привіт', events)
    assert result['retrieval_failed'] is False
    assert 'Long-term memory retrieval failed for this request.' not in client.payloads[0]['messages'][0]['content']
    assert any(e['type'] == 'memory_retrieval' and e['results'] == [] for e in events)
    assert not any(e['type'] == 'memory_error' for e in events)


def test_ollama_error_does_not_hide_retrieval_failure(tmp_path):
    client = FakeClient(RuntimeError('chat server offline'))
    events = []
    result = run_turn(client, 'fake', Store(tmp_path / 'db.sqlite3'),
                      FakeMemory(error=RuntimeError('embedding offline')),
                      {}, [], 'Привіт', events)
    assert result['retrieval_failed'] is True
    assert 'Не вдалося отримати відповідь Ollama' in result['reply']
    assert any(e['type'] == 'memory_error' and e['stage'] == 'retrieve' for e in events)
    assert any(e['type'] == 'ollama_error' for e in events)


def test_memory_decision_error_is_not_retrieval_error(tmp_path):
    client = FakeClient({'role': 'assistant', 'content': 'Привіт!'}, RuntimeError('offline'))
    events = []
    result = run_turn(client, 'fake', Store(tmp_path / 'db.sqlite3'), FakeMemory(),
                      {}, [], 'Привіт', events)
    assert result['retrieval_failed'] is False
    assert result['reply'] == 'Привіт!'
    assert any(e['type'] == 'memory_error' and e['stage'] == 'decision_or_save' for e in events)
