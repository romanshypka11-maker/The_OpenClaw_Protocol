"""Golden traces from before the module split, using fake Ollama and storage."""
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import openclaw.agent as agent
from openclaw.storage import Store


def msg(content):
    return {'role': 'assistant', 'content': content}


def calls(name, arguments):
    return {'role': 'assistant', 'content': '',
            'tool_calls': [{'function': {'name': name, 'arguments': arguments}}]}


class FakeClient:
    def __init__(self, messages):
        self.messages = iter(messages)

    def chat(self, **kwargs):
        value = next(self.messages)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(message=value)


class FakeMemory:
    def retrieve(self, text):
        return []


def normalize(value):
    """Drop wall-clock data while keeping payloads, outcomes and ordering."""
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items() if key not in ('time', 'created_at')}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)', 'TIMESTAMP', value)
        return re.sub(r'Current UTC date: \d{4}-\d{2}-\d{2}', 'Current UTC date: DATE', value)
    return value


def capture_scenarios():
    """Capture distinct decision paths for comparison with pre-split traces."""
    scenarios = {
        'direct_reply': ('Привіт', [msg('Вітаю!'), msg('{"should_save":false}')]),
        'list_mixed': ('Які задачі?', [calls('list_tasks', {}), msg('Усі задачі завершені.'), msg('{"should_save":false}')]),
        'search_success': ('Знайди в інтернеті Python', [calls('search_web', {'query':'Python'}), msg('Результат'), msg('Фрагмент даних.'), msg('{"should_save":false}')]),
        'search_failure': ('Знайди в інтернеті збій', [calls('search_web', {'query':'error'}), msg('Все знайдено.'), msg('{"should_save":false}')]),
        'task_completion': ('Заверши задачу', [calls('mark_task_done', {'task_id': 1}), msg('{"should_save":false}')]),
        'direct_add': ('Додай задачу: Тест', [msg('{"should_save":false}')]),
        'guarded_write': ('Напиши привітання', [calls('add_task', {'title':'Не просили'}), msg('Вітаю!'), msg('{"should_save":false}')]),
        'memory_candidate': ('Я вивчаю Python', [msg('Чудово!'), msg('{"should_save":true,"fact":"Вивчає Python"}')]),
        'textual_retry': ('Покажи інформацію', [msg('{"name":"unknown","arguments":{}}'), msg('Відповідь.'), msg('{"should_save":false}')]),
        'native_search_retry': ('Пошукай в інтернеті Python', [msg('{"name":"search_web","arguments":{"query":"Python"}}'), calls('search_web', {'query':'Python'}), msg('Фрагмент даних.'), msg('{"should_save":false}')]),
    }
    outputs = {}
    original = agent.execute_tool
    try:
        for name, (question, messages) in scenarios.items():
            with tempfile.TemporaryDirectory() as directory:
                store = Store(Path(directory) / 'db')
                store.add_task('Незавершена'); done = store.add_task('Завершена'); store.mark_task_done(done['id'])
                def dispatch(tool, arguments, store):
                    if tool == 'search_web':
                        if arguments.get('query') == 'error':
                            return {'status':'error', 'message':'offline'}
                        return {'status':'success', 'results':[{'title':'Джерело', 'url':'https://example.org/', 'snippet':'Фрагмент даних.'}]}
                    return original(tool, arguments, store)
                agent.execute_tool = dispatch
                events = []
                result = agent.run_turn(FakeClient(messages), 'fake', store, FakeMemory(),
                    {'agent_name':'Luma', 'agent_role':'Teacher', 'instructions':'Ukrainian'}, [], question, events)
                outputs[name] = normalize({'result': result, 'events': events, 'tasks':store.list_tasks()})
    finally:
        agent.execute_tool = original
    return outputs


def test_golden_traces_match_before_split():
    """Refactoring must preserve results, tool events and Ollama request payloads."""
    expected = json.loads((Path(__file__).parent / 'fixtures' / 'refactor_baseline.json').read_text(encoding='utf-8'))
    # This scenario intentionally changed: summaries with links now retry once.
    expected.pop('summary_rejected')
    actual = capture_scenarios()
    # Memory-decision instructions and search-summary presentation intentionally
    # changed since the pre-refactor trace. Keep every other payload/event check.
    from openclaw.prompts import MEMORY_PROMPT
    for scenario in expected.values():
        for event in scenario['events']:
            if event.get('type') == 'ollama_request' and event.get('purpose') == 'memory_decision':
                event['payload']['messages'][0]['content'] = MEMORY_PROMPT
        reply = scenario['result']['reply']
        old = 'Підсумок моделі за пошуковими фрагментами (може містити помилки; перевір джерела, сторінки не відкривалися):\n\n'
        if reply.startswith(old):
            reply = reply[len(old):].replace('\n\nДжерела з пошуку:', '\n\nПідсумок може містити помилки; сторінки не відкривалися.\n\nДжерела з пошуку:', 1)
            scenario['result']['reply'] = reply
    assert actual == expected


def test_package_layers_import_independently():
    """Helpers do not depend on agent.py, preventing circular import chains."""
    from openclaw import answer_renderer, events, memory_proposal, prompts, recovery
    from openclaw import response_guards, search_summary, task_intent, task_results
    assert callable(answer_renderer.render_turn_answer)
    assert callable(memory_proposal.propose_memory)
    assert callable(search_summary.summarize_search_results)
    assert callable(task_results._render_task_snapshot)
    assert callable(recovery._retry_structured_search)
    assert callable(events.emit) and callable(task_intent.explicit_task_title)
    assert callable(response_guards._suspect_unverified_answer) and prompts.SYSTEM
    # Existing public imports keep resolving while callers migrate gradually.
    assert agent.system_message is prompts.system_message
    assert agent.explicit_task_title is task_intent.explicit_task_title
    assert agent.summarize_search_results is search_summary.summarize_search_results


if __name__ == '__main__':
    print(json.dumps(capture_scenarios(), ensure_ascii=False, indent=2, sort_keys=True))
