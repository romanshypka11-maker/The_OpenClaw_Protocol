"""Tool schemas, argument validation, and explicit dispatch."""
from pydantic import BaseModel, Field, ConfigDict, ValidationError

class AddTask(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str = Field(min_length=1, max_length=250, description='Task title')
class ListTasks(BaseModel):
    model_config = ConfigDict(extra='forbid')
class CompleteTask(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task_id: int = Field(gt=0, description='ID obtained from the task list')
class CompleteTaskByTitle(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str = Field(min_length=1, max_length=250, description='Exact title of the task to complete')
class WebSearch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    query: str = Field(min_length=2, max_length=300, description='Search query; do not include private profile or memory unless needed')

SCHEMAS = {'add_task': AddTask, 'list_tasks': ListTasks, 'mark_task_done': CompleteTask, 'complete_task_by_title': CompleteTaskByTitle, 'search_web': WebSearch}
DESCRIPTIONS = {
    'add_task': 'Propose adding one to-do item to the user’s task board only when they clearly ask to track it there. Generating educational exercises, quiz questions or written content is not adding a task. The app asks for confirmation before creating model-proposed items.',
    'list_tasks': 'List the current to-do items including IDs and completion status. Use before marking a task if the ID is unknown.',
    'mark_task_done': 'Mark one existing task done using its ID. Ask for clarification if multiple tasks match. Do not mark tasks done without user intent.',
    'complete_task_by_title': 'Complete an unfinished task by exact title only when the user clearly requests it. Multiple matches require clarification; no match means no completion.',
    'search_web': 'Search the public internet for information. Returns titles, URLs and snippets, not the full content of pages. Use when current information is needed.',
}

def tool_definitions():
    return [{'type':'function', 'function': {'name': name, 'description': DESCRIPTIONS[name], 'parameters': schema.model_json_schema()}} for name, schema in SCHEMAS.items()]

def web_search(query):
    from ddgs import DDGS
    with DDGS(timeout=8) as search:
        rows = list(search.text(query, max_results=5))
    return [{'title': str(r.get('title', ''))[:250], 'url': str(r.get('href', '')), 'snippet': str(r.get('body', ''))[:500]} for r in rows]

def _search_with_retry(query, search_fn):
    """Run one search and retry once only after a DDGSException.

    Each search_fn invocation uses the same validated query. Record only the
    DDGS error type, not its raw message, which can contain sensitive URLs or
    query data. A successful empty result is not an exception and is not retried.
    """
    from ddgs.exceptions import DDGSException

    attempts = []
    for number in (1, 2):
        try:
            results = search_fn(query)
        except DDGSException as exc:
            attempts.append({'attempt': number, 'status': 'error',
                             'error_type': type(exc).__name__})
            if number == 1:
                continue
            return {'status': 'error', 'message':
                    f'Tool failed ({type(exc).__name__}); action was not confirmed.',
                    'attempts': attempts}
        except (ValidationError, ValueError) as exc:
            # Preserve the pre-existing error contract for non-DDGS validation errors.
            attempts.append({'attempt': number, 'status': 'error',
                             'error_type': type(exc).__name__})
            return {'status': 'error', 'message': f'Invalid arguments: {str(exc)[:500]}',
                    'attempts': attempts}
        except Exception as exc:
            # Do not retry unexpected exceptions or expose provider internals.
            attempts.append({'attempt': number, 'status': 'error',
                             'error_type': type(exc).__name__})
            return {'status': 'error', 'message':
                    f'Tool failed ({type(exc).__name__}); action was not confirmed.',
                    'attempts': attempts}
        attempts.append({'attempt': number, 'status': 'success',
                         'result_count': len(results) if isinstance(results, list) else None})
        return {'status': 'success', 'results': results, 'attempts': attempts}
    raise AssertionError('Unreachable bounded search retry state')


def execute_tool(name, args, store, search_fn=web_search):
    if name not in SCHEMAS:
        return {'status':'error', 'message':f'Unknown tool: {name}. Use only registered tools.'}
    try:
        data = SCHEMAS[name].model_validate(args).model_dump()
        if name == 'add_task': return {'status':'success', 'task':store.add_task(data['title'])}
        if name == 'list_tasks': return {'status':'success', 'tasks':store.list_tasks()}
        if name == 'mark_task_done':
            task = store.mark_task_done(data['task_id'])
            return {'status':'success', 'task':task} if task else {'status':'error', 'message':'Task not found. Use list_tasks to find a valid task ID.'}
        if name == 'complete_task_by_title': return store.complete_task_by_title(data['title'])
        if name == 'search_web': return _search_with_retry(data['query'], search_fn)
    except (ValidationError, ValueError) as exc:
        return {'status':'error', 'message':f'Invalid arguments: {str(exc)[:500]}'}
    except Exception as exc:
        # Do not claim success if the network, DB, or provider fails.
        return {'status':'error', 'message':f'Tool failed ({type(exc).__name__}); action was not confirmed.'}
