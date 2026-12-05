"""Streamlit UI. Requires a running local Ollama server and downloaded models."""
import streamlit as st
import ollama
from openclaw import config
from openclaw.agent import run_turn
from openclaw.events import emit
from openclaw.task_intent import explicit_task_title, explicit_completion_id
from openclaw.tools import execute_tool
from openclaw.memory import MemoryStore
from openclaw.storage import Store
from openclaw.task_proposals import propose_task_help, execute_confirmed_action, find_pending_task, choose_task_from_message, is_independent_request

st.set_page_config(page_title='OpenClaw · local agent', page_icon='🦞', layout='wide')

@st.cache_resource
def init_services():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    client = ollama.Client(host=config.OLLAMA_HOST, timeout=90)
    store = Store(config.DATA_DIR / 'app.sqlite3')
    memory = MemoryStore(config.DATA_DIR / 'chroma', client, config.EMBED_MODEL)
    return client, store, memory

try:
    client, store, memory = init_services()
except Exception as exc:
    st.error(f'Не вдалося створити локальні сховища: {type(exc).__name__}: {exc}')
    st.stop()

for k,v in {'history':[], 
            'events':[], 
            'pending_memory':None,
            'memory_queue':[],
            'memory_notice':None,
            'memory_warning_indices':set(),
            'retrieval_warning':False,
            'pending_action':None,
            'search_edit_sequence':0,
            'task_clarification':None,
            'awaiting_task_choice':False}.items():
    if k not in st.session_state: st.session_state[k]=v

def add_task_proposal(task, detail=None):
    """Ask the model for a tool-free suggestion and store a bounded pending action."""
    st.session_state.pending_action = None
    st.session_state.task_clarification = None
    st.session_state.awaiting_task_choice = False
    proposal = propose_task_help(client, config.CHAT_MODEL, task, st.session_state.events, detail)
    st.session_state.pending_action = proposal['pending_action']
    if proposal['pending_action'] and proposal['pending_action']['kind'] == 'search_web':
        st.session_state.search_edit_sequence += 1
    st.session_state.task_clarification = proposal['clarification']
    st.session_state.history.append({'role': 'assistant', 'content': proposal['message']})


def update_proactive():
    """Suggest help once for the current event without selecting among multiple tasks."""
    pending = [task for task in store.list_tasks() if not task['done']]
    if not pending:
        return
    st.session_state.pending_action = None
    st.session_state.task_clarification = None
    st.session_state.awaiting_task_choice = False
    if len(pending) == 1:
        task = pending[0]
        message = f"Є незавершена задача #{task['id']} «{task['title']}». Запропоную, як допомогти."
        emit(st.session_state.events, 'proactive_check', task_id=task['id'], message=message)
        st.session_state.history.append({'role': 'assistant', 'content': message})
        add_task_proposal(task)
    else:
        # Display a bounded list and let the user select on the task board.
        labels = '; '.join(f"#{task['id']} «{task['title']}»" for task in pending[:5])
        suffix = ' та інші' if len(pending) > 5 else ''
        message = f"Незавершені задачі: {labels}{suffix}. Обери на дошці, з якою допомогти."
        st.session_state.awaiting_task_choice = True
        emit(st.session_state.events, 'proactive_check', message=message)
        st.session_state.history.append({'role': 'assistant', 'content': message})


def handle_confirmed_action(source, user_message):
    """Consume approval once, recheck the task and execute the previously displayed action."""
    action = st.session_state.pending_action
    if action['kind'] == 'search_web' and not (2 <= len(action['query'].strip()) <= 300):
        st.warning('Пошуковий запит має містити щонайменше 2 символи після обрізання крайніх пробілів і не більше 300 символів.')
        return False
    st.session_state.pending_action = None
    st.session_state.task_clarification = None
    st.session_state.history.append({'role': 'user', 'content': user_message})
    result = execute_confirmed_action(action, store, st.session_state.events, source=source,
                                      client=client, model=config.CHAT_MODEL, profile=profile)
    st.session_state.history.append({'role': 'assistant', 'content': result['reply']})
    st.session_state.pending_action = result['next_action']
    if result['completed_task']:
        queue_completed_task_memory(result['completed_task'])
        update_proactive()
    return True



def queue_memory_proposal(result, source_message):
    """Queue separate candidates without replacing an unresolved confirmation.

    The queue is bounded and session-only; each entry still needs its own click.
    """
    fact = result.get('memory_proposal')
    if not fact:
        return
    candidate = {'fact':fact, 'source':source_message}
    if st.session_state.pending_memory is None:
        st.session_state.pending_memory = candidate
    elif len(st.session_state.memory_queue) < 20:
        st.session_state.memory_queue.append(candidate)
        emit(st.session_state.events, 'memory_proposal_queued', queued=len(st.session_state.memory_queue))
        st.session_state.memory_notice = 'Нову пропозицію пам’яті додано в чергу; кожна потребує окремого рішення.'
    else:
        emit(st.session_state.events, 'memory_proposal_skipped', reason='queue_full')
        st.session_state.memory_notice = 'Черга пропозицій пам’яті заповнена; нову пропозицію не додано.'


def queue_completed_task_memory(task):
    """Propose the actual task transition; never write memory automatically."""
    if not isinstance(task, dict) or not task.get('done') or not isinstance(task.get('title'), str):
        return
    title = task['title'].strip()
    if not title:
        return
    fact = f'Користувач завершив задачу «{title}».'
    # SQLite titles created by tools are bounded; guard older manually-created data.
    if len(fact) > 500:
        emit(st.session_state.events, 'memory_proposal_skipped', reason='completed_task_title_too_long')
        st.session_state.memory_notice = 'Назва завершеної задачі надто довга для пропозиції пам’яті.'
        return
    emit(st.session_state.events, 'completed_task_memory_proposed', task_id=task.get('id'), fact=fact)
    queue_memory_proposal({'memory_proposal':fact}, f"Підтверджено завершення задачі #{task.get('id')}: {title}")


def advance_memory_proposal():
    """Show the next candidate without accepting it."""
    st.session_state.pending_memory = (st.session_state.memory_queue.pop(0)
                                       if st.session_state.memory_queue else None)


def confirm_memory_proposal():
    """Save the exact displayed candidate after a dedicated button click only."""
    pending = st.session_state.pending_memory
    if not pending:
        return
    fact = pending['fact']
    try:
        result = memory.save(fact)
        if not isinstance(result, dict):
            raise ValueError('Invalid memory result')
        emit(st.session_state.events, 'memory_write', fact=fact, result=result, source='memory_confirmation_button')
        if result.get('saved'):
            advance_memory_proposal()
            st.session_state.memory_notice = 'Факт збережено в пам’яті.'
        elif result.get('reason') == 'duplicate':
            advance_memory_proposal()
            st.session_state.memory_notice = 'Такий факт уже є в пам’яті; новий запис не створено.'
        else:
            st.session_state.memory_notice = 'Не вдалося зберегти факт. Можна повторити або скасувати.'
    except Exception as exc:
        emit(st.session_state.events, 'memory_error', stage='confirmed_write', error=f'{type(exc).__name__}: {str(exc)[:300]}')
        st.session_state.memory_notice = 'Не вдалося зберегти факт. Можна повторити або скасувати.'


def process_chat_message(prompt, proactive_dismissed=False):
    """Handle a genuine user chat message exactly once, preserving UI diagnostics."""
    kwargs = {'proactive_choice_dismissed': True} if proactive_dismissed else {}
    result = run_turn(client, config.CHAT_MODEL, store, memory, profile,
                      st.session_state.history, prompt, st.session_state.events, **kwargs)
    st.session_state.pending_action = result.get('pending_action')
    if result['retrieval_failed']:
        st.session_state.memory_warning_indices.add(len(st.session_state.history) + 1)
    st.session_state.history.extend([
        {'role': 'user', 'content': prompt},
        {'role': 'assistant', 'content': result['reply']},
    ])
    st.session_state.retrieval_warning = result['retrieval_failed']
    queue_memory_proposal(result, prompt)
    if result['completed_tasks']:
        for task in result['completed_tasks']:
            queue_completed_task_memory(task)
        update_proactive()


if not st.session_state.get('boot_checked'):
    st.session_state.boot_checked=True
    update_proactive()

saved = store.get_settings()
# Existing profiles are never overwritten or forced through onboarding.
profile_keys = ('user_name', 'user_info', 'agent_name', 'agent_role', 'instructions')

with st.sidebar:
    st.markdown('## 🦞 OpenClaw')
    st.caption('LOCAL AGENT · STARTER')
    if st.button('Налаштувати профіль', key='open_profile_setup'):
        st.session_state.open_onboarding = True
        st.rerun()
    st.caption(
        'Профіль і стиль передаються чат-моделі з кожним запитом. '
        'Факти в довгостроковій пам’яті додаються лише за результатами пошуку.'
    )
    with st.form('settings'):
        user_name=st.text_input('Ім’я користувача', value=saved.get('user_name', ''), placeholder='Як до тебе звертатися?')
        user_info=st.text_area(
            'Профіль користувача', value=saved.get('user_info', ''), height=75,
            placeholder='Наприклад: вивчаю Python і готуюся до співбесіди.',
            help='Основна інформація, яку агент враховує під час відповіді. Не додавай паролі чи секрети.',
        )
        agent_name=st.text_input('Ім’я агента', value=saved.get('agent_name','Luma'))
        agent_role=st.text_input('Роль агента', value=saved.get('agent_role','Personal assistant'))
        instructions=st.text_area(
            'Системні інструкції',
            value=saved.get('instructions', 'Відповідай українською, дружньо та стисло.'),
            height=100,
            help='Наприклад: пояснюй на прикладах і відповідай стисло.',
        )
        if st.form_submit_button('Зберегти налаштування',use_container_width=True):
            store.save_settings({'user_name':user_name,'user_info':user_info,'agent_name':agent_name,
                                 'agent_role':agent_role,'instructions':instructions})
            st.success('Збережено. Налаштування застосуються до наступного запиту.')
    st.divider()
    st.caption(f'LLM: {config.CHAT_MODEL}\n\nEmbeddings: {config.EMBED_MODEL}\n\nOllama: {config.OLLAMA_HOST}')
    st.caption('Локальний однокористувацький прототип. Web search надсилає пошуковий запит зовнішньому провайдеру.')

saved = store.get_settings()
is_new_profile = not any(key in saved for key in profile_keys)
show_onboarding = st.session_state.get('open_onboarding', False) or (
    is_new_profile and 'onboarding_status' not in saved
)
# Merge defaults even when the database contains only onboarding metadata.
profile = {
    'user_name': '',
    'user_info': '',
    'agent_name': 'Luma',
    'agent_role': 'Personal assistant',
    'instructions': 'Відповідай українською, дружньо та стисло.',
    **saved,
}

st.title('Твій AI-компаньйон 🦞')
st.caption('Локальний агент · пам’ять · інструменти · прозорість')

if show_onboarding:
    st.subheader('Знайомство з агентом')
    st.write(
        'За бажанням розкажи трохи про себе та свої вподобання. '
        'Ці налаштування можна змінити пізніше в бічній панелі.'
    )
    st.caption(
        'Профіль і стиль передаються налаштованій чат-моделі Ollama; '
        'пошукові запити можуть надсилатися зовнішньому сервісу. Не вводь секрети.'
    )
    with st.form('onboarding_form'):
        setup_name = st.text_input(
            'Як до тебе звертатися?', value=profile['user_name'], key='setup_name'
        )
        setup_info = st.text_area(
            'Інтереси та цілі', value=profile['user_info'], key='setup_info',
            placeholder='Наприклад: вивчаю Python і готуюся до співбесіди.',
        )
        setup_style = st.text_area(
            'Як агенту відповідати?', value=profile['instructions'], key='setup_style',
            placeholder='Наприклад: українською, коротко та з прикладами.',
        )
        save_col, skip_col = st.columns(2)
        with save_col:
            save_setup = st.form_submit_button('Зберегти профіль')
        with skip_col:
            skip_setup = st.form_submit_button('Пропустити')

        if save_setup:
            # Save only profile fields; existing persona and unrelated settings stay intact.
            store.save_settings({
                'user_name': setup_name.strip(),
                'user_info': setup_info.strip(),
                'instructions': setup_style.strip(),
                'onboarding_status': 'completed',
            })
            st.session_state.open_onboarding = False
            st.rerun()
        elif skip_setup:
            # Persist dismissal without saving or clearing any profile fields.
            store.save_settings({'onboarding_status': 'skipped'})
            st.session_state.open_onboarding = False
            st.rerun()

chat_tab, debug_tab = st.tabs(['Агент', 'Under the Hood'])
with chat_tab:
    left,right=st.columns([1.7,1], gap='large')
    with left:
        st.subheader('Чат')
        # Separate fixed-height viewports prevent chat history from pushing the board away.
        with st.container(height=420, border=True):
            if not st.session_state.history: st.info('Напиши повідомлення або додай задачу на дошці.')
            for index, msg in enumerate(st.session_state.history):
                with st.chat_message(msg['role']):
                    if index in st.session_state.memory_warning_indices:
                        st.warning(
                            'Повідомлення системи: не вдалося перевірити довгострокову пам’ять. '
                            'Якщо для відповіді потрібні деталі з попередніх розмов, нагадай їх. '
                            'Перевір Ollama та embedding-модель; деталі — в Under the Hood.'
                        )
                    st.markdown(msg['content'])
        if st.session_state.memory_notice:
            st.info(st.session_state.memory_notice)
        if st.session_state.pending_memory:
            with st.container(border=True):
                st.caption('Пропозиція довгострокової пам’яті — перевір факт. Лише кнопка зберігає його; «так» у чаті не підтверджує пам’ять.')
                st.text(st.session_state.pending_memory['fact'])
                with st.expander('Джерело пропозиції'):
                    st.text(st.session_state.pending_memory['source'])
                if st.session_state.memory_queue:
                    st.caption(f"У черзі ще {len(st.session_state.memory_queue)} пропозицій.")
                save_col, reject_col = st.columns(2)
                if save_col.button('Зберегти факт', key='confirm_memory'):
                    confirm_memory_proposal()
                    st.rerun()
                if reject_col.button('Не зберігати', key='reject_memory'):
                    advance_memory_proposal()
                    st.session_state.memory_notice = 'Факт не збережено.'
                    emit(st.session_state.events, 'memory_proposal_cancelled', source='memory_reject_button')
                    st.rerun()
        action = st.session_state.pending_action
        if action:
            st.caption('Очікує на підтвердження лише до наступного повідомлення.')
            if action['kind'] == 'search_web':
                st.caption('Цей запит буде надіслано зовнішньому пошуковому сервісу. Його можна змінити:')
                action['query'] = st.text_input('Пошуковий запит', value=action['query'], max_chars=300,
                    key=f"pending_query_{st.session_state.search_edit_sequence}")
                label = 'Виконати пошук'
            elif action['kind'] == 'add_task':
                st.caption(f"Нова задача: «{action['task_title']}»")
                label = 'Підтвердити додавання'
            else:
                st.caption(f"Задача #{action['task_id']} «{action['task_title']}»")
                label = 'Позначити виконаною'
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button(label, key='confirm_pending_action'):
                if handle_confirmed_action('button_confirmation', f'Підтверджено через кнопку: {label}'):
                    st.rerun()
            if cancel_col.button('Скасувати дію', key='cancel_pending_action'):
                st.session_state.pending_action = None
                st.session_state.history.extend([
                    {'role':'user', 'content':'Скасовано дію через кнопку.'},
                    {'role':'assistant', 'content':'Пропозицію скасовано. Дію не виконано.'},
                ])
                emit(st.session_state.events, 'pending_action_cancelled', source='button')
                st.rerun()
        if st.session_state.task_clarification:
            st.caption('Наступне повідомлення використаю, щоб уточнити допомогу із вибраною задачею. Для виходу напиши /скасувати.')
        if action:
            st.caption('Спочатку скасуй очікувану дію, щоб надіслати нову команду задачі.')
        if prompt := st.chat_input('Напиши повідомлення…'):
            st.session_state.memory_notice = None
            with st.spinner('Агент обробляє запит…'):
                action = st.session_state.pending_action
                clarification = st.session_state.task_clarification
                normalized = prompt.strip().casefold().rstrip('.! ')
                if action and normalized in ('так', 'yes'):
                    if not handle_confirmed_action('chat_confirmation', prompt):
                        st.session_state.history.append({'role':'assistant', 'content':'Пошуковий запит порожній або закороткий. Відредагуй його перед підтвердженням.'})
                elif action and normalized in ('ні', 'no', '/скасувати'):
                    st.session_state.pending_action = None
                    st.session_state.history.extend([
                        {'role':'user', 'content':prompt},
                        {'role':'assistant', 'content':'Пропозицію скасовано. Дію не виконано.'},
                    ])
                    emit(st.session_state.events, 'pending_action_cancelled', source='chat')
                elif action:
                    # Never infer approval from an ambiguous or unrelated message.
                    st.session_state.pending_action = None
                    emit(st.session_state.events, 'pending_action_cancelled', source='next_message')
                    result = run_turn(client, config.CHAT_MODEL, store, memory, profile,
                                      st.session_state.history, prompt, st.session_state.events,
                                      allow_tools=False)
                    if result['retrieval_failed']:
                        st.session_state.memory_warning_indices.add(len(st.session_state.history) + 1)
                    st.session_state.history.extend([
                        {'role':'user', 'content':prompt},
                        {'role':'assistant', 'content':('Попередню пропозицію скасовано; інструменти на цьому ході не запускалися. Якщо новий запит потребує пошуку чи зміни задач, повтори його.\n\n' + result['reply'])},
                    ])
                    st.session_state.retrieval_warning = result['retrieval_failed']
                    queue_memory_proposal(result, prompt)
                elif (clarification or st.session_state.awaiting_task_choice) and (
                    explicit_task_title(prompt) is not None or explicit_completion_id(prompt) is not None
                ):
                    # A literal task command leaves task selection/clarification.
                    # A pending approval, handled above, still disables tools for one turn.
                    st.session_state.task_clarification = None
                    st.session_state.awaiting_task_choice = False
                    emit(st.session_state.events, 'task_context_cancelled', source='explicit_task_command')
                    process_chat_message(prompt, proactive_dismissed=True)
                elif (clarification or st.session_state.awaiting_task_choice) and is_independent_request(prompt):
                    # Independent requests cancel the old proactive context, not the user's turn.
                    st.session_state.task_clarification = None
                    st.session_state.awaiting_task_choice = False
                    emit(st.session_state.events, 'task_context_cancelled', source='independent_request')
                    process_chat_message(prompt, proactive_dismissed=True)
                elif clarification:
                    # The next user message is data for a tool-free clarification, not consent.
                    st.session_state.task_clarification = None
                    st.session_state.history.append({'role':'user', 'content':prompt})
                    if normalized in ('/скасувати', 'скасувати'):
                        st.session_state.history.append({'role':'assistant', 'content':'Уточнення скасовано.'})
                    elif normalized in ('так', 'yes'):
                        st.session_state.task_clarification = clarification
                        st.session_state.history.append({'role':'assistant', 'content':'Будь ласка, надай потрібні деталі. Дію ще не запропоновано і не виконано.'})
                    else:
                        task = find_pending_task(store, clarification['task_id'])
                        if task is None or task['title'] != clarification['task_title']:
                            st.session_state.history.append({'role':'assistant', 'content':'Задача вже завершена, змінилася або недоступна.'})
                        else:
                            details = (clarification.get('details', []) + [prompt])[-5:]
                            add_task_proposal(task, detail=details)
                elif st.session_state.awaiting_task_choice:
                    # Vague agreement is not a task selection or action approval.
                    st.session_state.awaiting_task_choice = False
                    if normalized in ('так', 'yes'):
                        st.session_state.awaiting_task_choice = True
                        st.session_state.history.extend([
                            {'role':'user', 'content':prompt},
                            {'role':'assistant', 'content':'Обери конкретну задачу на дошці або назви її. Для виходу напиши /скасувати.'},
                        ])
                    elif normalized in ('ні', 'no', '/скасувати'):
                        st.session_state.history.extend([
                            {'role':'user', 'content':prompt},
                            {'role':'assistant', 'content':'Вибір задачі скасовано.'},
                        ])
                    else:
                        tasks = [task for task in store.list_tasks() if not task['done']]
                        selected = choose_task_from_message(client, config.CHAT_MODEL, tasks, prompt, st.session_state.events)
                        if selected:
                            st.session_state.history.append({'role':'user', 'content':prompt})
                            add_task_proposal(selected)
                        else:
                            # No recognized choice: process the original message as normal chat.
                            emit(st.session_state.events, 'task_context_cancelled', source='unmatched_choice')
                            process_chat_message(prompt, proactive_dismissed=True)
                else:
                    st.session_state.awaiting_task_choice = False
                    process_chat_message(prompt)
                st.rerun()
        # Keep command hints below the input so long history does not hide the composer.
        st.caption('Приклад додавання задачі: `Додай задачу: перевірити погоду`. '
                   'Один рядок — одна задача; текст після двокрапки стане її назвою.')
        st.caption('Приклад завершення: `Заверши задачу #9`. Потрібне окреме підтвердження.')
        if st.button('Очистити поточний чат'):
            st.session_state.history=[]
            st.session_state.memory_warning_indices.clear()
            st.session_state.pending_memory = None
            st.session_state.memory_queue = []
            st.session_state.memory_notice = None
            st.session_state.pending_action = None
            st.session_state.task_clarification = None
            st.session_state.awaiting_task_choice = False
            st.rerun()
    with right:
        st.subheader('Дошка задач')
        tasks=store.list_tasks()
        with st.container(height=420, border=True):
            if not tasks: st.caption('Поки немає задач. Попроси агента додати першу.')
            for task in tasks:
                # Stack the button under the title: a narrow nested column clips its label.
                icon = '✅' if task['done'] else '⬜'
                st.markdown(f"{icon} **#{task['id']}** {task['title']}")
                if not task['done'] and st.button('Завершити', key=f"complete_{task['id']}", use_container_width=True):
                    # Board clicks propose completion; the same confirmation gate is used everywhere.
                    st.session_state.pending_action = {'kind':'mark_task_done', 'task_id':task['id'], 'task_title':task['title']}
                    st.session_state.task_clarification = None
                    st.session_state.awaiting_task_choice = False
                    emit(st.session_state.events, 'task_completion_proposed', source='task_board', task_id=task['id'])
                    st.session_state.history.append({'role':'assistant', 'content':
                        f"Позначити задачу #{task['id']} «{task['title']}» виконаною? Підтверди окремо."})
                    st.rerun()
        with st.form('manual_add_task', clear_on_submit=True):
            title = st.text_input('Нова задача', max_chars=250)
            submitted = st.form_submit_button('Додати задачу')
            if submitted:
                # A manual operation is a new explicit request; invalidate any stale proposal.
                st.session_state.pending_action = None
                st.session_state.task_clarification = None
                st.session_state.awaiting_task_choice = False
                result = execute_tool('add_task', {'title': title.strip()}, store)
                emit(st.session_state.events, 'tool_call', name='add_task', arguments={'title':title.strip()}, result=result, source='task_board')
                if result.get('status') == 'success':
                    created = result['task']
                    st.session_state.history.append({'role':'assistant', 'content':f"Додано задачу #{created['id']} «{created['title']}»."})
                    st.rerun()
                else:
                    st.error('Не вдалося додати задачу. Введи назву довжиною від 1 до 250 символів або перевір журнал.')
        st.caption('Агент додає й завершує задачі через чат. Дані зберігаються в SQLite.')
        with st.expander('Отримати допомогу із задачею'):
            pending_tasks = [task for task in tasks if not task['done']]

            if not pending_tasks:
                st.caption('Немає незавершених задач.')
            else:
                task_titles = {
                    task['id']: task['title']
                    for task in pending_tasks
                }

                selected_task_id = st.selectbox(
                    'Обери задачу',
                    options=list(task_titles.keys()),
                    index=None,
                    placeholder='Вибери незавершену задачу',
                    format_func=lambda task_id: (
                        f"#{task_id} — {task_titles[task_id]}"
                    ),
                )

                if st.button('Попросити допомогу'):
                    if selected_task_id is None:
                        st.warning('Спочатку обери задачу.')
                    else:
                        # Ще раз читаємо задачі, щоб перевірити актуальний статус.
                        current_pending = [
                            task for task in store.list_tasks()
                            if not task['done']
                        ]

                        selected_task = next(
                            (
                                task for task in current_pending
                                if task['id'] == selected_task_id
                            ),
                            None,
                        )

                        if selected_task is None:
                            st.warning(
                                'Ця задача вже недоступна або завершена. '
                                'Онови сторінку та обери іншу.'
                            )
                        else:
                            emit(st.session_state.events, 'task_help_selected', task_id=selected_task['id'])
                            add_task_proposal(selected_task)

                            st.rerun()

with debug_tab:
    st.subheader('Under the Hood')
    st.caption('Показуємо фактичні payload-и до Ollama та результати викликів. Логи — лише в цій сесії й можуть містити приватні дані.')
    events=st.session_state.events
    requests=[e for e in events if e.get('type')=='ollama_request']
    st.markdown('#### Робочий контекст і запити до Ollama')
    if requests:
        for i,e in reversed(list(enumerate(requests))):
            with st.expander(f"Запит {i+1} · {e['purpose']}", expanded=i==len(requests)-1):
                st.json(e['payload'])
    else: st.info('Надішли повідомлення, щоб побачити фактичний запит до Ollama.')
    st.markdown('#### Довгострокова пам’ять · ChromaDB')
    st.caption(
        'Профіль у бічній панелі ти редагуєш сам; він передається чат-моделі з кожним запитом. '
        'Нижче — окремі факти, які агент вирішив зберегти. Релевантні факти додаються '
        'за результатами пошуку; їх можна видалити.'
    )
    try:
        records=memory.list_all()
        if not records: st.caption('Пам’ять поки порожня.')
        for record in records:
            c1,c2=st.columns([5,1])
            c1.write(record['text'])
            c1.caption(f"ID: {record['id']} · {record['metadata'].get('created_at','')}")
            if c2.button('Видалити', key='mem_'+record['id']):
                memory.delete(record['id']); st.rerun()
    except Exception as e: 
        st.warning(
            f'Помилка читання пам’яті: {type(e).__name__}: {e}'
            )
    st.markdown('#### Очікувана дія')
    if st.session_state.pending_action:
        st.caption('Лише пропозиція: дія ще не виконана. Підтвердження стосується показаного запиту.')
        st.json(st.session_state.pending_action)
    else:
        st.caption('Немає дії, що очікує підтвердження.')
    st.markdown('#### Журнал подій')
    if events:
        for i,e in reversed(list(enumerate(events[-100:]))):
            with st.expander(f"{e.get('type')} · {e.get('time','')}"):
                st.json(e)
    else: st.caption('Подій ще немає.')
