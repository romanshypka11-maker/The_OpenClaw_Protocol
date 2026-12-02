"""Streamlit UI. Requires a running local Ollama server and downloaded models."""
import hashlib
import json
import streamlit as st
import ollama
from openclaw import config
from openclaw.agent import run_turn
from openclaw.memory import MemoryStore
from openclaw.storage import Store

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

for k,v in {'history':[], 'events':[], 'proactive_key':None, 'proactive_message':None, 'memory_notifications':[], 'retrieval_warning':False}.items():
    if k not in st.session_state: st.session_state[k]=v

def update_proactive(force=False):
    pending = [t for t in store.list_tasks() if not t['done']]
    if not pending:
        st.session_state.proactive_message=None
        st.session_state.proactive_key=None
        return
    task = pending[0]
    key = hashlib.sha256(f"{task['id']}:{task['title']}".encode()).hexdigest()
    if force or key != st.session_state.proactive_key:
        st.session_state.proactive_key=key
        # Deterministic and non-invasive: suggest, never perform search without consent.
        st.session_state.proactive_message=f"Бачу незавершену задачу «{task['title']}». Хочеш, я допоможу з нею?"
        st.session_state.events.append({'type':'proactive_check', 'task_id':task['id'], 'message':st.session_state.proactive_message})
        st.session_state.history.append({'role':'assistant','content':st.session_state.proactive_message})

if not st.session_state.get('boot_checked'):
    st.session_state.boot_checked=True
    update_proactive()

saved = store.get_settings()
with st.sidebar:
    st.markdown('## 🦞 OpenClaw')
    st.caption('LOCAL AGENT · STARTER')
    with st.form('settings'):
        user_name=st.text_input('Ім’я користувача', value=saved.get('user_name','Роман'))
        user_info=st.text_area('Профіль користувача', value=saved.get('user_info',''), height=75)
        agent_name=st.text_input('Ім’я агента', value=saved.get('agent_name','Luma'))
        agent_role=st.text_input('Роль агента', value=saved.get('agent_role','Personal assistant'))
        instructions=st.text_area('Системні інструкції', value=saved.get('instructions','Відповідай українською, дружньо та стисло.'),height=100)
        if st.form_submit_button('Зберегти налаштування',use_container_width=True):
            store.save_settings({'user_name':user_name,'user_info':user_info,'agent_name':agent_name,'agent_role':agent_role,'instructions':instructions})
            st.success('Збережено. Налаштування застосуються до наступного запиту.')
    st.divider()
    st.caption(f'LLM: {config.CHAT_MODEL}\n\nEmbeddings: {config.EMBED_MODEL}\n\nOllama: {config.OLLAMA_HOST}')
    st.caption('Локальний однокористувацький прототип. Web search надсилає пошуковий запит зовнішньому провайдеру.')

profile = store.get_settings()
if not profile:
    profile = {'user_name':'Роман','user_info':'','agent_name':'Luma','agent_role':'Personal assistant','instructions':'Відповідай українською, дружньо та стисло.'}

st.title('Твій AI-компаньйон 🦞')
st.caption('Локальний агент · пам’ять · інструменти · прозорість')
chat_tab, debug_tab = st.tabs(['Агент', 'Under the Hood'])
with chat_tab:
    left,right=st.columns([1.7,1], gap='large')
    with left:
        st.subheader('Чат')
        if st.session_state.retrieval_warning:
            st.warning('Пошук у довгостроковій пам’яті не спрацював. Перевір Ollama та embedding-модель; деталі — Under the Hood.')
        if not st.session_state.history: st.info('Наприклад: «Додай задачу перевірити погоду» або «Запам’ятай: я вивчаю Python».')
        for msg in st.session_state.history:
            with st.chat_message(msg['role']): st.markdown(msg['content'])
        if st.session_state.memory_notifications:
            st.caption('🧠 Збережено факт: ' + st.session_state.memory_notifications[-1])
        if prompt := st.chat_input('Напиши повідомлення…'):
            with st.spinner('Агент обробляє запит…'):
                result=run_turn(client,config.CHAT_MODEL,store,memory,profile,st.session_state.history,prompt,st.session_state.events)
                st.session_state.history.extend([{'role':'user','content':prompt},{'role':'assistant','content':result['reply']}])
                st.session_state.retrieval_warning=result['retrieval_failed']
                if result['memory_saved']: st.session_state.memory_notifications.append(result['memory_saved'])
                if result['task_changed']: update_proactive()
                st.rerun()
        if st.button('Очистити поточний чат'):
            st.session_state.history=[]
            st.rerun()
    with right:
        st.subheader('Дошка задач')
        tasks=store.list_tasks()
        if not tasks: st.caption('Поки немає задач. Попроси агента додати першу.')
        for task in tasks:
            st.markdown(f"{'✅' if task['done'] else '⬜'} **#{task['id']}** {task['title']}")
        st.caption('Агент додає й завершує задачі через чат. Дані зберігаються в SQLite.')
        with st.expander('Запропонувати допомогу ще раз'):
            if st.button('Перевірити задачі'):
                update_proactive(force=True); st.rerun()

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
    try:
        records=memory.list_all()
        if not records: st.caption('Пам’ять поки порожня.')
        for record in records:
            c1,c2=st.columns([5,1])
            c1.write(record['text'])
            c1.caption(f"ID: {record['id']} · {record['metadata'].get('created_at','')}")
            if c2.button('Видалити', key='mem_'+record['id']):
                memory.delete(record['id']); st.rerun()
    except Exception as e: st.warning(f'Помилка читання пам’яті: {type(e).__name__}: {e}')
    st.markdown('#### Журнал подій')
    if events:
        for i,e in reversed(list(enumerate(events[-100:]))):
            with st.expander(f"{e.get('type')} · {e.get('time','')}"):
                st.json(e)
    else: st.caption('Подій ще немає.')
