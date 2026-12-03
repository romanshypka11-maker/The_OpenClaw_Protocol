"""Offline Streamlit checks for optional onboarding and saved profile settings."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from openclaw import config
from openclaw.storage import Store

APP_PATH = str(Path(__file__).resolve().parents[1] / 'app.py')


class FakeMemory:
    """Avoid loading a real Chroma collection or making embedding requests."""
    def __init__(self, *args, **kwargs):
        pass

    def list_all(self):
        return []

    def retrieve(self, text):
        return []


@pytest.fixture
def ui_env(tmp_path, monkeypatch):
    import openclaw.memory
    import ollama

    st.cache_resource.clear()
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(openclaw.memory, 'MemoryStore', FakeMemory)
    monkeypatch.setattr(ollama, 'Client', lambda **kwargs: object())
    store = Store(tmp_path / 'app.sqlite3')
    yield store
    st.cache_resource.clear()


def app():
    result = AppTest.from_file(APP_PATH).run(timeout=30)
    assert not result.exception
    return result


def button_by_label(at, label):
    return next(button for button in at.button if button.label == label)


def onboarding_visible(at):
    return any(item.value == 'Знайомство з агентом' for item in at.subheader)


def test_new_user_can_skip_persistently_without_creating_profile(ui_env):
    at = app()
    assert onboarding_visible(at)
    button_by_label(at, 'Пропустити').click().run(timeout=30)
    assert not at.exception
    assert not onboarding_visible(at)
    assert ui_env.get_settings() == {'onboarding_status': 'skipped'}
    assert not onboarding_visible(app())
    assert ui_env.list_tasks() == []


def test_save_profile_preserves_persona_and_applies_to_agent(ui_env, monkeypatch):
    import openclaw.agent
    ui_env.save_settings({'agent_name': 'Luma', 'agent_role': 'Mentor'})
    captured = []

    def fake_turn(client, model, store, memory, profile, history, prompt, events):
        captured.append(profile.copy())
        return {'reply': 'Привіт!', 'retrieval_failed': False,
                'memory_saved': None, 'completed_tasks': [], 'task_changed': False}

    monkeypatch.setattr(openclaw.agent, 'run_turn', fake_turn)
    at = app()
    # Existing settings never trigger first-run onboarding, but it can be opened manually.
    assert not onboarding_visible(at)
    at.button(key='open_profile_setup').click().run(timeout=30)
    assert onboarding_visible(at)
    at.text_input(key='setup_name').set_value('Роман')
    at.text_area(key='setup_info').set_value('Вивчаю Python')
    at.text_area(key='setup_style').set_value('Відповідай стисло')
    button_by_label(at, 'Зберегти профіль').click().run(timeout=30)
    assert not at.exception
    assert not onboarding_visible(at)
    saved = ui_env.get_settings()
    assert saved['agent_name'] == 'Luma' and saved['agent_role'] == 'Mentor'
    assert saved['user_name'] == 'Роман' and saved['user_info'] == 'Вивчаю Python'
    assert saved['instructions'] == 'Відповідай стисло'
    assert saved['onboarding_status'] == 'completed'
    assert next(field for field in at.text_input if field.label == 'Ім’я користувача').value == 'Роман'
    assert next(field for field in at.text_area if field.label == 'Профіль користувача').value == 'Вивчаю Python'
    assert not onboarding_visible(app())
    at.chat_input[0].set_value('Привіт').run(timeout=30)
    assert not at.exception
    assert captured[-1]['user_name'] == 'Роман'
    assert captured[-1]['user_info'] == 'Вивчаю Python'
    assert captured[-1]['instructions'] == 'Відповідай стисло'
    system = openclaw.agent.system_message(captured[-1], [])
    assert 'Роман' in system and 'Вивчаю Python' in system and 'Відповідай стисло' in system


def test_existing_profile_and_tasks_unchanged_when_setup_skipped(ui_env):
    old = {'user_name': 'Олена', 'user_info': 'Вивчаю Python', 'agent_name': 'Luma',
           'agent_role': 'Mentor', 'instructions': 'Українською'}
    ui_env.save_settings(old)
    task = ui_env.add_task('Не видаляти')
    at = app()
    assert not onboarding_visible(at)
    at.button(key='open_profile_setup').click().run(timeout=30)
    assert at.text_input(key='setup_name').value == 'Олена'
    assert at.text_area(key='setup_info').value == 'Вивчаю Python'
    button_by_label(at, 'Пропустити').click().run(timeout=30)
    assert not at.exception
    after = ui_env.get_settings()
    assert {key: after[key] for key in old} == old
    assert after['onboarding_status'] == 'skipped'
    assert ui_env.list_tasks()[0]['id'] == task['id']


def test_manual_sidebar_save_and_task_board_still_work(ui_env):
    ui_env.save_settings({'user_name': 'Олена'})
    task = ui_env.add_task('Перевірка кнопки')
    at = app()
    next(field for field in at.text_input if field.label == 'Ім’я користувача').set_value('Марія')
    button_by_label(at, 'Зберегти налаштування').click().run(timeout=30)
    assert not at.exception
    assert ui_env.get_settings()['user_name'] == 'Марія'
    at.button(key=f"complete_{task['id']}").click().run(timeout=30)
    assert not at.exception
    assert ui_env.list_tasks()[0]['done'] is False
    at.button(key='confirm_pending_action').click().run(timeout=30)
    assert not at.exception
    assert ui_env.list_tasks()[0]['done'] is True


def test_fresh_user_saves_and_reopens_setup(ui_env):
    at = app()
    assert onboarding_visible(at)
    at.text_input(key='setup_name').set_value('Олена')
    at.text_area(key='setup_info').set_value('Вивчаю Python')
    at.text_area(key='setup_style').set_value('З прикладами')
    button_by_label(at, 'Зберегти профіль').click().run(timeout=30)
    assert not at.exception and not onboarding_visible(at)
    assert ui_env.get_settings()['user_name'] == 'Олена'
    at.button(key='open_profile_setup').click().run(timeout=30)
    assert onboarding_visible(at)
    assert at.text_input(key='setup_name').value == 'Олена'
    assert at.text_area(key='setup_info').value == 'Вивчаю Python'
    assert at.text_area(key='setup_style').value == 'З прикладами'


def test_memory_failure_warning_is_per_response_and_not_sent_as_history(ui_env, monkeypatch):
    import openclaw.agent
    ui_env.save_settings({'user_name': 'Олена'})
    calls = []

    def fake_turn(client, model, store, memory, profile, history, prompt, events):
        calls.append([item.copy() for item in history])
        return {'reply': 'Відповідь агента', 'retrieval_failed': len(calls) == 1,
                'memory_saved': None, 'completed_tasks': [], 'task_changed': False}

    monkeypatch.setattr(openclaw.agent, 'run_turn', fake_turn)
    at = app()
    at.chat_input[0].set_value('Продовжимо?').run(timeout=30)
    assert not at.exception
    assert len(at.warning) == 1
    assert 'не вдалося перевірити довгострокову пам’ять' in at.warning[0].value
    assert at.session_state.history[-1]['content'] == 'Відповідь агента'
    at.chat_input[0].set_value('Дякую').run(timeout=30)
    assert not at.exception
    assert len(at.warning) == 1  # Only the first response has a warning.
    assert calls[1][-1]['content'] == 'Відповідь агента'
    assert at.session_state.memory_warning_indices == {1}
    button_by_label(at, 'Очистити поточний чат').click().run(timeout=30)
    assert not at.exception
    assert not at.warning
    assert at.session_state.memory_warning_indices == set()
