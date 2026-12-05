"""Legacy behavior tests inject an undecided router; real-router tests opt in.

This keeps older scripted-model fixtures focused on their original contracts.
Dedicated integration tests marked real_router exercise the actual new model
request, including failures and Streamlit UI, with no router stub.
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line('markers', 'real_router: exercise the real routing integration with a fake model')


@pytest.fixture(autouse=True)
def preserve_legacy_scripted_model_fixtures(request, monkeypatch):
    if request.node.get_closest_marker('real_router') is None:
        import openclaw.agent as agent
        monkeypatch.setattr(agent, 'classify_intent', lambda *args, **kwargs: None)
