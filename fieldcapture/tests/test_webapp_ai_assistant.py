"""
Feature 4a (webapp UI) -- the AI settings page, route-level, through
Flask's test client. The one guarantee this commit must prove end to
end: with `urllib.request.urlopen` monkeypatched to raise on any call,
visiting and posting to this page -- enabled or not -- never reaches
it. The chat page itself (where a real conversation would eventually
call it) is Feature 4b's own commit, not this one.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


def _never_call_the_real_api(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("urlopen was called -- the AI assistant must make zero network calls here")

    monkeypatch.setattr("urllib.request.urlopen", fail)


def test_ai_settings_page_shows_disabled_by_default(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    resp = client.get("/projects/Puruni 3 Blocks/ai-settings")
    assert resp.status_code == 200
    assert b"disabled" in resp.data.lower()
    assert b"Enable the AI assistant" in resp.data


def test_ai_settings_page_enables_with_a_pasted_key_and_never_echoes_it_back(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    resp = client.post(
        "/projects/Puruni 3 Blocks/ai-settings",
        data={"action": "save", "anthropic_api_key": "sk-ant-super-secret-value", "model": "claude-sonnet-5-5"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"enabled" in resp.data.lower()
    assert b"sk-ant-super-secret-value" not in resp.data
    assert b"claude-sonnet-5-5" in resp.data


def test_ai_settings_page_requires_a_key_to_enable(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    resp = client.post(
        "/projects/Puruni 3 Blocks/ai-settings",
        data={"action": "save", "anthropic_api_key": "", "model": "claude-sonnet-5-5"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"An API key is required" in resp.data


def test_ai_settings_page_rejects_an_unlisted_model(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    resp = client.post(
        "/projects/Puruni 3 Blocks/ai-settings",
        data={"action": "save", "anthropic_api_key": "sk-ant-x", "model": "not-a-real-model"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Choose a model from the list" in resp.data


def test_ai_settings_page_disables_and_clears_the_key(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    client.post(
        "/projects/Puruni 3 Blocks/ai-settings",
        data={"action": "save", "anthropic_api_key": "sk-ant-x", "model": "claude-sonnet-5-5"},
    )
    resp = client.post("/projects/Puruni 3 Blocks/ai-settings", data={"action": "clear"}, follow_redirects=True)
    assert resp.status_code == 200
    assert b"disabled" in resp.data.lower()

    resp = client.get("/projects/Puruni 3 Blocks/ai-settings")
    assert b"Enable the AI assistant" in resp.data


def test_ai_settings_page_404s_for_an_unknown_project(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    resp = client.get("/projects/Nonexistent/ai-settings", follow_redirects=True)
    assert b"No such project" in resp.data
