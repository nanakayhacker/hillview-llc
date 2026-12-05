"""
Feature 4a/4b (webapp UI) -- the AI settings page and the chat UI,
route-level, through Flask's test client. The one guarantee Feature 4a
had to prove end to end: with `urllib.request.urlopen` monkeypatched to
raise on any call, visiting and posting to the settings page -- enabled
or not -- never reaches it. Feature 4b extends this to the chat page
itself: disabled, it makes the same zero-network-calls guarantee;
enabled, `core.ai_assistant.call_messages_api` itself is stubbed (never
a real network call) to drive the golden path and the mutating-tool
plan-review gate end to end through real HTTP requests.
"""
import pytest

from webapp.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield c


@pytest.fixture
def app_and_client(tmp_path):
    app = create_app(":memory:", exports_dir=str(tmp_path / "exports"), layers_dir=str(tmp_path / "layers"))
    app.testing = True
    with app.test_client() as c:
        yield app, c


def _responses(*payloads):
    it = iter(payloads)

    def fake(api_key, model, messages, tools=None, system=None, timeout=30.0):
        return next(it)

    return fake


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


def test_assistant_page_disabled_by_default_shows_explanation_and_calls_nothing(client, monkeypatch):
    _never_call_the_real_api(monkeypatch)
    resp = client.get("/projects/Puruni 3 Blocks/assistant")
    assert resp.status_code == 200
    assert b"not enabled" in resp.data


def _enable(client):
    client.post(
        "/projects/Puruni 3 Blocks/ai-settings",
        data={"action": "save", "anthropic_api_key": "sk-ant-test", "model": "claude-sonnet-5-5"},
    )


def test_assistant_chat_golden_path_runs_a_read_only_tool_and_shows_the_final_reply(app_and_client, monkeypatch):
    app, client = app_and_client
    _enable(client)
    monkeypatch.setattr(
        "core.ai_assistant.call_messages_api",
        _responses(
            {"content": [{"type": "tool_use", "id": "t1", "name": "list_pits", "input": {"project": "Puruni 3 Blocks"}}]},
            {"content": [{"type": "text", "text": "You have 0 pits logged."}]},
        ),
    )

    resp = client.post("/projects/Puruni 3 Blocks/assistant/conversations", data={"title": "Test chat"}, follow_redirects=True)
    assert resp.status_code == 200
    conversation_id = app.repo.list_ai_conversations("Puruni 3 Blocks")[0]["id"]

    resp = client.post(
        f"/projects/Puruni 3 Blocks/assistant/conversations/{conversation_id}/messages",
        data={"message": "how many pits do we have?"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"You have 0 pits logged." in resp.data


def test_assistant_chat_mutating_tool_is_queued_and_only_runs_after_an_explicit_run_click(app_and_client, monkeypatch):
    app, client = app_and_client
    _enable(client)
    create_pit_call = {
        "type": "tool_use", "id": "t1", "name": "create_pit",
        "input": {
            "project": "Puruni 3 Blocks", "prospect": "J87-1", "pit_number": "950",
            "max_depth_m": 1.5, "planned_intervals": 3, "easting": 230000, "northing": 696000, "rl": 99,
            "logger": "AI", "date": "2026-04-05", "landform": "alluvial",
        },
    }
    monkeypatch.setattr(
        "core.ai_assistant.call_messages_api",
        _responses({"content": [{"type": "text", "text": "I'll log it."}, create_pit_call]}),
    )

    client.post("/projects/Puruni 3 Blocks/assistant/conversations", data={"title": "Test chat"})
    conversation_id = app.repo.list_ai_conversations("Puruni 3 Blocks")[0]["id"]

    resp = client.post(
        f"/projects/Puruni 3 Blocks/assistant/conversations/{conversation_id}/messages",
        data={"message": "log a new pit"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"create_pit" in resp.data
    assert app.repo.get_pit("PRN950") is None  # queued, not run

    plan = app.repo.list_ai_pending_plans(conversation_id, status="pending")[0]
    resp = client.post(f"/ai/plans/{plan['id']}/run", follow_redirects=True)
    assert resp.status_code == 200
    assert app.repo.get_pit("PRN950") is not None
    assert app.repo.get_ai_pending_plan(plan["id"])["status"] == "executed"


def test_assistant_chat_cancelling_a_pending_plan_never_runs_it(app_and_client, monkeypatch):
    app, client = app_and_client
    _enable(client)
    create_pit_call = {
        "type": "tool_use", "id": "t1", "name": "create_pit",
        "input": {
            "project": "Puruni 3 Blocks", "prospect": "J87-1", "pit_number": "951",
            "max_depth_m": 1.5, "planned_intervals": 3, "easting": 230000, "northing": 696000, "rl": 99,
            "logger": "AI", "date": "2026-04-05", "landform": "alluvial",
        },
    }
    monkeypatch.setattr("core.ai_assistant.call_messages_api", _responses({"content": [create_pit_call]}))

    client.post("/projects/Puruni 3 Blocks/assistant/conversations", data={"title": "Test chat"})
    conversation_id = app.repo.list_ai_conversations("Puruni 3 Blocks")[0]["id"]
    client.post(
        f"/projects/Puruni 3 Blocks/assistant/conversations/{conversation_id}/messages",
        data={"message": "log a new pit"},
    )
    plan = app.repo.list_ai_pending_plans(conversation_id, status="pending")[0]

    resp = client.post(f"/ai/plans/{plan['id']}/cancel", follow_redirects=True)
    assert resp.status_code == 200
    assert app.repo.get_pit("PRN951") is None
    assert app.repo.get_ai_pending_plan(plan["id"])["status"] == "cancelled"


def test_assistant_search_finds_a_stored_message(app_and_client, monkeypatch):
    app, client = app_and_client
    _enable(client)
    monkeypatch.setattr(
        "core.ai_assistant.call_messages_api",
        _responses({"content": [{"type": "text", "text": "Found it."}]}),
    )
    client.post("/projects/Puruni 3 Blocks/assistant/conversations", data={"title": "Test chat"})
    conversation_id = app.repo.list_ai_conversations("Puruni 3 Blocks")[0]["id"]
    client.post(
        f"/projects/Puruni 3 Blocks/assistant/conversations/{conversation_id}/messages",
        data={"message": "a very distinctive search phrase"},
    )

    resp = client.get("/projects/Puruni 3 Blocks/assistant", query_string={"q": "distinctive search phrase"})
    assert resp.status_code == 200
    assert b"distinctive search phrase" in resp.data
