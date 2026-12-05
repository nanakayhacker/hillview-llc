"""
Feature 4a -- the AI assistant's own stdlib API client, enabled/
disabled gate, and read-only tool registry. `call_messages_api` is
tested only against a monkeypatched `urllib.request.urlopen` -- never
a real network call, consistent with this whole test suite never
depending on the internet to pass (see also
tests/test_webapp_ai_assistant.py's own disabled-by-default
guarantee, and tests/test_android_import_safety.py's own proof that
this module needs none of numpy/geopandas/shapely/gempy just to
import).
"""
import datetime as dt
import io
import json
import urllib.error
from pathlib import Path

import pytest

from core.ai_assistant import (
    MAX_TOOL_ROUNDS,
    AnthropicApiError,
    DEFAULT_AI_MODEL,
    TOOL_REGISTRY,
    ai_assistant_enabled,
    anthropic_tool_definitions,
    call_messages_api,
    run_conversation_turn,
)
from core.models import PitHeader
from db.repository import Repository


def _responses(*payloads):
    it = iter(payloads)

    def fake(api_key, model, messages, tools=None, system=None, timeout=30.0):
        return next(it)

    return fake


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("Puruni 3 Blocks", "PRN", ensure_default_prospect=False)
    yield r
    r.close()


def _make_pit(repo, pit_id="PRN900", project="Puruni 3 Blocks"):
    pit = PitHeader(
        pit_id=pit_id, project=project, prospect="J87-1", max_depth_m=1.5,
        planned_intervals=3, easting=230000, northing=696000, rl=99, logger="John Owusu Konduah",
        date=dt.date(2026, 4, 5), landform="alluvial", comments="",
    )
    repo.create_pit(pit)
    return pit


def test_ai_assistant_enabled_is_false_with_no_settings_row(repo):
    assert ai_assistant_enabled(repo, "Puruni 3 Blocks") is False


def test_ai_assistant_enabled_is_true_only_after_a_key_is_saved(repo):
    repo.save_ai_settings("Puruni 3 Blocks", "sk-ant-real-key", DEFAULT_AI_MODEL)
    assert ai_assistant_enabled(repo, "Puruni 3 Blocks") is True


def test_ai_assistant_enabled_is_false_again_after_the_key_is_cleared(repo):
    repo.save_ai_settings("Puruni 3 Blocks", "sk-ant-real-key", DEFAULT_AI_MODEL)
    repo.clear_ai_settings("Puruni 3 Blocks")
    assert ai_assistant_enabled(repo, "Puruni 3 Blocks") is False


def test_save_ai_settings_stores_the_real_key_and_model_given(repo):
    repo.save_ai_settings("Puruni 3 Blocks", "sk-ant-real-key", "claude-opus-5-5")
    settings = repo.get_ai_settings("Puruni 3 Blocks")
    assert settings["model"] == "claude-opus-5-5"
    assert settings["anthropic_api_key"] == "sk-ant-real-key"
    assert settings["enabled_at"] is not None


class _FakeHTTPResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_call_messages_api_returns_the_parsed_json_body_on_success(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(json.dumps({"id": "msg_1", "content": [{"type": "text", "text": "hi"}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = call_messages_api("sk-ant-test", DEFAULT_AI_MODEL, [{"role": "user", "content": "hello"}])
    assert result["id"] == "msg_1"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["body"]["model"] == DEFAULT_AI_MODEL
    assert "tools" not in captured["body"]  # omitted entirely, never sent empty
    assert "system" not in captured["body"]


def test_call_messages_api_raises_on_an_http_error_never_fabricating_a_response(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", {}, io.BytesIO(b'{"error": "bad key"}'))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(AnthropicApiError, match="401"):
        call_messages_api("sk-bad", DEFAULT_AI_MODEL, [{"role": "user", "content": "hi"}])


def test_call_messages_api_raises_on_an_unreachable_host(monkeypatch):
    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(AnthropicApiError, match="Could not reach"):
        call_messages_api("sk-ant-test", DEFAULT_AI_MODEL, [{"role": "user", "content": "hi"}])


def test_tool_registry_list_pits_only_returns_that_projects_own_pits(repo):
    _make_pit(repo, "PRN900")
    _make_pit(repo, "PRN901")
    repo.add_project("Other Project", "OTH", ensure_default_prospect=False)
    _make_pit(repo, "OTH001", project="Other Project")

    result = TOOL_REGISTRY["list_pits"].handler(repo, {"project": "Puruni 3 Blocks"})
    assert sorted(result) == ["PRN900", "PRN901"]


def test_tool_registry_get_pit_summary_returns_none_for_an_unknown_pit(repo):
    assert TOOL_REGISTRY["get_pit_summary"].handler(repo, {"pit_id": "NOSUCHPIT"}) is None


def test_tool_registry_get_pit_summary_returns_a_real_summary(repo):
    _make_pit(repo, "PRN900")
    result = TOOL_REGISTRY["get_pit_summary"].handler(repo, {"pit_id": "PRN900"})
    assert result["pit_id"] == "PRN900"


def test_registered_tools_are_read_only_or_mutating_as_documented():
    """list_pits/get_pit_summary are read-only; create_pit/save_note/
    regenerate_exports (Feature 4b) are mutating -- never dispatched
    directly by `run_conversation_turn`'s own loop, only queued."""
    read_only = {name for name, spec in TOOL_REGISTRY.items() if spec.read_only}
    mutating = {name for name, spec in TOOL_REGISTRY.items() if not spec.read_only}
    assert read_only == {"list_pits", "get_pit_summary"}
    assert mutating == {"create_pit", "save_note", "regenerate_exports"}


def test_anthropic_tool_definitions_matches_the_registrys_own_shape():
    definitions = anthropic_tool_definitions()
    assert {d["name"] for d in definitions} == set(TOOL_REGISTRY.keys())
    for d in definitions:
        assert "input_schema" in d


def test_tool_create_pit_generates_the_pit_id_from_the_projects_own_prefix(repo):
    result = TOOL_REGISTRY["create_pit"].handler(repo, {
        "project": "Puruni 3 Blocks", "prospect": "J87-1", "pit_number": "950",
        "max_depth_m": 1.5, "planned_intervals": 3, "easting": 230000, "northing": 696000, "rl": 99,
        "logger": "John Owusu Konduah", "date": "2026-04-05", "landform": "alluvial",
    })
    assert result["pit_id"] == "PRN950"
    assert repo.get_pit("PRN950") is not None


def test_tool_save_note_writes_a_real_note(repo):
    result = TOOL_REGISTRY["save_note"].handler(repo, {"project": "Puruni 3 Blocks", "note": "Check PRN900's bedrock depth"})
    notes = repo.list_ai_notes("Puruni 3 Blocks")
    assert len(notes) == 1
    assert notes[0]["id"] == result["note_id"]
    assert notes[0]["note"] == "Check PRN900's bedrock depth"


def test_tool_regenerate_exports_writes_real_workbooks(repo, tmp_path):
    result = TOOL_REGISTRY["regenerate_exports"].handler(repo, {"output_dir": str(tmp_path)})
    assert result["files"]
    for f in result["files"]:
        assert Path(f).exists()


def test_run_conversation_turn_returns_final_text_with_no_tool_calls(repo, monkeypatch):
    monkeypatch.setattr(
        "core.ai_assistant.call_messages_api",
        _responses({"content": [{"type": "text", "text": "Hello back"}]}),
    )
    conversation_id = repo.create_ai_conversation("Puruni 3 Blocks", "Test")
    result = run_conversation_turn(repo, "Puruni 3 Blocks", conversation_id, "hello", "sk-ant-test", DEFAULT_AI_MODEL)
    assert result.final_text == "Hello back"
    assert result.pending_plan_id is None

    stored = repo.list_ai_messages(conversation_id)
    assert [m["role"] for m in stored] == ["user", "assistant"]


def test_run_conversation_turn_executes_a_read_only_tool_then_returns_final_text(repo, monkeypatch):
    _make_pit(repo, "PRN900")
    monkeypatch.setattr(
        "core.ai_assistant.call_messages_api",
        _responses(
            {"content": [{"type": "tool_use", "id": "t1", "name": "list_pits", "input": {"project": "Puruni 3 Blocks"}}]},
            {"content": [{"type": "text", "text": "You have 1 pit."}]},
        ),
    )
    conversation_id = repo.create_ai_conversation("Puruni 3 Blocks", "Test")
    result = run_conversation_turn(repo, "Puruni 3 Blocks", conversation_id, "how many pits?", "sk-ant-test", DEFAULT_AI_MODEL)
    assert result.final_text == "You have 1 pit."
    assert result.pending_plan_id is None

    roles = [m["role"] for m in repo.list_ai_messages(conversation_id)]
    assert roles == ["user", "assistant", "user", "assistant"]  # user msg, tool_use, tool_result, final reply


def test_run_conversation_turn_queues_a_mutating_tool_call_without_running_it(repo, monkeypatch):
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
        _responses({"content": [{"type": "text", "text": "I'll log a new pit."}, create_pit_call]}),
    )
    conversation_id = repo.create_ai_conversation("Puruni 3 Blocks", "Test")
    result = run_conversation_turn(repo, "Puruni 3 Blocks", conversation_id, "log a new pit", "sk-ant-test", DEFAULT_AI_MODEL)

    assert result.pending_plan_id is not None
    assert repo.get_pit("PRN950") is None  # never actually created

    plan = repo.get_ai_pending_plan(result.pending_plan_id)
    assert plan["status"] == "pending"
    assert json.loads(plan["plan_json"])["name"] == "create_pit"


def test_run_conversation_turn_gives_up_after_too_many_read_only_rounds(repo, monkeypatch):
    always_list_pits = {"content": [{"type": "tool_use", "id": "t1", "name": "list_pits", "input": {"project": "Puruni 3 Blocks"}}]}
    monkeypatch.setattr(
        "core.ai_assistant.call_messages_api",
        _responses(*([always_list_pits] * (MAX_TOOL_ROUNDS + 1))),
    )
    conversation_id = repo.create_ai_conversation("Puruni 3 Blocks", "Test")
    with pytest.raises(AnthropicApiError, match="Gave up"):
        run_conversation_turn(repo, "Puruni 3 Blocks", conversation_id, "loop forever", "sk-ant-test", DEFAULT_AI_MODEL)
