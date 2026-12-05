"""
Feature 4 -- an AI assistant for a project, inert by default. Inspired
(in plain-English concept only -- "an assistant that can see your own
project data, proposes a plan before changing anything, and remembers
notes you approve") by how GeoChem Explorer's public user guide
describes its own assistant; nothing here ports its code or UI.

Inert by default: `ai_assistant_enabled(repo, project)` is False for
every project until that project's own AI settings page is used to
paste an Anthropic API key -- with it False, no route may reach
`call_messages_api`, so a FieldCapture install with no key pasted
anywhere makes zero outbound network calls for this feature, matching
the rest of the app's offline-first default. This is a deliberate,
already-approved departure from "no network dependency" for the one
project that opts in, not a silent weakening of it for everyone else.

Pure stdlib (`urllib.request` only) -- unlike the rest of `core/`
(geopandas/shapely/gempy/pandas), this module adds no new dependency
and therefore needs no lazy-import discipline and no Desktop/Android
split: it is safe to import unconditionally everywhere, including on
Android. See tests/test_android_import_safety.py's own dedicated case
for this module, which proves exactly that.

This commit (Feature 4a) ships the stdlib API client, the enabled/
disabled gate, and the fixed read-only tool registry -- the part that
is fully reviewable on its own, including the "zero network calls when
disabled" guarantee. The mutating tools (`create_pit`,
`regenerate_exports`) and the plan-review queue that gates them
(`ai_pending_plans`) are deliberately left for Feature 4b, landing
alongside the chat UI that is the only place they can ever be reached
from -- there is no route yet that could execute them, so wiring them
in now would be dead, untestable code.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from db.repository import Repository

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"
ANTHROPIC_MAX_TOKENS = 4096

# A small, fixed picker for the settings page -- never free text, so a
# typo'd model name can't silently reach the API as an invalid request.
AI_MODEL_CHOICES: tuple[str, ...] = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5")
DEFAULT_AI_MODEL = "claude-sonnet-5-5"


class AnthropicApiError(RuntimeError):
    """Raised on any HTTP/URL/response failure talking to the Anthropic
    Messages API. `call_messages_api` raises this rather than ever
    returning a fabricated response in its place -- there is no
    "degrade gracefully" story for an AI call that didn't happen."""


def call_messages_api(
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    system: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """POST to Anthropic's real Messages API via plain `urllib.request`
    -- no `anthropic` SDK dependency. `tools`/`system` are omitted from
    the request body entirely when not given, rather than sent empty.
    Raises `AnthropicApiError` on any transport failure, non-2xx
    response, or unparseable body."""
    payload: dict[str, Any] = {"model": model, "max_tokens": ANTHROPIC_MAX_TOKENS, "messages": messages}
    if tools:
        payload["tools"] = tools
    if system:
        payload["system"] = system

    request = urllib.request.Request(
        ANTHROPIC_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise AnthropicApiError(f"Anthropic API returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise AnthropicApiError(f"Could not reach the Anthropic API: {exc.reason}") from exc

    try:
        return json.loads(body)
    except ValueError as exc:
        raise AnthropicApiError(f"Anthropic API returned an unparseable response: {exc}") from exc


def ai_assistant_enabled(repo: "Repository", project: str) -> bool:
    """True only when `project` has both a saved API key AND an
    explicit `enabled_at` timestamp -- the one gate every AI route must
    check before it is allowed to reach `call_messages_api`. A project
    with no row at all (the default for every project that has never
    opened its own AI settings page) is False here, same as one whose
    key was cleared."""
    settings = repo.get_ai_settings(project)
    return settings is not None and bool(settings["anthropic_api_key"]) and settings["enabled_at"] is not None


@dataclass(frozen=True)
class ToolSpec:
    """One tool the assistant may call, in Anthropic's own native
    tool-use shape. `read_only` tools are dispatched and their result
    fed straight back into the same turn; a mutating tool is never
    given to the model until Feature 4b's plan-review queue exists to
    gate it (see this module's own docstring)."""
    name: str
    description: str
    args_schema: dict[str, Any]
    read_only: bool
    handler: Callable[["Repository", dict[str, Any]], Any]


def _tool_list_pits(repo: "Repository", args: dict[str, Any]) -> Any:
    return [p.pit_id for p in repo.list_pits() if p.project == args["project"]]


def _tool_get_pit_summary(repo: "Repository", args: dict[str, Any]) -> Any:
    summary = repo.get_pit_summary(args["pit_id"])
    return None if summary is None else summary.__dict__


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "list_pits": ToolSpec(
        name="list_pits",
        description="List the pit IDs logged for a project.",
        args_schema={
            "type": "object",
            "properties": {"project": {"type": "string"}},
            "required": ["project"],
        },
        read_only=True,
        handler=_tool_list_pits,
    ),
    "get_pit_summary": ToolSpec(
        name="get_pit_summary",
        description="Get one pit's own real, computed summary (depth, washed/block grade, lithology/zone breakdown).",
        args_schema={
            "type": "object",
            "properties": {"pit_id": {"type": "string"}},
            "required": ["pit_id"],
        },
        read_only=True,
        handler=_tool_get_pit_summary,
    ),
}


def anthropic_tool_definitions(registry: dict[str, ToolSpec] = TOOL_REGISTRY) -> list[dict[str, Any]]:
    """`registry`'s own tools, reshaped into the `tools=[...]` list the
    Messages API itself expects."""
    return [
        {"name": spec.name, "description": spec.description, "input_schema": spec.args_schema}
        for spec in registry.values()
    ]
