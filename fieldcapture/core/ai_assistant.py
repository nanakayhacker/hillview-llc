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

Feature 4b (this revision) adds the mutating tools (`create_pit`,
`save_note`, `regenerate_exports`) and `run_conversation_turn`'s own
tool-use dispatch loop: a `read_only` tool is executed immediately and
its result fed straight back to the model in the same turn; a
mutating one is never executed by the model's own say-so -- it is
queued as an `ai_pending_plans` row and the loop stops there, handing
control back to the user's own explicit "Run"/"Cancel" click (see
`webapp/app.py`'s `/ai/plans/<id>/run` route). `save_note` -- the
"memory" half of this feature -- is deliberately just another
mutating tool rather than a parallel approval mechanism: a note the
assistant proposes is queued and only written to `ai_project_notes`
once the user runs that same plan, exactly like any other mutating
tool call.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from core.export_excel import export_all
from core.models import PitHeader

if TYPE_CHECKING:
    from db.repository import Repository

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"
ANTHROPIC_MAX_TOKENS = 4096

# A hard ceiling on how many read-only tool round-trips one
# `run_conversation_turn` call will make before giving up -- a model
# that just keeps calling read-only tools without ever producing a
# final reply or a mutating tool call must not spin this app (and the
# API bill) forever.
MAX_TOOL_ROUNDS = 6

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


def _tool_create_pit(repo: "Repository", args: dict[str, Any]) -> Any:
    """Mutating -- never called directly by the model; only ever
    reached from `webapp/app.py`'s `/ai/plans/<id>/run` once the user
    has explicitly approved the queued plan. `pit_id` is generated the
    same way the ordinary `/pits/new` form generates one (the
    project's own `pit_prefix` plus the given number), never taken
    from the model directly, so an AI-created pit can't collide with
    this project's own real numbering convention."""
    import datetime as _dt

    project_row = next((p for p in repo.list_projects() if p["name"] == args["project"]), None)
    if project_row is None:
        raise ValueError(f"No such project {args['project']!r}.")
    pit_id = f"{project_row['pit_prefix']}{args['pit_number']}"
    pit = PitHeader(
        pit_id=pit_id, project=args["project"], prospect=args["prospect"],
        max_depth_m=float(args["max_depth_m"]), planned_intervals=int(args["planned_intervals"]),
        easting=float(args["easting"]), northing=float(args["northing"]), rl=float(args["rl"]),
        logger=args["logger"], date=_dt.date.fromisoformat(args["date"]),
        landform=args["landform"], comments=args.get("comments", ""),
        pit_condition=args.get("pit_condition") or None, pit_type=args.get("pit_type") or None,
    )
    repo.create_pit(pit)
    return {"pit_id": pit_id}


def _tool_save_note(repo: "Repository", args: dict[str, Any]) -> Any:
    """Mutating -- the "memory" tool. Same run-only-on-approval rule as
    every other mutating tool: the note text in the queued plan is
    never written to `ai_project_notes` until the user runs it."""
    note_id = repo.create_ai_note(args["project"], args["note"])
    return {"note_id": note_id}


def _tool_regenerate_exports(repo: "Repository", args: dict[str, Any]) -> Any:
    """Mutating. `output_dir` is injected by the webapp route at run
    time (`app.exports_dir`) -- `core/ai_assistant.py` itself has no
    notion of the app's own configured exports folder, and the model
    is never given a filesystem path to choose on its own."""
    paths = export_all(repo, args["output_dir"])
    return {"files": [str(p) for p in paths.values()]}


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
    "create_pit": ToolSpec(
        name="create_pit",
        description="Propose initialising a new pit for this project. Never runs immediately -- queued for the user's own explicit approval.",
        args_schema={
            "type": "object",
            "properties": {
                "project": {"type": "string"}, "prospect": {"type": "string"},
                "pit_number": {"type": "string", "description": "Appended to the project's own pit_prefix to form the real pit_id."},
                "max_depth_m": {"type": "number"}, "planned_intervals": {"type": "integer"},
                "easting": {"type": "number"}, "northing": {"type": "number"}, "rl": {"type": "number"},
                "logger": {"type": "string"}, "date": {"type": "string", "description": "ISO date, e.g. 2026-04-05"},
                "landform": {"type": "string"}, "comments": {"type": "string"},
            },
            "required": [
                "project", "prospect", "pit_number", "max_depth_m", "planned_intervals",
                "easting", "northing", "rl", "logger", "date", "landform",
            ],
        },
        read_only=False,
        handler=_tool_create_pit,
    ),
    "save_note": ToolSpec(
        name="save_note",
        description="Propose saving a note to this project's own AI memory. Never written immediately -- queued for the user's own explicit approval.",
        args_schema={
            "type": "object",
            "properties": {"project": {"type": "string"}, "note": {"type": "string"}},
            "required": ["project", "note"],
        },
        read_only=False,
        handler=_tool_save_note,
    ),
    "regenerate_exports": ToolSpec(
        name="regenerate_exports",
        description="Propose regenerating all five workbook exports from the current data. Never runs immediately -- queued for the user's own explicit approval.",
        args_schema={"type": "object", "properties": {}},
        read_only=False,
        handler=_tool_regenerate_exports,
    ),
}


def anthropic_tool_definitions(registry: dict[str, ToolSpec] = TOOL_REGISTRY) -> list[dict[str, Any]]:
    """`registry`'s own tools, reshaped into the `tools=[...]` list the
    Messages API itself expects."""
    return [
        {"name": spec.name, "description": spec.description, "input_schema": spec.args_schema}
        for spec in registry.values()
    ]


def extract_text(content_blocks: list[dict[str, Any]]) -> str:
    """The plain-text parts of one message's own content blocks,
    concatenated -- used both to show a final reply and to render a
    stored message's history in the chat template."""
    return "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")


def _system_prompt(project: str) -> str:
    return (
        f"You are FieldCapture's own project assistant for {project!r}, an alluvial gold "
        "exploration project. Use the tools you are given to look at this project's own real "
        "data before answering -- never invent a pit, a grade, or a number you have not "
        "actually retrieved. Any tool that changes data or saves a note is only ever queued "
        "for the user's own explicit approval; it never runs immediately."
    )


@dataclass(frozen=True)
class AssistantTurnResult:
    """What one call to `run_conversation_turn` produced: either the
    conversation reached a final text reply with no tool call left to
    resolve, or it stopped because a mutating tool is now queued and
    needs the user's own explicit "Run"/"Cancel" decision before the
    conversation can continue."""
    final_text: str | None
    pending_plan_id: int | None


def run_conversation_turn(
    repo: "Repository",
    project: str,
    conversation_id: int,
    user_text: str,
    api_key: str,
    model: str,
    tool_registry: dict[str, ToolSpec] = TOOL_REGISTRY,
) -> AssistantTurnResult:
    """Appends `user_text` to `conversation_id`'s own stored history,
    then runs Anthropic's native tool-use loop: call the API, execute
    every `read_only` tool call it asks for and feed the results
    straight back, and repeat -- up to `MAX_TOOL_ROUNDS` times -- until
    either a plain text reply comes back with no tool calls left, or a
    *mutating* tool call appears. A mutating call is never executed
    here: it is queued as one `ai_pending_plans` row and the loop
    stops immediately, even if the same response asked for other,
    read-only tool calls alongside it -- the model sees how the
    mutating call was actually resolved (run or cancelled) on its own
    next turn, once the user has decided, rather than this loop
    guessing at what happens after a mutating call before it exists."""
    repo.add_ai_message(conversation_id, "user", json.dumps([{"type": "text", "text": user_text}]))
    messages = [
        {"role": row["role"], "content": json.loads(row["content"])}
        for row in repo.list_ai_messages(conversation_id)
    ]
    system = _system_prompt(project)
    tools = anthropic_tool_definitions(tool_registry)

    for _ in range(MAX_TOOL_ROUNDS):
        response = call_messages_api(api_key, model, messages, tools=tools, system=system)
        content = response.get("content", [])
        repo.add_ai_message(conversation_id, "assistant", json.dumps(content))
        messages.append({"role": "assistant", "content": content})

        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if not tool_uses:
            return AssistantTurnResult(final_text=extract_text(content), pending_plan_id=None)

        mutating = next((b for b in tool_uses if not tool_registry[b["name"]].read_only), None)
        if mutating is not None:
            plan_id = repo.create_ai_pending_plan(conversation_id, json.dumps(mutating))
            return AssistantTurnResult(final_text=extract_text(content) or None, pending_plan_id=plan_id)

        tool_results = [
            {
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": json.dumps(tool_registry[block["name"]].handler(repo, block.get("input", {})), default=str),
            }
            for block in tool_uses
        ]
        repo.add_ai_message(conversation_id, "user", json.dumps(tool_results))
        messages.append({"role": "user", "content": tool_results})

    raise AnthropicApiError(f"Gave up after {MAX_TOOL_ROUNDS} tool-use rounds with no final reply.")
