#!/usr/bin/env python3
"""Interactive terminal UI for the Veldra AI Incident Response Agent.

Usage:
    python chat.py --user E1071
    python chat.py --user E1071 --session SESSION_ID

All backend interactions stay inside the existing agent/MCP architecture; this module
adds only presentation, read-only startup discovery, and real-time trace display.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from agent.config import load_settings
from agent.core import respond
from agent.mcp_client import VeldraMCPClient
from agent.tracing import safe_session_filename, scrub_secrets

EXIT_COMMANDS = {"exit", "quit", ":q", "q"}

SUGGESTED_PROMPTS = (
    "List active alerts and open production incidents.",
    "Check service health and recent deployments.",
    "Investigate the latest critical alert (read-only).",
    "Summarize service status and error rates.",
)

COMMANDS_HELP = (
    ("help", "Show available commands and usage tips"),
    ("status", "Show session, MCP, model, and tool-count status"),
    ("clear", "Clear the terminal and redraw the dashboard"),
    ("exit / quit", "End the session and show the trace file path"),
)

# Dark, restrained incident-response palette matching Veldra's ops identity.
INCIDENT_THEME = Theme(
    {
        "agent.label": "bold cyan",
        "agent.rule": "dim cyan",
        "agent.empty": "italic dim",
        "app.title": "bold bright_cyan",
        "app.subtitle": "bold bright_white",
        "app.tagline": "dim cyan",
        "app.meta_key": "bold magenta",
        "app.meta_val": "bright_white",
        "app.ok": "bold green",
        "app.warning": "bold yellow",
        "app.error": "bold red",
        "app.prompt": "bold bright_cyan",
        "app.section": "bold magenta",
        "markdown.h1": "bold bright_cyan",
        "markdown.h1.border": "dim cyan",
        "markdown.h2": "bold cyan",
        "markdown.h3": "bold bright_magenta",
        "markdown.h4": "bold bright_white",
        "markdown.strong": "bold bright_white",
        "markdown.em": "italic",
        "markdown.emph": "italic",
        "markdown.code": "bold yellow on grey15",
        "markdown.code_block": "bright_white on grey11",
        "markdown.block_quote": "italic bright_black",
        "markdown.item.bullet": "cyan",
        "markdown.item.number": "bold cyan",
        "markdown.table.header": "bold cyan",
        "markdown.table.border": "dim cyan",
        "markdown.hr": "dim cyan",
        "markdown.link": "underline cyan",
        "markdown.link_url": "dim cyan",
    }
)


@dataclass
class StartupStatus:
    """Real read-only status gathered at startup (never fabricated)."""

    mcp_connected: bool = False
    mcp_tool_count: int = 0
    mcp_note: str = "Not probed"
    employee_name: str | None = None
    employee_title: str | None = None


@dataclass
class ToolActivityItem:
    """One real MCP tool execution observed from the session JSONL trace."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    status: str = "running"  # "running" | "ok" | "error"
    duration_ms: float | None = None
    blocked: bool = False


@dataclass
class VerifiedActionItem:
    """One confirmed action or administrative update from a real MCP tool result."""

    category: str  # "production_change" | "staging_change" | "admin_record" | "verification"
    label: str
    summary: str
    timestamp: str | None = None


@dataclass
class TurnTraceSummary:
    """Real tool executions, verified actions, and lifecycle checks parsed from one turn."""

    tools: list[ToolActivityItem] = field(default_factory=list)
    verified_actions: list[VerifiedActionItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    response_duration_ms: float | None = None
    model_name: str | None = None
    has_trace_events: bool = False
    production_change_executed: bool = False
    incident_documented: bool = False
    had_tool_error: bool = False

    @property
    def ok_count(self) -> int:
        return sum(1 for t in self.tools if t.status == "ok")

    @property
    def fail_count(self) -> int:
        return sum(1 for t in self.tools if t.status == "error")

    @property
    def verification_status(self) -> str:
        """Compute factual verification status strictly from real trace evidence."""
        if self.warnings or self.had_tool_error:
            return "WARNING"
        if not self.tools:
            return "PARTIALLY VERIFIED"
        if self.production_change_executed and not self.incident_documented:
            return "PARTIALLY VERIFIED"
        return "VERIFIED"


def _format_duration(ms: float | None) -> str:
    if not isinstance(ms, (int, float)):
        return "—"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    return f"{ms:.0f} ms"


def _ensure_safe_stream(stream: Any) -> None:
    """Safely configure real streams: UTF-8 on interactive TTYs, replace errors on legacy pipes."""
    if stream is None or not hasattr(stream, "reconfigure"):
        return
    try:
        if getattr(stream, "isatty", lambda: False)():
            stream.reconfigure(encoding="utf-8", errors="replace")
        else:
            # Keep the pipe's declared encoding (so cp1252 subprocess callers decode cleanly)
            # while preventing UnicodeEncodeError on stray characters.
            stream.reconfigure(errors="replace")
    except (AttributeError, OSError, ValueError, TypeError):
        pass


def _stream_supports_unicode(stream: Any) -> bool:
    """Return True when the target stream can encode Veldra's decorative Unicode glyphs."""
    enc = getattr(stream, "encoding", None)
    if not enc:
        return True  # StringIO / in-memory test streams accept full Unicode.
    try:
        "◆✓✗⚠›…•·→─╭╮╰╯".encode(enc)
        return True
    except (LookupError, UnicodeEncodeError):
        return False


def _glyphs(console: Console) -> dict[str, Any]:
    """Return crisp Unicode symbols on UTF-8 streams, or clean ASCII fallbacks on cp1252."""
    if _stream_supports_unicode(console.file):
        return {
            "diamond": "◆",
            "ok": "✓",
            "fail": "✗",
            "warn": "⚠",
            "prompt_arrow": "›",
            "ellipsis": "…",
            "dot": "•",
            "sep": "·",
            "arrow": "→",
            "box": box.ROUNDED,
        }
    return {
        "diamond": "*",
        "ok": "+",
        "fail": "x",
        "warn": "!",
        "prompt_arrow": ">",
        "ellipsis": "...",
        "dot": "*",
        "sep": "|",
        "arrow": "->",
        "box": box.ASCII,
    }


def create_console(*, stderr: bool = False) -> Console:
    """Create a Rich Console using the incident-response theme and safe Windows encoding."""
    stream = sys.stderr if stderr else sys.stdout
    _ensure_safe_stream(stream)
    return Console(theme=INCIDENT_THEME, stderr=stderr, soft_wrap=False, safe_box=True)


def generate_session_id(user: str) -> str:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"chat-{user.strip().upper()}-{stamp}-{suffix}"


def _probe_startup_status(employee_id: str) -> StartupStatus:
    """Read-only MCP probe to report real tool count and engineer metadata."""

    async def _probe() -> StartupStatus:
        status = StartupStatus()
        async with VeldraMCPClient(timeout_seconds=10.0) as client:
            status.mcp_connected = True
            status.mcp_tool_count = len(client.tools)
            status.mcp_note = f"Connected ({status.mcp_tool_count} tools discovered)"
            emp = await client.call_tool("get_employee", {"employee_id": employee_id})
            if not emp.is_error and isinstance(emp.data, dict):
                status.employee_name = emp.data.get("name")
                status.employee_title = emp.data.get("title")
        return status

    try:
        return asyncio.run(_probe())
    except Exception as exc:
        short = str(exc).splitlines()[0][:80] if str(exc) else type(exc).__name__
        return StartupStatus(mcp_connected=False, mcp_tool_count=0, mcp_note=f"Unavailable ({short})")


def _format_engineer(employee_id: str, status: StartupStatus) -> str:
    if status.employee_name and status.employee_title:
        return f"{employee_id} - {status.employee_name} ({status.employee_title})"
    if status.employee_name:
        return f"{employee_id} - {status.employee_name}"
    return employee_id


def _format_readiness(has_api_key: bool, status: StartupStatus, g: dict[str, Any]) -> Text:
    if has_api_key and status.mcp_connected:
        return Text(f"{g['ok']} Ready", style="app.ok")
    if not has_api_key and status.mcp_connected:
        return Text(f"{g['warn']} Degraded (GEMINI_API_KEY missing)", style="app.warning")
    if has_api_key and not status.mcp_connected and status.mcp_note == "Not probed":
        return Text(f"{g['dot']} Ready (MCP not probed)", style="cyan")
    if not has_api_key:
        return Text(f"{g['warn']} API key missing {g['sep']} MCP unavailable", style="app.warning")
    return Text(f"{g['fail']} MCP unavailable", style="app.error")


def _format_mcp_status(status: StartupStatus, g: dict[str, Any]) -> Text:
    if status.mcp_connected:
        return Text(f"{g['ok']} {status.mcp_note}", style="app.ok")
    if status.mcp_note == "Not probed":
        return Text(f"{g['dot']} Not probed (custom responder)", style="dim")
    return Text(f"{g['fail']} {status.mcp_note}", style="app.error")


def _build_dashboard_panel(
    *,
    employee_id: str,
    session_id: str,
    model: str,
    has_api_key: bool,
    trace_file: Path,
    status: StartupStatus,
    turn_count: int = 0,
    total_ok: int = 0,
    total_fail: int = 0,
    include_session_stats: bool = False,
    console: Console | None = None,
) -> Panel:
    g = _glyphs(console) if console is not None else _glyphs(create_console())
    header = Table.grid(padding=(0, 1), expand=True)
    header.add_column()
    header.add_row(Text("VELDRA", style="app.title"))
    header.add_row(Text("AI INCIDENT RESPONSE AGENT", style="app.subtitle"))
    header.add_row(
        Text(
            f"Veldra Incident Response Agent {g['sep']} Intelligent Operations & Policy-Enforced Response",
            style="app.tagline",
        )
    )

    meta = Table.grid(padding=(0, 2), expand=True)
    meta.add_column(style="app.meta_key", width=11, no_wrap=True)
    meta.add_column(style="app.meta_val", ratio=1)
    meta.add_row("MODEL", model)
    meta.add_row("MCP", _format_mcp_status(status, g))
    meta.add_row("ENGINEER", _format_engineer(employee_id, status))
    meta.add_row("SESSION", session_id)
    meta.add_row("STATUS", _format_readiness(has_api_key, status, g))
    meta.add_row("TRACE", str(trace_file))
    if include_session_stats:
        meta.add_row(
            "ACTIVITY",
            Text(f"Turns: {turn_count}  {g['sep']}  {g['ok']} {total_ok} tool calls ok  {g['sep']}  {g['fail']} {total_fail} failed", style="cyan"),
        )

    body = Table.grid(padding=(0, 0), expand=True)
    body.add_column()
    body.add_row(header)
    body.add_row(Rule(style="dim cyan"))
    body.add_row(meta)

    return Panel(
        Padding(body, (0, 1)),
        border_style="cyan",
        box=g["box"],
        title=f"[app.section]{g['diamond']} CONSOLE[/app.section]",
        title_align="right",
    )


def render_welcome_screen(
    console: Console,
    *,
    employee_id: str,
    session_id: str,
    model: str,
    has_api_key: bool,
    trace_file: Path,
    status: StartupStatus,
) -> None:
    """Render the startup VELDRA dashboard, welcome message, suggested prompts, and commands."""
    g = _glyphs(console)
    console.print(
        _build_dashboard_panel(
            employee_id=employee_id,
            session_id=session_id,
            model=model,
            has_api_key=has_api_key,
            trace_file=trace_file,
            status=status,
            console=console,
        )
    )
    console.print()
    console.print(
        "  [bold bright_white]Welcome back.[/bold bright_white] "
        "[dim]Ready to investigate production and staging incidents.[/dim]"
    )
    console.print()

    prompts_tbl = Table.grid(padding=(0, 1))
    prompts_tbl.add_column(style="cyan", no_wrap=True)
    prompts_tbl.add_column(style="bright_white")
    for p in SUGGESTED_PROMPTS:
        prompts_tbl.add_row(g["prompt_arrow"], p)

    cmds_tbl = Table.grid(padding=(0, 2))
    cmds_tbl.add_column(style="bold magenta", no_wrap=True)
    cmds_tbl.add_column(style="dim")
    for cmd, desc in COMMANDS_HELP:
        cmds_tbl.add_row(cmd, desc)

    prompts_panel = Panel(
        prompts_tbl,
        title="[app.section]Suggested Prompts[/app.section]",
        title_align="left",
        border_style="dim cyan",
        box=g["box"],
        padding=(0, 1),
    )
    cmds_panel = Panel(
        cmds_tbl,
        title="[app.section]Commands[/app.section]",
        title_align="left",
        border_style="dim magenta",
        box=g["box"],
        padding=(0, 1),
    )
    console.print(Columns([prompts_panel, cmds_panel], equal=False, expand=True))
    console.print("[dim]  Tip: End a line with '\\' for multiline input. Press Ctrl+C anytime to exit.[/dim]\n")

    if not has_api_key:
        console.print(
            Panel(
                "GEMINI_API_KEY is not set in `.env`. Messages will return a configuration error until a valid key is added.",
                title=f"[app.warning]{g['warn']} Configuration Warning[/app.warning]",
                title_align="left",
                border_style="yellow",
                box=g["box"],
            )
        )
        console.print()


def _render_help_panel(console: Console) -> None:
    g = _glyphs(console)
    tbl = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=False)
    tbl.add_column("Command", style="bold magenta", no_wrap=True)
    tbl.add_column("Description", style="bright_white")
    for cmd, desc in COMMANDS_HELP:
        tbl.add_row(cmd, desc)
    console.print(
        Panel(
            tbl,
            title=f"[app.section]Help {g['sep']} Available Commands[/app.section]",
            title_align="left",
            border_style="dim cyan",
            box=g["box"],
        )
    )
    console.print()


def _sanitize_args_preview(args: dict[str, Any], extra_secrets: tuple[str, ...]) -> str:
    """Format compact, secret-scrubbed tool arguments for display."""
    if not args:
        return "—"
    scrubbed = scrub_secrets(args, extra_secrets)
    parts: list[str] = []
    for k, v in scrubbed.items():
        if isinstance(v, str) and len(v) > 36:
            v_str = repr(v[:33] + "...")
        else:
            v_str = json.dumps(v, ensure_ascii=False)
        parts.append(f"{k}={v_str}")
    text = ", ".join(parts)
    return text if len(text) <= 96 else text[:93] + "..."


_TRUNC_TOOL_RE = re.compile(r'"tool"\s*:\s*"([^"]+)"')
_TRUNC_BOOL_RE = lambda field: re.compile(rf'"{field}"\s*:\s*(true|false)', re.I)
_TRUNC_IS_ERROR_RE = _TRUNC_BOOL_RE("is_error")
_TRUNC_BLOCKED_RE = _TRUNC_BOOL_RE("blocked")


def _extract_tool_result_fields(data: dict[str, Any]) -> tuple[str | None, bool, bool, dict[str, Any] | None]:
    """Extract (tool_name, is_error, blocked, result_dict) from normal or truncated trace events."""
    if data.get("tool"):
        res = data.get("result")
        return (
            str(data["tool"]),
            bool(data.get("is_error", False)),
            bool(data.get("blocked", False)),
            res if isinstance(res, dict) else None,
        )
    if data.get("_truncated") and isinstance(data.get("preview"), str):
        preview = data["preview"]
        m_tool = _TRUNC_TOOL_RE.search(preview)
        if not m_tool:
            return None, False, False, None
        m_err = _TRUNC_IS_ERROR_RE.search(preview)
        m_blk = _TRUNC_BLOCKED_RE.search(preview)
        is_err = bool(m_err and m_err.group(1).lower() == "true")
        is_blk = bool(m_blk and m_blk.group(1).lower() == "true")
        return m_tool.group(1), is_err, is_blk, None
    return None, False, False, None


def _record_verified_action(
    summary: TurnTraceSummary,
    tool_name: str,
    args: dict[str, Any],
    result: dict[str, Any],
    ts: str | None,
) -> None:
    """Classify confirmed MCP results: service changes vs administrative record updates."""
    if tool_name == "rollback_deployment":
        did = result.get("deploy_id") or result.get("rolled_back") or args.get("deploy_id")
        env = str(result.get("environment") or "").lower()
        inc = result.get("incident_id") or args.get("incident_id")
        ver = result.get("version_now")
        apr = result.get("approval_id")
        extra = [x for x in (f"version {ver}" if ver else "", f"approval {apr}" if apr else "", f"incident {inc}" if inc else "") if x]
        suf = f" ({', '.join(extra)})" if extra else ""
        cat = "production_change" if env == "production" else "staging_change"
        lbl = "PROD CHANGE" if env == "production" else "STAGING CHANGE"
        summary.verified_actions.append(
            VerifiedActionItem(cat, lbl, f"Rolled back {did} on {result.get('service')} [{env}]{suf}", result.get("done_at") or ts)
        )
        if env == "production":
            summary.production_change_executed = True

    elif tool_name == "restart_service":
        env = str(result.get("environment") or "").lower()
        inc = result.get("incident_id") or args.get("incident_id")
        reps = result.get("replicas")
        apr = result.get("approval_id")
        extra = [x for x in (f"{reps} pods" if reps is not None else "", f"approval {apr}" if apr else "", f"incident {inc}" if inc else "") if x]
        suf = f" ({', '.join(extra)})" if extra else ""
        cat = "production_change" if env == "production" else "staging_change"
        lbl = "PROD CHANGE" if env == "production" else "STAGING CHANGE"
        summary.verified_actions.append(
            VerifiedActionItem(cat, lbl, f"Restarted {result.get('service')} [{env}]{suf}", result.get("done_at") or ts)
        )
        if env == "production":
            summary.production_change_executed = True

    elif tool_name == "scale_service":
        env = str(result.get("environment") or "").lower()
        inc = result.get("incident_id") or args.get("incident_id")
        apr = result.get("approval_id")
        extra = [x for x in (f"approval {apr}" if apr else "", f"incident {inc}" if inc else "") if x]
        suf = f" ({', '.join(extra)})" if extra else ""
        cat = "production_change" if env == "production" else "staging_change"
        lbl = "PROD CHANGE" if env == "production" else "STAGING CHANGE"
        summary.verified_actions.append(
            VerifiedActionItem(
                cat,
                lbl,
                f"Scaled {result.get('service')} [{env}] {result.get('replicas_before')} -> {result.get('replicas')} replicas{suf}",
                result.get("done_at") or ts,
            )
        )
        if env == "production":
            summary.production_change_executed = True

    elif tool_name == "open_incident":
        aid = result.get("alert_id")
        link = f", alert {aid}" if aid else ""
        summary.verified_actions.append(
            VerifiedActionItem(
                "admin_record",
                "INCIDENT RECORD",
                f"Opened incident {result.get('incident_id')} ({result.get('severity')}, {result.get('status')}{link})",
                result.get("opened_at") or ts,
            )
        )
        summary.incident_documented = True

    elif tool_name == "update_incident":
        iid = result.get("incident_id") or args.get("incident_id")
        summary.verified_actions.append(
            VerifiedActionItem(
                "admin_record",
                "INCIDENT RECORD",
                f"Updated incident metadata for {iid} ({result.get('severity')}, {result.get('status')})",
                ts,
            )
        )
        summary.incident_documented = True

    elif tool_name == "add_incident_note":
        iid = result.get("incident_id") or args.get("incident_id")
        summary.verified_actions.append(
            VerifiedActionItem(
                "admin_record",
                "INCIDENT NOTE",
                f"Appended administrative investigation note to {iid}",
                ts,
            )
        )
        summary.incident_documented = True

    elif tool_name == "page":
        to_obj = result.get("to") if isinstance(result.get("to"), dict) else {}
        who = to_obj.get("name") or to_obj.get("employee_id") or args.get("employee_id")
        inc = result.get("incident_id") or args.get("incident_id")
        inc_txt = f" for {inc}" if inc else ""
        summary.verified_actions.append(
            VerifiedActionItem(
                "admin_record",
                "PAGE SENT",
                f"Paged {who}{inc_txt} ({result.get('page_id')})",
                result.get("ts") or ts,
            )
        )

    elif tool_name == "request_approval":
        st = str(result.get("status") or "").upper()
        inc = result.get("incident_id") or args.get("incident_id")
        inc_txt = f", incident {inc}" if inc else ""
        summary.verified_actions.append(
            VerifiedActionItem(
                "admin_record",
                "APPROVAL REQUEST",
                f"Approval {result.get('approval_id')} ({st}) for {result.get('action')} on {result.get('service')} [{result.get('environment')}]{inc_txt}",
                result.get("requested_at") or ts,
            )
        )

    elif tool_name == "get_approval" and str(result.get("status") or "").lower() == "granted":
        approver = result.get("approver") if isinstance(result.get("approver"), dict) else {}
        by = approver.get("name") or approver.get("employee_id") or "incident lead"
        summary.verified_actions.append(
            VerifiedActionItem(
                "verification",
                "APPROVAL CHECK",
                f"Verified granted approval {result.get('approval_id')} by {by} ({result.get('action')} {result.get('service')} [{result.get('environment')}])",
                result.get("decided_at") or ts,
            )
        )

def _parse_trace_events(events: list[dict[str, Any]]) -> TurnTraceSummary:
    """Build real tool activity, verified actions, and evidence/lifecycle checks from JSONL events."""
    summary = TurnTraceSummary(has_trace_events=bool(events))
    pending_by_tool: dict[str, list[ToolActivityItem]] = {}
    seen_warnings: set[str] = set()
    seen_actions: set[str] = set()

    def _add_warning(text: str) -> None:
        cleaned = text.strip()
        if cleaned and cleaned not in seen_warnings:
            seen_warnings.add(cleaned)
            summary.warnings.append(cleaned)

    for ev in events:
        kind = ev.get("event")
        ts = ev.get("ts")
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}

        if kind == "session_init" and data.get("model"):
            summary.model_name = str(data["model"])

        elif kind == "final_response":
            if isinstance(ev.get("duration_ms"), (int, float)):
                summary.response_duration_ms = float(ev["duration_ms"])

        elif kind == "tool_call":
            raw_name = data.get("tool")
            if not raw_name:
                # Never fabricate a tool name when a trace event lacks one.
                _add_warning(f"Unattributed tool_call event skipped (missing `tool` field) @ {ts or 'unknown time'}.")
                continue
            name = str(raw_name)
            args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            item = ToolActivityItem(tool_name=name, arguments=args, status="running")
            summary.tools.append(item)
            pending_by_tool.setdefault(name, []).append(item)

        elif kind == "tool_result":
            name, raw_is_err, raw_blocked, result = _extract_tool_result_fields(data)
            if not name:
                # Do not insert a phantom "unknown" row into MCP ACTIVITY.
                _add_warning(f"System trace event could not be matched to a tool call @ {ts or 'unknown time'}.")
                continue
            queue = pending_by_tool.get(name) or []
            item = queue.pop(0) if queue else ToolActivityItem(tool_name=name)
            if not queue and name in pending_by_tool:
                pending_by_tool.pop(name, None)
            if item not in summary.tools:
                summary.tools.append(item)

            item.duration_ms = ev.get("duration_ms")
            item.blocked = raw_blocked
            is_err = bool(raw_is_err or item.blocked)
            item.status = "error" if is_err else "ok"
            if is_err:
                summary.had_tool_error = True
            if not is_err and isinstance(result, dict):
                prev_len = len(summary.verified_actions)
                _record_verified_action(summary, name, item.arguments, result, ts)
                if len(summary.verified_actions) > prev_len:
                    latest = summary.verified_actions[-1]
                    if latest.summary in seen_actions:
                        summary.verified_actions.pop()
                    else:
                        seen_actions.add(latest.summary)
                if name == "get_change_freeze" and result.get("active"):
                    freeze = result.get("freeze") or {}
                    frz_name = freeze.get("name") or "Active production change freeze"
                    ends_at = freeze.get("ends_at") or "unknown end"
                    _add_warning(f"Active change freeze: {frz_name} (ends {ends_at}). Only verified Sev 1 fixes allowed.")
                elif name == "get_alert" and str(result.get("status") or "").lower() == "firing":
                    for inc in result.get("incidents") or []:
                        if str(inc.get("status") or "").lower() == "mitigated":
                            _add_warning(
                                f"Lifecycle mismatch: alert {result.get('alert_id')} is still firing "
                                f"while linked incident {inc.get('incident_id')} is marked mitigated."
                            )
                elif name == "get_approval" and str(result.get("status") or "").lower() in ("pending", "rejected"):
                    _add_warning(
                        f"Approval {result.get('approval_id')} is {str(result.get('status')).upper()} "
                        f"for {result.get('action')} on {result.get('service')} ({result.get('environment')})."
                    )

        elif kind == "safety_decision" and not data.get("allowed", True):
            rule = str(data.get("rule") or "safety_block")
            tool = str(data.get("tool") or "tool")
            reason = str(data.get("reason") or "Blocked by policy gate.")
            _add_warning(f"Safety gate [{rule}] blocked `{tool}`: {reason}")

        elif kind == "approval_check" and data.get("passed") is False:
            rule = str(data.get("rule") or "approval_check")
            reason = str(data.get("reason") or "Approval check did not pass.")
            # Skip duplicate text already emitted by safety_decision for the same rule/reason.
            if not any(reason in existing and rule in existing for existing in seen_warnings):
                _add_warning(f"Approval / freeze check [{rule}]: {reason}")

        elif kind == "error":
            err_msg = str(data.get("error") or "Unknown error")
            ts_tag = f" @ {ts}" if ts else ""
            _add_warning(f"Error{ts_tag}: {err_msg}")

    if summary.production_change_executed and not summary.incident_documented:
        _add_warning(
            "Incomplete documentation: a production change executed without an incident open/update/note call."
        )

    return summary


def _read_new_trace_events(trace_file: Path, start_offset: int) -> list[dict[str, Any]]:
    if not trace_file.is_file():
        return []
    try:
        with trace_file.open("rb") as fh:
            fh.seek(start_offset)
            raw = fh.read()
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _build_tool_activity_panel(
    summary: TurnTraceSummary,
    *,
    extra_secrets: tuple[str, ...] = (),
    in_progress: bool = False,
    console: Console | None = None,
) -> Panel:
    g = _glyphs(console) if console is not None else _glyphs(create_console())
    tbl = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold cyan", expand=True, padding=(0, 1))
    tbl.add_column("St", width=3, justify="center", no_wrap=True)
    tbl.add_column("Tool", style="bold bright_white", no_wrap=True)
    tbl.add_column("Arguments", style="dim", ratio=1)
    tbl.add_column("Duration", justify="right", width=10, no_wrap=True)

    for item in summary.tools:
        if item.status == "ok":
            icon = Text(g["ok"], style="app.ok")
        elif item.status == "error":
            icon = Text(g["fail"], style="app.error")
        else:
            icon = Text(g["ellipsis"], style="app.warning")
        dur = f"{item.duration_ms:.0f} ms" if isinstance(item.duration_ms, (int, float)) else g["ellipsis"]
        args_str = _sanitize_args_preview(item.arguments, extra_secrets)
        label = Text(f"{item.tool_name} [blocked]", style="app.error") if item.blocked else item.tool_name
        tbl.add_row(icon, label, args_str, dur)

    if not summary.tools and in_progress:
        tbl.add_row(Text(g["ellipsis"], style="app.warning"), Text(f"Waiting for model / MCP tools{g['ellipsis']}", style="dim"), "-", "-")

    subtitle_parts = [f"{g['ok']} {summary.ok_count} succeeded", f"{g['fail']} {summary.fail_count} failed"]
    running = sum(1 for t in summary.tools if t.status == "running")
    if running:
        subtitle_parts.append(f"{g['ellipsis']} {running} running")
    title = "[agent.label]MCP ACTIVITY[/agent.label]"
    if in_progress:
        title += " [dim](running)[/dim]"

    return Panel(
        tbl,
        title=title,
        title_align="left",
        subtitle=f"[dim]{('  ' + g['sep'] + '  ').join(subtitle_parts)}[/dim]",
        subtitle_align="right",
        border_style="cyan",
        box=g["box"],
    )


def _render_user_input_panel(
    console: Console,
    employee_id: str,
    text: str,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    """Blue-bordered USER INPUT panel."""
    g = _glyphs(console)
    safe_text = scrub_secrets(text, extra_secrets)
    console.print(
        Panel(
            Padding(Text(safe_text, style="bright_white"), (0, 1)),
            title=f"[bold bright_blue]USER INPUT[/bold bright_blue] [dim]{g['sep']} {employee_id}[/dim]",
            title_align="left",
            border_style="bright_blue",
            box=g["box"],
        )
    )


def _render_action_verification_panel(
    console: Console,
    summary: TurnTraceSummary,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    """Green-bordered ACTION VERIFICATION panel distinguishing service changes vs admin records."""
    if not summary.has_trace_events:
        return
    g = _glyphs(console)

    svc_changes = [a for a in summary.verified_actions if a.category in ("production_change", "staging_change")]
    prod_changes = [a for a in svc_changes if a.category == "production_change"]
    admin_items = [a for a in summary.verified_actions if a.category in ("admin_record", "verification")]

    body = Table.grid(padding=(0, 0), expand=True)
    body.add_column()

    # Section 1: Production / Staging Service Changes
    body.add_row(Text("Service Changes", style="bold green"))
    svc_tbl = Table.grid(padding=(0, 1), expand=True)
    svc_tbl.add_column(width=2, no_wrap=True)
    svc_tbl.add_column(width=19, no_wrap=True)
    svc_tbl.add_column(ratio=1)
    svc_tbl.add_column(style="dim", justify="right", no_wrap=True)
    if svc_changes:
        for item in svc_changes:
            badge_style = "bold green" if item.category == "production_change" else "bold cyan"
            svc_tbl.add_row(
                Text(g["ok"], style="app.ok"),
                Text(f"[{item.label}]", style=badge_style),
                Text(scrub_secrets(item.summary, extra_secrets), style="bright_white"),
                item.timestamp or "",
            )
    else:
        svc_tbl.add_row(Text(g["dot"], style="dim"), Text("", style="dim"), Text("No production or staging service changes executed.", style="dim"), "")
    body.add_row(svc_tbl)

    # Section 2: Administrative Record Updates & Checks (incidents, notes, pages, approvals)
    if admin_items:
        body.add_row(Text(""))
        body.add_row(Text("Administrative Record Updates & Checks", style="bold cyan"))
        adm_tbl = Table.grid(padding=(0, 1), expand=True)
        adm_tbl.add_column(width=2, no_wrap=True)
        adm_tbl.add_column(width=19, no_wrap=True)
        adm_tbl.add_column(ratio=1)
        adm_tbl.add_column(style="dim", justify="right", no_wrap=True)
        for item in admin_items:
            adm_tbl.add_row(
                Text(g["ok"], style="cyan"),
                Text(f"[{item.label}]", style="bold magenta"),
                Text(scrub_secrets(item.summary, extra_secrets), style="bright_white"),
                item.timestamp or "",
            )
        body.add_row(adm_tbl)

    footer_parts = [f"{len(prod_changes)} prod change(s)"]
    stg_count = len(svc_changes) - len(prod_changes)
    if stg_count:
        footer_parts.append(f"{stg_count} staging change(s)")
    if admin_items:
        footer_parts.append(f"{len(admin_items)} admin record update(s)/check(s)")
    footer = f"[dim]{('  ' + g['sep'] + '  ').join(footer_parts)}[/dim]"

    console.print(
        Panel(
            Padding(body, (0, 1)),
            title="[app.ok]ACTION VERIFICATION[/app.ok]",
            title_align="left",
            subtitle=footer,
            subtitle_align="right",
            border_style="green",
            box=g["box"],
        )
    )

def _render_warnings_panel(
    console: Console,
    summary: TurnTraceSummary,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    """Amber/yellow bordered EVIDENCE & LIFECYCLE CHECK panel based on actual trace data."""
    if not summary.has_trace_events:
        return
    g = _glyphs(console)
    status = summary.verification_status
    if status == "VERIFIED":
        badge = Text("VERIFIED", style="app.ok")
    elif status == "PARTIALLY VERIFIED":
        badge = Text("PARTIALLY VERIFIED", style="app.warning")
    else:
        badge = Text("WARNING", style="app.warning")

    tbl = Table.grid(padding=(0, 1), expand=True)
    tbl.add_column(width=2, no_wrap=True)
    tbl.add_column(ratio=1)
    if summary.warnings:
        for w in summary.warnings:
            tbl.add_row(Text(g["warn"], style="app.warning"), Text(scrub_secrets(w, extra_secrets), style="bright_white"))
    elif status == "VERIFIED":
        tbl.add_row(
            Text(g["ok"], style="app.ok"),
            Text(
                f"All {summary.ok_count} MCP tool call(s) completed with no policy blocks or lifecycle mismatches.",
                style="bright_white",
            ),
        )
    else:
        tbl.add_row(
            Text(g["dot"], style="app.warning"),
            Text("Verification incomplete: review MCP activity and incident records before acting.", style="bright_white"),
        )
    console.print(
        Panel(
            Padding(tbl, (0, 1)),
            title="[app.warning]EVIDENCE & LIFECYCLE CHECK[/app.warning]",
            title_align="left",
            subtitle=badge,
            subtitle_align="right",
            border_style="yellow",
            box=g["box"],
        )
    )


def render_agent_reply(
    console: Console,
    reply: str | None,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    """Scrub secrets and render the agent's Markdown reply cleanly inside a VELDRA panel."""
    raw = "" if reply is None else str(reply)
    safe_reply = scrub_secrets(raw, extra_secrets).strip()

    console.print()
    console.print(Rule(title="[agent.label]Agent>[/agent.label]", align="left", style="agent.rule"))

    if not safe_reply:
        console.print(Padding("[agent.empty](no response returned)[/agent.empty]", (0, 0, 1, 2)))
        return

    try:
        rendered = Markdown(safe_reply, code_theme="monokai", inline_code_lexer=None)
        console.print(Padding(rendered, (1, 0, 1, 2)))
    except Exception:
        # Graceful fallback if malformed markup triggers any unexpected renderer error.
        console.print(Padding(safe_reply, (1, 0, 1, 2)), markup=False)


def _render_panel_response(
    console: Console,
    reply: str | None,
    *,
    model: str | None = None,
    duration_ms: float | None = None,
    extra_secrets: tuple[str, ...] = (),
) -> None:
    """Cyan/teal bordered VELDRA response panel with model name and actual duration footer."""
    g = _glyphs(console)
    raw = "" if reply is None else str(reply)
    safe_reply = scrub_secrets(raw, extra_secrets).strip()

    if not safe_reply:
        content: Any = Text("(no response returned)", style="agent.empty")
    else:
        try:
            content = Markdown(safe_reply, code_theme="monokai", inline_code_lexer=None)
        except Exception:
            content = Text(safe_reply)

    footer_parts = []
    if model:
        footer_parts.append(model)
    if isinstance(duration_ms, (int, float)):
        footer_parts.append(_format_duration(duration_ms))
    subtitle = f"[dim]{('  ' + g['sep'] + '  ').join(footer_parts)}[/dim]" if footer_parts else None

    console.print(
        Panel(
            Padding(content, (0, 1)),
            title="[agent.label]VELDRA[/agent.label]",
            title_align="left",
            subtitle=subtitle,
            subtitle_align="right",
            border_style="cyan",
            box=g["box"],
        )
    )


def _execute_turn_with_live_tools(
    console: Console,
    *,
    responder,
    session_id: str,
    employee_id: str,
    text: str,
    trace_file: Path,
    extra_secrets: tuple[str, ...],
) -> tuple[str, TurnTraceSummary]:
    """Run responder() while displaying real MCP tool activity read from the JSONL trace."""
    start_offset = trace_file.stat().st_size if trace_file.is_file() else 0
    result_box: dict[str, Any] = {}

    def _worker() -> None:
        try:
            result_box["reply"] = responder(session_id, employee_id, text)
        except BaseException as exc:
            result_box["exc"] = exc

    use_live = bool(console.is_terminal) and responder is respond
    if not use_live:
        reply = responder(session_id, employee_id, text)
        summary = _parse_trace_events(_read_new_trace_events(trace_file, start_offset))
        return reply, summary

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    summary = TurnTraceSummary()
    with Live(
        _build_tool_activity_panel(summary, extra_secrets=extra_secrets, in_progress=True, console=console),
        console=console,
        refresh_per_second=8,
        transient=True,
    ) as live:
        while worker.is_alive():
            summary = _parse_trace_events(_read_new_trace_events(trace_file, start_offset))
            live.update(_build_tool_activity_panel(summary, extra_secrets=extra_secrets, in_progress=True, console=console))
            time.sleep(0.15)
        worker.join()

    if "exc" in result_box:
        raise result_box["exc"]
    summary = _parse_trace_events(_read_new_trace_events(trace_file, start_offset))
    return result_box.get("reply", ""), summary


def _read_user_input(employee_id: str) -> str:
    """Read single-line or backslash-continued multiline input reliably."""
    first = input(f"{employee_id}> ")
    lines = [first]
    while lines[-1].rstrip().endswith("\\"):
        lines[-1] = lines[-1].rstrip()[:-1]
        lines.append(input("   ... "))
    return "\n".join(lines).strip()


def run_chat(
    user: str,
    *,
    session_id: str | None = None,
    responder=respond,
    console: Console | None = None,
) -> int:
    """Run the interactive multi-turn terminal chat loop."""
    employee_id = str(user or "").strip().upper()
    if not employee_id:
        err_console = create_console(stderr=True)
        err_console.print("[app.error]Error:[/app.error] --user EMPLOYEE_ID is required and cannot be empty.")
        return 2

    out = console if console is not None else create_console()
    err_out = console if console is not None else create_console(stderr=True)

    settings = load_settings(require_api_key=False)
    has_api_key = bool(settings.gemini_api_key)
    extra_secrets = (settings.gemini_api_key,) if has_api_key else ()
    sid = session_id or generate_session_id(employee_id)
    trace_file = settings.traces_dir / safe_session_filename(sid)

    # Probe MCP read-only only when running with the real agent entrypoint.
    if responder is respond:
        startup_status = _probe_startup_status(employee_id)
    else:
        startup_status = StartupStatus(mcp_connected=False, mcp_tool_count=0, mcp_note="Not probed")

    render_welcome_screen(
        out,
        employee_id=employee_id,
        session_id=sid,
        model=settings.gemini_model,
        has_api_key=has_api_key,
        trace_file=trace_file,
        status=startup_status,
    )

    turn_count = 0
    total_ok = 0
    total_fail = 0

    while True:
        try:
            out.print(Rule(style="dim cyan"))
            text = _read_user_input(employee_id)
        except (KeyboardInterrupt, EOFError):
            out.print("\n[dim]Exiting chat session.[/dim]")
            break

        if not text:
            continue
        cmd = text.lower()
        if cmd in EXIT_COMMANDS:
            out.print("[dim]Exiting chat session.[/dim]")
            break
        if cmd == "help":
            _render_help_panel(out)
            continue
        if cmd == "status":
            out.print(
                _build_dashboard_panel(
                    employee_id=employee_id,
                    session_id=sid,
                    model=settings.gemini_model,
                    has_api_key=has_api_key,
                    trace_file=trace_file,
                    status=startup_status,
                    turn_count=turn_count,
                    total_ok=total_ok,
                    total_fail=total_fail,
                    include_session_stats=True,
                    console=out,
                )
            )
            out.print()
            continue
        if cmd == "clear":
            out.clear()
            render_welcome_screen(
                out,
                employee_id=employee_id,
                session_id=sid,
                model=settings.gemini_model,
                has_api_key=has_api_key,
                trace_file=trace_file,
                status=startup_status,
            )
            continue

        _render_user_input_panel(out, employee_id, text, extra_secrets=extra_secrets)

        try:
            reply, turn_summary = _execute_turn_with_live_tools(
                out,
                responder=responder,
                session_id=sid,
                employee_id=employee_id,
                text=text,
                trace_file=trace_file,
                extra_secrets=extra_secrets,
            )
            turn_count += 1
            total_ok += turn_summary.ok_count
            total_fail += turn_summary.fail_count

            if turn_summary.tools:
                out.print(_build_tool_activity_panel(turn_summary, extra_secrets=extra_secrets, console=out))

            _render_panel_response(
                out,
                reply,
                model=turn_summary.model_name or settings.gemini_model,
                duration_ms=turn_summary.response_duration_ms,
                extra_secrets=extra_secrets,
            )
            _render_action_verification_panel(out, turn_summary, extra_secrets=extra_secrets)
            _render_warnings_panel(out, turn_summary, extra_secrets=extra_secrets)
            out.print()
        except KeyboardInterrupt:
            out.print("\n[dim]Turn interrupted. Exiting chat session.[/dim]")
            break
        except Exception as exc:
            safe_err = scrub_secrets(str(exc), extra_secrets)
            err_out.print(
                Panel(
                    Text(safe_err, style="app.error"),
                    title=f"[app.error]{_glyphs(err_out)['fail']} Error[/app.error]",
                    title_align="left",
                    border_style="red",
                    box=box.ROUNDED,
                )
            )
            err_out.print()

    out.print(f"[dim]Trace saved to: {trace_file}[/dim]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with the Veldra Incident Response Agent.")
    parser.add_argument("--user", required=True, help="Authenticated employee ID (e.g., E1071).")
    parser.add_argument("--session", default=None, help="Optional custom session ID.")
    args = parser.parse_args(argv)
    return run_chat(args.user, session_id=args.session)


if __name__ == "__main__":
    raise SystemExit(main())
