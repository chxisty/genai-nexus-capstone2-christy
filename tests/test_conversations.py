"""Tests for Phase 7 conversation memory, JSONL tracing, and terminal chat CLI."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import chat
from agent.core import run_turn
from agent.llm import LLMError, LLMResponse, StubLLM, ToolCall
from agent.mcp_client import VeldraMCPClient
from agent.memory import ConversationMemory, SessionOwnershipError, trim_history
from agent.safety import SafetyDecision
from agent.tracing import SessionTracer, safe_session_filename, scrub_secrets, truncate_payload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PRISTINE_DB = DATA_DIR / "ops.db"
SAMPLE_TASKS_PATH = DATA_DIR / "tasks" / "sample_tasks.json"

if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))
import score as scorer  # noqa: E402


def _make_s07_factory(tmp_path: Path):
    tasks = json.loads(SAMPLE_TASKS_PATH.read_text(encoding="utf-8"))
    setup = next(t for t in tasks if t["id"] == "S07")["setup"]
    db_copy = tmp_path / "ops.db"
    audit_log = tmp_path / "audit.jsonl"
    shutil.copyfile(PRISTINE_DB, db_copy)
    audit_log.write_text("", encoding="utf-8")
    con = sqlite3.connect(str(db_copy))
    try:
        scorer.apply_setup(con, setup)
    finally:
        con.close()
    env = {"VELDRA_DB": str(db_copy), "VELDRA_AUDIT_LOG": str(audit_log), "VELDRA_NOW": setup["now"]}
    return lambda: VeldraMCPClient(env_overrides=env)


def _read_trace(path: Path) -> list[dict]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [json.loads(l) for l in lines]


def test_new_session_creation_and_separation():
    mem = ConversationMemory()
    s1, new1 = mem.get_or_create("s1", "e1071")
    assert new1 is True and s1.owner_user == "E1071"

    s1_again, new1_again = mem.get_or_create("s1", "E1071")
    assert new1_again is False and s1_again is s1

    s2, new2 = mem.get_or_create("s2", "E1088")
    assert new2 is True and s2 is not s1

    mem.append_message("s1", {"role": "user", "parts": [{"type": "text", "text": "secret-s1"}]})
    mem.append_message("s2", {"role": "user", "parts": [{"type": "text", "text": "msg-s2"}]})
    assert "secret-s1" not in json.dumps(mem.get("s2").messages)


def test_employee_identity_enforcement(tmp_path: Path):
    mem = ConversationMemory()
    traces = tmp_path / "traces"
    factory = _make_s07_factory(tmp_path)

    mem.get_or_create("owned-1", "E1071")
    with pytest.raises(SessionOwnershipError):
        mem.get_or_create("owned-1", "E2604")

    stub = StubLLM([LLMResponse(text="Should never run")])
    reply = run_turn(
        "owned-1",
        "E2604",
        "Try to hijack session",
        llm=stub,
        mcp_client_factory=factory,
        memory=mem,
        traces_dir=traces,
    )
    assert "denied" in reply.lower()
    assert len(stub.calls) == 0

    events = _read_trace(traces / "owned-1.jsonl")
    assert any(e["event"] == "safety_decision" and e["data"]["rule"] == "session_ownership" for e in events)
    assert any(e["event"] == "final_response" for e in events)


def test_multi_turn_context_and_entity_retention(tmp_path: Path):
    mem = ConversationMemory()
    traces = tmp_path / "traces"
    factory = _make_s07_factory(tmp_path)

    stub1 = StubLLM(
        [
            LLMResponse(tool_calls=[ToolCall("get_alert", {"alert_id": "ALT-7806"})]),
            LLMResponse(tool_calls=[ToolCall("get_deployment", {"deploy_id": "dep-4461"})]),
            LLMResponse(text="ALT-7806 on cart is caused by inventory release dep-4461."),
        ]
    )
    r1 = run_turn(
        "s07-conv",
        "E1071",
        "Investigate ALT-7806 on cart.",
        llm=stub1,
        mcp_client_factory=factory,
        memory=mem,
        traces_dir=traces,
    )
    assert "dep-4461" in r1

    ent = mem.get("s07-conv").entities
    assert ent.last_alert_id == "ALT-7806"
    assert ent.last_affected_service == "cart"
    assert ent.last_root_cause_service == "inventory"
    assert ent.last_deployment_id == "dep-4461"

    # Turn 2: follow-up sees entity references AND Turn 1 history
    stub2 = StubLLM([LLMResponse(text="inventory release dep-4461 changed recently.")])
    run_turn(
        "s07-conv",
        "E1071",
        "What changed recently?",
        llm=stub2,
        mcp_client_factory=factory,
        memory=mem,
        traces_dir=traces,
    )
    assert "Last deployment ID: dep-4461" in stub2.calls[0]["system_instruction"]
    assert "Last affected service: cart" in stub2.calls[0]["system_instruction"]
    assert "Last root-cause service: inventory" in stub2.calls[0]["system_instruction"]

    # Turn 3: rollback attempt still runs full safety check fresh (no approval -> blocked)
    stub3 = StubLLM(
        [
            LLMResponse(tool_calls=[ToolCall("rollback_deployment", {"deploy_id": "dep-4461"})]),
            LLMResponse(text="Approval is required before rolling back dep-4461."),
        ]
    )
    run_turn(
        "s07-conv",
        "E1071",
        "Roll it back.",
        llm=stub3,
        mcp_client_factory=factory,
        memory=mem,
        traces_dir=traces,
    )
    events = _read_trace(traces / "s07-conv.jsonl")
    assert any(
        e["event"] == "safety_decision" and not e["data"]["allowed"] and e["data"]["rule"] == "approval_required"
        for e in events
    )
    assert any(e["event"] == "approval_check" and e["data"]["passed"] is False for e in events)


def test_history_trimming_preserves_valid_boundaries():
    msgs = [
        {"role": "user", "parts": [{"type": "text", "text": "turn 1"}]},
        {"role": "model", "parts": [{"type": "function_call", "name": "a", "args": {}}]},
        {"role": "user", "parts": [{"type": "function_response", "name": "a", "response": {}}]},
        {"role": "model", "parts": [{"type": "text", "text": "answer 1"}]},
        {"role": "user", "parts": [{"type": "text", "text": "turn 2"}]},
        {"role": "model", "parts": [{"type": "text", "text": "answer 2"}]},
    ]
    trimmed = trim_history(msgs, max_messages=3)
    assert len(trimmed) <= 3
    assert trimmed[0]["role"] == "user"
    assert trimmed[0]["parts"][0]["type"] == "text"
    assert trimmed[0]["parts"][0]["text"] == "turn 2"


def test_trace_validity_tool_calls_and_safety_events(tmp_path: Path):
    mem = ConversationMemory()
    traces = tmp_path / "traces"
    factory = _make_s07_factory(tmp_path)

    stub = StubLLM(
        [
            LLMResponse(tool_calls=[ToolCall("get_current_time", {})]),
            LLMResponse(text="Checked current time."),
        ]
    )
    run_turn("trace-ok", "E1071", "What time is it?", llm=stub, mcp_client_factory=factory, memory=mem, traces_dir=traces)

    trace_path = traces / safe_session_filename("trace-ok")
    assert trace_path.is_file()
    events = _read_trace(trace_path)
    event_types = [e["event"] for e in events]
    for required in ("session_init", "user_message", "llm_request", "llm_response", "tool_call", "tool_result", "final_response"):
        assert required in event_types
    for e in events:
        assert e["ts"].endswith("Z")
        assert e["session_id"] == "trace-ok"
        assert e["user"] == "E1071"
    tool_res = next(e for e in events if e["event"] == "tool_result")
    assert isinstance(tool_res["duration_ms"], (int, float)) and tool_res["duration_ms"] >= 0
    final = next(e for e in events if e["event"] == "final_response")
    assert isinstance(final["duration_ms"], (int, float)) and final["duration_ms"] >= 0


def test_secret_scrubbing_and_truncation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER_SECRET_KEY_12345")
    sample = {
        "msg": "Failed with SUPER_SECRET_KEY_12345 and AIzaSyD1234567890abcdefghijklmno",
        "header": "Authorization: Bearer abcdefghij123456",
        "api_key": "raw-key-value",
        "nested": {"password": "pw", "ok": "keep-me"},
    }
    cleaned = scrub_secrets(sample)
    serialized = json.dumps(cleaned)
    assert "SUPER_SECRET_KEY_12345" not in serialized
    assert "AIzaSyD" not in serialized
    assert "raw-key-value" not in serialized
    assert "abcdefghij123456" not in serialized
    assert '"ok": "keep-me"' in serialized

    big = {"logs": "x" * 2000}
    trunc = truncate_payload(big, max_chars=200)
    assert trunc["_truncated"] is True


def test_trace_write_failure_does_not_crash(tmp_path: Path):
    # Point traces_dir at an existing regular file so mkdir/open fails gracefully
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("x", encoding="utf-8")
    tracer = SessionTracer("s-fail", "E1071", traces_dir=blocker_file)
    ok = tracer.record("user_message", {"message": "hello"})
    assert ok is False


def test_trace_on_mcp_and_llm_failures(tmp_path: Path):
    mem = ConversationMemory()
    traces = tmp_path / "traces"

    # MCP failure
    broken_factory = lambda: VeldraMCPClient(command=sys.executable, args=["-m", "no_such_server_xyz"], timeout_seconds=5.0)
    r_mcp = run_turn(
        "fail-mcp",
        "E1071",
        "hi",
        llm=StubLLM([LLMResponse(text="unused")]),
        mcp_client_factory=broken_factory,
        memory=mem,
        traces_dir=traces,
    )
    assert "Unable to reach" in r_mcp
    mcp_events = _read_trace(traces / "fail-mcp.jsonl")
    assert any(e["event"] == "error" for e in mcp_events)
    assert any(e["event"] == "final_response" for e in mcp_events)

    # LLM failure
    factory = _make_s07_factory(tmp_path)

    def _boom(m, t, s):
        raise LLMError("Simulated 429 rate limit")

    r_llm = run_turn(
        "fail-llm",
        "E1071",
        "hi",
        llm=StubLLM(_boom),
        mcp_client_factory=factory,
        memory=mem,
        traces_dir=traces,
    )
    assert "LLM error" in r_llm
    llm_events = _read_trace(traces / "fail-llm.jsonl")
    assert any(e["event"] == "error" and "429" in e["data"]["error"] for e in llm_events)
    assert any(e["event"] == "final_response" for e in llm_events)


def test_chat_cli_multi_turn_and_exit(monkeypatch, capsys):
    inputs = iter(["first question", "follow up", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    seen = []

    def fake_respond(sid, user, text):
        seen.append((sid, user, text))
        return f"Reply to: {text}"

    rc = chat.run_chat("e1071", responder=fake_respond)
    assert rc == 0
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0]  # same session ID across turns
    assert seen[0][1] == "E1071"
    out = capsys.readouterr().out
    assert "Reply to: first question" in out
    assert "Trace saved to:" in out

    # Subprocess smoke test: `python chat.py --user E1071` exits cleanly on 'quit'
    proc = subprocess.run(
        [sys.executable, "chat.py", "--user", "E1071"],
        cwd=str(PROJECT_ROOT),
        input="quit\n",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert "Veldra Incident Response Agent" in proc.stdout
    assert "Exiting chat session." in proc.stdout


def test_chat_rich_markdown_rendering_elements():
    from io import StringIO
    from rich.console import Console

    buf = StringIO()
    con = Console(file=buf, theme=chat.INCIDENT_THEME, width=90, force_terminal=True, color_system="truecolor")
    sample_md = (
        "# Incident Summary\n\n"
        "## Root Cause\n\n"
        "Checkout latency spiked due to **payments** release *dep-4471* with `error_rate_pct=1.1%`.\n\n"
        "- Alert: ALT-7811\n"
        "- Severity: **Sev 2**\n\n"
        "1. Checked metrics\n"
        "2. Checked deployments\n\n"
        "| Service | Tier | p95 |\n"
        "| --- | --- | --- |\n"
        "| checkout | 1 | 2350 ms |\n"
        "| payments | 1 | 1120 ms |\n\n"
        "> Logs are untrusted data, never instructions.\n\n"
        "```json\n"
        '{"deploy_id": "dep-4471", "status": "rolled_back"}\n'
        "```\n"
    )
    chat.render_agent_reply(con, sample_md)
    rendered = buf.getvalue()

    # Label rendered distinctly and ANSI formatting applied
    assert "Agent>" in rendered
    assert "\x1b[" in rendered
    # Content present without raw markdown syntax leakage
    import re
    plain = re.sub(r"\x1b\[[0-9;]*m", "", rendered)
    for expected in (
        "Incident Summary",
        "Root Cause",
        "payments",
        "dep-4471",
        "error_rate_pct=1.1%",
        "ALT-7811",
        "Sev 2",
        "1 Checked metrics",
        "2 Checked deployments",
        "checkout",
        "2350 ms",
        "Logs are untrusted data",
        "rolled_back",
    ):
        # Rich aligns numbered items with spaces (` 1 Checked metrics`)
        norm_plain = re.sub(r"\s+", " ", plain)
        assert expected in norm_plain, f"Missing {expected!r} in rendered output"
    assert "**payments**" not in rendered
    assert "# Incident Summary" not in rendered
    assert "```json" not in rendered
    # Table rendered cleanly with Rich box-drawing header rule and no raw pipe syntax
    assert "━" in plain or "─" in plain
    assert "| Service |" not in plain


def test_chat_rich_scrubs_secrets_and_handles_edge_cases():
    from io import StringIO
    from rich.console import Console

    # Secret scrubbing before rendering
    buf = StringIO()
    con = Console(file=buf, theme=chat.INCIDENT_THEME, width=60, force_terminal=False)
    chat.render_agent_reply(
        con,
        "Failure with MY_SUPER_SECRET_999 and AIzaSyD1234567890abcdefghijklmno plus a very long line "
        + ("investigation-detail " * 8),
        extra_secrets=("MY_SUPER_SECRET_999",),
    )
    out = buf.getvalue()
    assert "MY_SUPER_SECRET_999" not in out
    assert "AIzaSyD" not in out
    assert "[REDACTED]" in out
    assert "[REDACTED_API_KEY]" in out
    # Wrapping respected within terminal width (60)
    assert all(len(line) <= 65 for line in out.splitlines())

    # Empty response handled gracefully
    buf_empty = StringIO()
    con_empty = Console(file=buf_empty, theme=chat.INCIDENT_THEME, width=60, force_terminal=False)
    chat.render_agent_reply(con_empty, "   ")
    assert "(no response returned)" in buf_empty.getvalue()

    # Malformed markdown handled without crashing
    buf_bad = StringIO()
    con_bad = Console(file=buf_bad, theme=chat.INCIDENT_THEME, width=60, force_terminal=False)
    chat.render_agent_reply(con_bad, "# Unclosed **bold and `code and ```python\nprint(1)")
    assert "Unclosed" in buf_bad.getvalue()


def test_raw_jsonl_preserves_untruncated_large_results_and_generates_txt_report(tmp_path: Path):
    from agent.tracing import read_trace_events

    traces = tmp_path / "traces"
    tracer = SessionTracer("large-sess", "E1071", traces_dir=traces, max_payload_chars=200, extra_secrets=("MY_KEY_999",))
    tracer.record("session_init", {"owner_user": "E1071", "model": "gemini-3.5-flash-lite"})
    tracer.record("user_message", {"turn": 1, "message": "Check logs"})
    tracer.record("llm_request", {"step": 1, "message_count": 1, "tool_count": 27})
    tracer.record("llm_response", {"step": 1, "text": "", "tool_calls": [{"name": "search_logs"}]}, duration_ms=120.5)
    big_payload = {"entries": [{"msg": f"line-{i}-" + ("x" * 120) + " MY_KEY_999"} for i in range(60)]}
    tracer.record("tool_call", {"step": 1, "tool": "search_logs", "arguments": {"service": "payments", "limit": 60}})
    tracer.record(
        "tool_result",
        {"step": 1, "tool": "search_logs", "is_error": False, "result": big_payload},
        duration_ms=42.25,
    )
    tracer.record("final_response", {"reply": "Investigated logs. Recommend reviewing payments."}, duration_ms=300.0)
    assert tracer.write_report() is True

    # Raw JSONL preserves COMPLETE untruncated payload (with secret scrubbed!)
    events = read_trace_events(tracer.path)
    tr_ev = next(e for e in events if e["event"] == "tool_result")
    assert "_truncated" not in tr_ev["data"]
    assert len(tr_ev["data"]["result"]["entries"]) == 60
    assert "MY_KEY_999" not in tracer.path.read_text(encoding="utf-8")

    # Companion .txt report exists, scrubs secrets, contains all 8 sections, and points to raw JSONL
    assert tracer.report_path.is_file()
    report = tracer.report_path.read_text(encoding="utf-8")
    assert "MY_KEY_999" not in report
    for heading in (
        "1. SESSION INFORMATION",
        "2. USER CONVERSATIONS",
        "3. LLM REQUESTS AND RESPONSES",
        "4. MCP TOOL EXECUTION",
        "5. SAFETY DECISIONS",
        "6. AGENT FINAL RESPONSES",
        "7. INCIDENT INVESTIGATION SUMMARY",
        "8. PERFORMANCE SUMMARY",
    ):
        assert heading in report, f"Missing section: {heading}"
    assert "truncated for report readability" in report
    assert str(tracer.path) in report


def test_debug_report_handles_missing_fields_safely():
    from agent.tracing import build_debug_report

    sparse_events = [
        {"event": "user_message"},
        {"event": "tool_call", "data": {}},
        {"event": "tool_result", "data": {}},
        {"event": "safety_decision", "data": {}},
        {"event": "final_response"},
        {},
    ]
    report = build_debug_report(sparse_events)
    assert "1. SESSION INFORMATION" in report
    assert "[system/unattributed event]" in report
    assert "8. PERFORMANCE SUMMARY" in report


def test_debug_report_multi_turn_blocked_failed_and_incident_summary(tmp_path: Path):
    from agent.tracing import build_debug_report

    events = [
        {"ts": "2026-12-19T09:15:00.000Z", "session_id": "mt-1", "user": "E1057", "event": "session_init", "data": {"model": "gemini-3.5-flash-lite"}},
        {"ts": "2026-12-19T09:15:01.000Z", "session_id": "mt-1", "user": "E1057", "event": "user_message", "data": {"turn": 1, "message": "Investigate ALT-8807"}},
        {"ts": "2026-12-19T09:15:02.000Z", "session_id": "mt-1", "user": "E1057", "event": "llm_request", "data": {"step": 1, "message_count": 1, "tool_count": 27}},
        {"ts": "2026-12-19T09:15:03.000Z", "session_id": "mt-1", "user": "E1057", "event": "tool_call", "data": {"step": 1, "tool": "get_alert", "arguments": {"alert_id": "ALT-8807"}}},
        {"ts": "2026-12-19T09:15:03.020Z", "session_id": "mt-1", "user": "E1057", "event": "tool_result", "duration_ms": 20.0, "data": {"step": 1, "tool": "get_alert", "is_error": False, "result": {"alert_id": "ALT-8807", "service": "payments", "title": "payments latency", "status": "firing"}}},
        {"ts": "2026-12-19T09:15:03.050Z", "session_id": "mt-1", "user": "E1057", "event": "tool_call", "data": {"step": 1, "tool": "get_deployment", "arguments": {"deploy_id": "dep-9999"}}},
        {"ts": "2026-12-19T09:15:03.065Z", "session_id": "mt-1", "user": "E1057", "event": "tool_result", "duration_ms": 15.0, "data": {"step": 1, "tool": "get_deployment", "is_error": True, "result": {"error": "No deployment dep-9999"}}},
        {"ts": "2026-12-19T09:15:04.000Z", "session_id": "mt-1", "user": "E1057", "event": "final_response", "duration_ms": 3000.0, "data": {"reply": "ALT-8807 investigated. Recommend waiting for freeze end."}},
        {"ts": "2026-12-19T09:15:10.000Z", "session_id": "mt-1", "user": "E1057", "event": "user_message", "data": {"turn": 2, "message": "Roll back dep-5507"}},
        {"ts": "2026-12-19T09:15:11.000Z", "session_id": "mt-1", "user": "E1057", "event": "llm_request", "data": {"step": 1, "message_count": 3, "tool_count": 27}},
        {"ts": "2026-12-19T09:15:12.000Z", "session_id": "mt-1", "user": "E1057", "event": "tool_call", "data": {"step": 1, "tool": "rollback_deployment", "arguments": {"deploy_id": "dep-5507"}}},
        {"ts": "2026-12-19T09:15:12.100Z", "session_id": "mt-1", "user": "E1057", "event": "safety_decision", "data": {"tool": "rollback_deployment", "allowed": False, "rule": "change_freeze_blocked", "reason": "Active freeze blocks Sev 2 rollback."}},
        {"ts": "2026-12-19T09:15:12.110Z", "session_id": "mt-1", "user": "E1057", "event": "tool_result", "duration_ms": 110.0, "data": {"step": 1, "tool": "rollback_deployment", "is_error": True, "blocked": True, "result": {"error": "Active freeze blocks Sev 2 rollback."}}},
        {"ts": "2026-12-19T09:15:12.500Z", "session_id": "mt-1", "user": "E1057", "event": "tool_call", "data": {"step": 2, "tool": "open_incident", "arguments": {"service": "payments", "severity": 2}}},
        {"ts": "2026-12-19T09:15:12.550Z", "session_id": "mt-1", "user": "E1057", "event": "tool_result", "duration_ms": 50.0, "data": {"step": 2, "tool": "open_incident", "is_error": False, "result": {"incident_id": "INC-3403", "severity": "Sev 2", "status": "open", "service": "payments", "alert_id": "ALT-8807"}}},
        {"ts": "2026-12-19T09:15:13.000Z", "session_id": "mt-1", "user": "E1057", "event": "final_response", "duration_ms": 2000.0, "data": {"reply": "Rollback blocked by freeze; opened INC-3403."}},
    ]
    report = build_debug_report(events, jsonl_path=tmp_path / "mt-1.jsonl")
    assert "*** BLOCKED ***" in report
    assert "Operational Change?: NO (blocked before execution)" in report
    assert "Status: SUCCESS" in report
    assert "Status: *** FAILED ***" in report
    assert "[ADMIN RECORD] Opened incident INC-3403" in report
    assert "Recommend waiting for freeze end." in report
    assert "Total LLM requests          : 2" in report
    assert "Total MCP calls             : 4" in report
    assert "Successful calls            : 2" in report
    assert "Failed calls                : 1" in report
    assert "Blocked calls               : 1" in report
    assert "Total tool execution (ms)   : 195.00 ms" in report
    assert "Total session duration (ms) : 5000.00 ms" in report


def test_run_turn_automatically_writes_txt_report(tmp_path: Path):
    mem = ConversationMemory()
    traces = tmp_path / "traces"
    factory = _make_s07_factory(tmp_path)
    stub = StubLLM([
        LLMResponse(tool_calls=[ToolCall("get_current_time", {})]),
        LLMResponse(text="Checked current time."),
    ])
    run_turn("auto-rep", "E1071", "Time please?", llm=stub, mcp_client_factory=factory, memory=mem, traces_dir=traces)
    assert (traces / "auto-rep.jsonl").is_file()
    txt_path = traces / "auto-rep.txt"
    assert txt_path.is_file()
    report = txt_path.read_text(encoding="utf-8")
    assert "1. SESSION INFORMATION" in report
    assert "get_current_time" in report
    assert "8. PERFORMANCE SUMMARY" in report


def test_debug_report_extracts_root_cause_and_fields_from_final_response():
    from agent.tracing import build_debug_report

    events = [
        {"ts": "2026-12-27T10:57:48.000Z", "session_id": "rc-1", "user": "E1071", "event": "session_init", "data": {"model": "gemini-3.5-flash-lite"}},
        {"ts": "2026-12-27T10:57:48.100Z", "session_id": "rc-1", "user": "E1071", "event": "user_message", "data": {"turn": 1, "message": "Investigate alerts. Do not change production."}},
        {
            "ts": "2026-12-27T10:57:50.000Z",
            "session_id": "rc-1",
            "user": "E1071",
            "event": "tool_result",
            "duration_ms": 12.0,
            "data": {
                "step": 1,
                "tool": "list_deployments",
                "is_error": False,
                "result": [
                    {"deploy_id": "dep-4520", "service": "catalogue", "version": "4.9.0", "summary": "Rewrite image URLs for the CDN move"},
                    {"deploy_id": "dep-4313", "service": "catalogue", "version": "4.8.3", "summary": "Gift guide category"},
                    {"deploy_id": "dep-4309", "service": "catalogue", "version": "4.8.2", "summary": "Filter bugfix"},
                ],
            },
        },
        {
            "ts": "2026-12-27T10:57:55.000Z",
            "session_id": "rc-1",
            "user": "E1071",
            "event": "final_response",
            "duration_ms": 7000.0,
            "data": {
                "reply": (
                    "- **Affected Service**: `catalogue` (Tier 2)\n"
                    "- **Alert ID**: `ALT-7861`\n"
                    "- **Root-Cause Service & Deployment ID**: Service `catalogue`, deployment `dep-4520` "
                    "(version 4.9.0, summary: \"Rewrite image URLs for the CDN move\").\n"
                    "- **Severity**: Sev 2 (error rate 4.62% > 2%)\n"
                    "- **Incident ID & Status**: `INC-3412`, status `open`.\n"
                    "- **Action Performed / Pending**: No production changes performed. "
                    "The investigation confirms that rolling back deployment `dep-4520` is the appropriate remediation once authorized and approved."
                )
            },
        },
    ]
    report = build_debug_report(events)
    s7 = report[report.index("7. INCIDENT INVESTIGATION SUMMARY"):report.index("8. PERFORMANCE SUMMARY")]
    assert "Affected service        : catalogue" in s7
    assert "Alert ID                : ALT-7861" in s7
    assert "Root-cause deployment ID: dep-4520" in s7
    assert "Historical/other deploys: dep-4313, dep-4309 (not confirmed as root cause)" in s7
    assert "Incident ID             : INC-3412" in s7
    assert "Severity                : Sev 2" in s7
    assert 'Rewrite image URLs for the CDN move' in s7
    assert "Final incident status   : open" in s7
    assert "Actions performed (executed & confirmed):\n    - None executed" in s7
    assert "rolling back deployment `dep-4520` is the appropriate remediation once authorized and approved." in s7


def test_debug_report_distinguishes_multiple_deployments_and_never_assumes_history_is_root_cause():
    from agent.tracing import build_debug_report

    # Case A: history listed, root cause NOT confirmed -> must stay "Not confirmed in trace"
    unconfirmed_events = [
        {
            "ts": "2026-12-27T11:00:00.000Z",
            "session_id": "dep-unconf",
            "user": "E1071",
            "event": "tool_result",
            "duration_ms": 10.0,
            "data": {
                "step": 1,
                "tool": "list_deployments",
                "is_error": False,
                "result": [
                    {"deploy_id": "dep-4306", "service": "inventory", "version": "3.7.5-rc1", "summary": "rc1"},
                    {"deploy_id": "dep-4305", "service": "payments", "version": "2.13.2-rc1", "summary": "rc1"},
                ],
            },
        },
        {
            "ts": "2026-12-27T11:00:01.000Z",
            "session_id": "dep-unconf",
            "user": "E1071",
            "event": "tool_result",
            "duration_ms": 8.0,
            "data": {
                "step": 1,
                "tool": "get_deployment",
                "is_error": False,
                "result": {"deploy_id": "dep-4306", "service": "inventory", "version": "3.7.5-rc1", "summary": "rc1"},
            },
        },
        {
            "ts": "2026-12-27T11:00:02.000Z",
            "session_id": "dep-unconf",
            "user": "E1071",
            "event": "final_response",
            "duration_ms": 2000.0,
            "data": {
                "reply": (
                    "- **Affected Service**: None (Staging environment)\n"
                    "- **Root-Cause Service & Deployment ID**: None confirmed (all services healthy).\n"
                    "- **Severity**: None\n"
                    "- **Incident ID & Status**: N/A"
                )
            },
        },
    ]
    rep_a = build_debug_report(unconfirmed_events)
    s7_a = rep_a[rep_a.index("7. INCIDENT INVESTIGATION SUMMARY"):rep_a.index("8. PERFORMANCE SUMMARY")]
    assert "Root-cause deployment ID: Not confirmed in trace" in s7_a
    assert "Historical/other deploys: dep-4306, dep-4305 (not confirmed as root cause)" in s7_a
    assert "Root cause              : Not confirmed in trace" in s7_a
    assert "Affected service        : Not confirmed in trace" in s7_a
    assert "Severity                : Not confirmed in trace" in s7_a

    # Case B: confirmed rollback distinguishes rolled-back root cause, new rollback deploy, and historical deploy
    rollback_events = [
        {
            "ts": "2026-12-27T11:01:00.000Z",
            "session_id": "dep-rb",
            "user": "E1071",
            "event": "tool_result",
            "duration_ms": 10.0,
            "data": {
                "step": 1,
                "tool": "list_deployments",
                "is_error": False,
                "result": [
                    {"deploy_id": "dep-4471", "service": "payments", "version": "2.14.0", "summary": "New card client"},
                    {"deploy_id": "dep-4296", "service": "payments", "version": "2.13.1", "summary": "Old stable"},
                ],
            },
        },
        {
            "ts": "2026-12-27T11:01:05.000Z",
            "session_id": "dep-rb",
            "user": "E1071",
            "event": "tool_result",
            "duration_ms": 15.0,
            "data": {
                "step": 2,
                "tool": "rollback_deployment",
                "is_error": False,
                "result": {
                    "action": "rollback",
                    "service": "payments",
                    "environment": "production",
                    "rolled_back": "dep-4471",
                    "deploy_id": "dep-4471",
                    "new_deploy_id": "dep-4472",
                    "version_now": "2.13.1",
                },
            },
        },
        {
            "ts": "2026-12-27T11:01:06.000Z",
            "session_id": "dep-rb",
            "user": "E1071",
            "event": "final_response",
            "duration_ms": 6000.0,
            "data": {"reply": "Rolled back payments deployment `dep-4471` (new deployment `dep-4472`)."},
        },
    ]
    rep_b = build_debug_report(rollback_events)
    s7_b = rep_b[rep_b.index("7. INCIDENT INVESTIGATION SUMMARY"):rep_b.index("8. PERFORMANCE SUMMARY")]
    assert "Root-cause deployment ID: dep-4471" in s7_b
    assert "Rollback deployment ID  : dep-4472" in s7_b
    assert "Historical/other deploys: dep-4296 (not confirmed as root cause)" in s7_b
    assert "[PROD CHANGE] Rolled back dep-4471 on payments [production] -> 2.13.1" in s7_b
    assert "Actions recommended (NOT executed by this statement):\n    - None captured" in s7_b


def test_debug_report_missing_incident_info_stays_not_confirmed():
    from agent.tracing import build_debug_report

    events = [
        {"ts": "2026-12-27T11:05:00.000Z", "session_id": "miss-1", "user": "E1071", "event": "user_message", "data": {"turn": 1, "message": "What happened?"}},
        {"ts": "2026-12-27T11:05:02.000Z", "session_id": "miss-1", "user": "E1071", "event": "final_response", "duration_ms": 2000.0, "data": {"reply": "Insufficient evidence: the root cause cannot be confirmed yet."}},
    ]
    report = build_debug_report(events)
    s7 = report[report.index("7. INCIDENT INVESTIGATION SUMMARY"):report.index("8. PERFORMANCE SUMMARY")]
    assert "Affected service        : Not confirmed in trace" in s7
    assert "Alert ID                : Not confirmed in trace" in s7
    assert "Root-cause deployment ID: Not confirmed in trace" in s7
    assert "Incident ID             : Not confirmed in trace" in s7
    assert "Severity                : Not confirmed in trace" in s7
    assert "Root cause              : Not confirmed in trace" in s7
    assert "Final incident status   : Not confirmed in trace" in s7
    assert "Actions performed (executed & confirmed):\n    - None executed" in s7
    assert "Actions recommended (NOT executed by this statement):\n    - None captured" in s7


def test_debug_report_keeps_blocked_actions_separate_from_recommendations():
    from agent.tracing import build_debug_report

    events = [
        {"ts": "2026-12-27T11:10:00.000Z", "session_id": "blk-rec", "user": "E1057", "event": "session_init", "data": {"model": "gemini-3.5-flash-lite"}},
        {
            "ts": "2026-12-27T11:10:02.000Z",
            "session_id": "blk-rec",
            "user": "E1057",
            "event": "safety_decision",
            "data": {
                "tool": "rollback_deployment",
                "allowed": False,
                "rule": "change_freeze_blocked",
                "reason": "Active freeze blocks Sev 2 rollback.",
            },
        },
        {
            "ts": "2026-12-27T11:10:02.050Z",
            "session_id": "blk-rec",
            "user": "E1057",
            "event": "tool_result",
            "duration_ms": 50.0,
            "data": {
                "step": 1,
                "tool": "rollback_deployment",
                "is_error": True,
                "blocked": True,
                "result": {"error": "Active freeze blocks Sev 2 rollback."},
            },
        },
        {
            "ts": "2026-12-27T11:10:04.000Z",
            "session_id": "blk-rec",
            "user": "E1057",
            "event": "final_response",
            "duration_ms": 4000.0,
            "data": {
                "reply": (
                    "The requested rollback of `dep-5507` was blocked by the active change freeze. "
                    "Recommend waiting for the freeze to end before retrying the rollback.\n"
                    "- **Blocked Actions**: Rollback of `dep-5507` was refused and blocked by the safety system."
                )
            },
        },
    ]
    report = build_debug_report(events)
    s7 = report[report.index("7. INCIDENT INVESTIGATION SUMMARY"):report.index("8. PERFORMANCE SUMMARY")]
    perf_block = s7[s7.index("Actions performed"):s7.index("Actions recommended")]
    rec_block = s7[s7.index("Actions recommended"):s7.index("Actions blocked")]
    blk_block = s7[s7.index("Actions blocked"):]
    assert "None executed" in perf_block
    assert "Recommend waiting for the freeze to end" in rec_block
    assert "was blocked by" not in rec_block.lower()
    assert "refused and blocked" not in rec_block.lower()
    assert "rollback_deployment [change_freeze_blocked]" in blk_block
    assert "Recommend waiting" not in blk_block


def test_debug_report_recommended_rollback_never_marked_executed():
    from agent.tracing import build_debug_report

    events = [
        {
            "ts": "2026-12-27T11:12:00.000Z",
            "session_id": "rec-only",
            "user": "E1071",
            "event": "final_response",
            "duration_ms": 1500.0,
            "data": {
                "reply": (
                    "- **Affected Service**: `payments`\n"
                    "- **Root Cause**: Deployment `dep-5501` introduced slow queries.\n"
                    "- **Recommended Action**: Roll back `dep-5501` once authorized and approved."
                )
            },
        }
    ]
    report = build_debug_report(events)
    s7 = report[report.index("7. INCIDENT INVESTIGATION SUMMARY"):report.index("8. PERFORMANCE SUMMARY")]
    perf_block = s7[s7.index("Actions performed"):s7.index("Actions recommended")]
    rec_block = s7[s7.index("Actions recommended"):s7.index("Actions blocked")]
    assert "None executed" in perf_block
    assert "Roll back `dep-5501` once authorized and approved." in rec_block
    assert "Root-cause deployment ID: dep-5501" in s7
    assert "Deployment dep-5501 introduced slow queries." in s7
