"""Structured JSONL tracing and human-readable debug reports with secret scrubbing.

Raw JSONL traces preserve complete, untruncated (secret-scrubbed) tool arguments and
results. Alongside each `<session_id>.jsonl`, a readable `<session_id>.txt` debug
report is generated automatically at the end of every turn/session.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from agent.config import DEFAULT_MAX_TRACE_PAYLOAD_CHARS, PROJECT_ROOT
from agent.safety import SafetyDecision

logger = logging.getLogger(__name__)

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([A-Za-z0-9\-_]{8,})"),
    re.compile(r"(?i)(bearer\s+)([A-Za-z0-9\-_\.=]{8,})"),
]
_TRUNC_TOOL_RE = re.compile(r'"tool"\s*:\s*"([^"]+)"')
_TRUNC_IS_ERROR_RE = re.compile(r'"is_error"\s*:\s*(true|false)', re.I)
_TRUNC_BLOCKED_RE = re.compile(r'"blocked"\s*:\s*(true|false)', re.I)
_DESTRUCTIVE_TOOLS = frozenset({"rollback_deployment", "restart_service", "scale_service"})
_ADMIN_WRITE_TOOLS = frozenset({"open_incident", "update_incident", "add_incident_note", "page", "request_approval"})
_RECOMMENDATION_LINE_RE = re.compile(
    r"(?i)\b(recommend(?:ed|ation)?|waiting\s+for|pending\s+approval|proposed|wait\s+for\s+the\s+freeze|should\s+be\s+(?:rolled\s+back|restarted|scaled|paged)|next\s+step)\b"
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def safe_session_filename(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(session_id or "unknown")).strip("._")
    return f"{cleaned or 'session'}.jsonl"


def scrub_secrets(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact API keys and credential patterns from trace payloads."""
    if isinstance(value, str):
        text = value
        for secret in extra_secrets:
            if secret and len(secret) >= 4 and secret in text:
                text = text.replace(secret, "[REDACTED]")
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if env_key and env_key in text:
            text = text.replace(env_key, "[REDACTED]")
        text = _SECRET_PATTERNS[0].sub("[REDACTED_API_KEY]", text)
        text = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]", text)
        text = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", text)
        return text
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if any(tok in key_str.lower() for tok in ("api_key", "secret", "password", "token")):
                out[key_str] = "[REDACTED]"
            else:
                out[key_str] = scrub_secrets(v, extra_secrets)
        return out
    if isinstance(value, (list, tuple)):
        return [scrub_secrets(item, extra_secrets) for item in value]
    return value


def truncate_payload(value: Any, max_chars: int = DEFAULT_MAX_TRACE_PAYLOAD_CHARS) -> Any:
    """Bound payload size for display previews while keeping valid JSON structure."""
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return value[:max_chars] + f"... [truncated {len(value) - max_chars} chars]"
    try:
        serialized = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return truncate_payload(str(value), max_chars)
    if len(serialized) <= max_chars:
        return value
    if isinstance(value, dict):
        return {
            "_truncated": True,
            "original_chars": len(serialized),
            "preview": serialized[:max_chars] + "...",
        }
    if isinstance(value, list):
        return {
            "_truncated": True,
            "item_count": len(value),
            "original_chars": len(serialized),
            "preview": serialized[:max_chars] + "...",
        }
    return serialized[:max_chars] + "..."


def _indent_block(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in (text.splitlines() or [""]))


def _format_json_for_report(
    value: Any,
    *,
    max_chars: int = 1200,
    jsonl_path: Path | None = None,
) -> str:
    """Pretty-format a JSON value for the .txt report without losing raw trace reference."""
    try:
        pretty = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    except Exception:
        pretty = str(value)
    if len(pretty) <= max_chars:
        return pretty
    raw_ref = str(jsonl_path) if jsonl_path else "the raw .jsonl trace file"
    return (
        pretty[:max_chars]
        + f"\n... [truncated for report readability; full payload ({len(pretty)} chars) preserved in {raw_ref}]"
    )


def _extract_result_fields(data: dict[str, Any]) -> tuple[str | None, bool, bool, Any]:
    """Read tool result metadata from normal or legacy `_truncated` JSONL events."""
    if data.get("tool"):
        return (
            str(data["tool"]),
            bool(data.get("is_error", False)),
            bool(data.get("blocked", False)),
            data.get("result"),
        )
    if data.get("_truncated") and isinstance(data.get("preview"), str):
        preview = data["preview"]
        m_tool = _TRUNC_TOOL_RE.search(preview)
        if not m_tool:
            return None, False, False, data
        m_err = _TRUNC_IS_ERROR_RE.search(preview)
        m_blk = _TRUNC_BLOCKED_RE.search(preview)
        return (
            m_tool.group(1),
            bool(m_err and m_err.group(1).lower() == "true"),
            bool(m_blk and m_blk.group(1).lower() == "true"),
            data,
        )
    return None, False, False, data.get("result")


def _parse_iso_ts(ts: str | None) -> dt.datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _extract_recommendations(replies: list[str]) -> list[str]:
    recs: list[str] = []
    seen: set[str] = set()
    for reply in replies:
        for raw_line in reply.splitlines():
            line = raw_line.strip().lstrip("-*• ").strip()
            if not line or len(line) < 12:
                continue
            if _RECOMMENDATION_LINE_RE.search(line) and line not in seen:
                seen.add(line)
                recs.append(line[:240])
                if len(recs) >= 6:
                    return recs
    return recs


def build_debug_report(
    events: list[dict[str, Any]],
    *,
    jsonl_path: Path | None = None,
    max_result_preview_chars: int = 1200,
    extra_secrets: tuple[str, ...] = (),
) -> str:
    """Build a structured 8-section human-readable debug report from raw JSONL events."""
    events = [e for e in events if isinstance(e, dict)]

    # Session metadata
    session_id = next((str(e.get("session_id")) for e in events if e.get("session_id")), "unknown")
    user_id = next((str(e.get("user")) for e in events if e.get("user")), "unknown")
    init_ev = next((e for e in events if e.get("event") == "session_init"), None)
    model = (init_ev.get("data") or {}).get("model", "unknown") if init_ev and isinstance(init_ev.get("data"), dict) else "unknown"
    timestamps = [e.get("ts") for e in events if isinstance(e.get("ts"), str)]
    started_at = timestamps[0] if timestamps else "unknown"
    ended_at = timestamps[-1] if timestamps else "unknown"

    user_msgs: list[dict[str, Any]] = []
    llm_entries: list[dict[str, Any]] = []
    tool_records: list[dict[str, Any]] = []
    pending_tools: dict[str, list[dict[str, Any]]] = {}
    safety_events: list[dict[str, Any]] = []
    final_responses: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    # Incident summary accumulators (derived strictly from actual trace events)
    alert_ids: list[str] = []
    incident_ids: list[str] = []
    deploy_ids: list[str] = []
    affected_services: list[str] = []
    root_cause_parts: list[str] = []
    evidence_items: list[str] = []
    actions_performed: list[str] = []
    actions_blocked: list[str] = []
    succeeded_service_changes: set[str] = set()
    severity_val: str | None = None
    final_incident_status: str | None = None

    def _add_unique(bucket: list[str], value: Any) -> None:
        if value is None:
            return
        text = str(value).strip()
        if text and text not in bucket:
            bucket.append(text)

    for ev in events:
        kind = ev.get("event")
        ts = ev.get("ts") or "unknown"
        dur = ev.get("duration_ms")
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}

        if kind == "user_message":
            user_msgs.append({"ts": ts, "user": ev.get("user") or user_id, "turn": data.get("turn"), "message": data.get("message", "")})

        elif kind in ("llm_request", "llm_response"):
            llm_entries.append({"event": kind, "ts": ts, "duration_ms": dur, "data": data})

        elif kind == "tool_call":
            raw_name = data.get("tool")
            tool_name = str(raw_name) if raw_name else "[system/unattributed event]"
            rec = {
                "step": data.get("step"),
                "tool": tool_name,
                "arguments": data.get("arguments") if isinstance(data.get("arguments"), dict) else {},
                "ts": ts,
                "duration_ms": None,
                "status": "FAILED",
                "blocked": False,
                "result": "(no matching tool_result event recorded)",
            }
            tool_records.append(rec)
            pending_tools.setdefault(tool_name, []).append(rec)

        elif kind == "tool_result":
            name, is_err, is_blocked, res_val = _extract_result_fields(data)
            tool_name = name or "[system/unattributed event]"
            queue = pending_tools.get(tool_name) or []
            if queue:
                rec = queue.pop(0)
                if not queue:
                    pending_tools.pop(tool_name, None)
            else:
                rec = {
                    "step": data.get("step"),
                    "tool": tool_name,
                    "arguments": {},
                    "ts": ts,
                    "duration_ms": None,
                    "status": "SUCCESS",
                    "blocked": False,
                    "result": None,
                }
                tool_records.append(rec)

            rec["ts"] = ts
            rec["duration_ms"] = dur
            rec["blocked"] = is_blocked
            rec["result"] = res_val
            if is_blocked:
                rec["status"] = "BLOCKED"
            elif is_err:
                rec["status"] = "FAILED"
            else:
                rec["status"] = "SUCCESS"

            # Extract factual incident evidence strictly from successful tool results.
            if rec["status"] == "SUCCESS" and isinstance(res_val, dict):
                if tool_name == "get_alert":
                    _add_unique(alert_ids, res_val.get("alert_id"))
                    _add_unique(affected_services, res_val.get("service"))
                    _add_unique(evidence_items, f"Alert {res_val.get('alert_id')}: {res_val.get('title')} (status={res_val.get('status')})")
                    for inc in res_val.get("incidents") or []:
                        if isinstance(inc, dict):
                            _add_unique(incident_ids, inc.get("incident_id"))

                elif tool_name == "query_metrics":
                    summ = res_val.get("summary") or {}
                    if isinstance(summ, dict) and "avg_last_5_minutes" in summ:
                        _add_unique(
                            evidence_items,
                            f"Metric {res_val.get('service')}.{res_val.get('metric')}: "
                            f"avg_last_5m={summ.get('avg_last_5_minutes')}, 24h_baseline={summ.get('avg_same_window_24h_earlier')}",
                        )

                elif tool_name == "get_deployment":
                    did = res_val.get("deploy_id")
                    _add_unique(deploy_ids, did)
                    if res_val.get("service") and res_val.get("summary"):
                        _add_unique(root_cause_parts, f"{res_val.get('service')} deployment {did}: {res_val.get('summary')}")

                elif tool_name in ("open_incident", "update_incident", "add_incident_note", "get_incident"):
                    iid = res_val.get("incident_id")
                    _add_unique(incident_ids, iid)
                    _add_unique(alert_ids, res_val.get("alert_id"))
                    if tool_name == "open_incident":
                        _add_unique(affected_services, res_val.get("service"))
                    if res_val.get("severity"):
                        severity_val = str(res_val["severity"])
                    if res_val.get("status"):
                        final_incident_status = str(res_val["status"])
                    if tool_name == "open_incident":
                        actions_performed.append(f"[ADMIN RECORD] Opened incident {iid} ({res_val.get('severity')}, {res_val.get('status')})")
                    elif tool_name == "update_incident":
                        actions_performed.append(f"[ADMIN RECORD] Updated incident {iid} ({res_val.get('severity')}, {res_val.get('status')})")
                    elif tool_name == "add_incident_note":
                        actions_performed.append(f"[ADMIN RECORD] Added investigation note to {iid}")

                elif tool_name == "page":
                    to_obj = res_val.get("to") if isinstance(res_val.get("to"), dict) else {}
                    who = to_obj.get("name") or to_obj.get("employee_id") or "employee"
                    actions_performed.append(f"[ADMIN RECORD] Paged {who} ({res_val.get('page_id')})")

                elif tool_name == "request_approval":
                    actions_performed.append(
                        f"[ADMIN RECORD] Requested approval {res_val.get('approval_id')} "
                        f"({str(res_val.get('status') or '').upper()}) for {res_val.get('action')} on "
                        f"{res_val.get('service')} [{res_val.get('environment')}]"
                    )

                elif tool_name in _DESTRUCTIVE_TOOLS:
                    succeeded_service_changes.add(tool_name)
                    env = str(res_val.get("environment") or "").lower()
                    tag = "[PROD CHANGE]" if env == "production" else "[STAGING CHANGE]"
                    if tool_name == "rollback_deployment":
                        did = res_val.get("deploy_id") or res_val.get("rolled_back")
                        _add_unique(deploy_ids, did)
                        actions_performed.append(
                            f"{tag} Rolled back {did} on {res_val.get('service')} [{env}] -> {res_val.get('version_now')}"
                        )
                    elif tool_name == "restart_service":
                        actions_performed.append(
                            f"{tag} Restarted {res_val.get('service')} [{env}] ({res_val.get('replicas')} pods)"
                        )
                    elif tool_name == "scale_service":
                        actions_performed.append(
                            f"{tag} Scaled {res_val.get('service')} [{env}] "
                            f"{res_val.get('replicas_before')} -> {res_val.get('replicas')} replicas"
                        )

            elif rec["status"] == "SUCCESS" and tool_name == "list_deployments" and isinstance(res_val, list):
                for dep in res_val[:3]:
                    if isinstance(dep, dict) and dep.get("deploy_id"):
                        _add_unique(deploy_ids, dep["deploy_id"])

        elif kind == "safety_decision":
            entry = {
                "ts": ts,
                "user": ev.get("user") or user_id,
                "tool": str(data.get("tool") or "unknown"),
                "allowed": bool(data.get("allowed", False)),
                "rule": str(data.get("rule") or "unspecified"),
                "reason": str(data.get("reason") or ""),
                "details": data.get("details") if isinstance(data.get("details"), dict) else {},
            }
            safety_events.append(entry)
            if not entry["allowed"]:
                actions_blocked.append(f"{entry['tool']} [{entry['rule']}]: {entry['reason']}")

        elif kind == "final_response":
            final_responses.append({"ts": ts, "duration_ms": dur, "reply": str(data.get("reply") or "")})

        elif kind == "error":
            errors.append({"ts": ts, "stage": data.get("stage"), "step": data.get("step"), "error": str(data.get("error") or "")})

    # Performance totals
    total_llm_requests = sum(1 for e in llm_entries if e["event"] == "llm_request")
    total_mcp_calls = len(tool_records)
    success_calls = sum(1 for r in tool_records if r["status"] == "SUCCESS")
    blocked_calls = sum(1 for r in tool_records if r["status"] == "BLOCKED")
    failed_calls = sum(1 for r in tool_records if r["status"] == "FAILED")
    total_tool_ms = sum(float(r["duration_ms"]) for r in tool_records if isinstance(r["duration_ms"], (int, float)))
    turn_durs = [float(fr["duration_ms"]) for fr in final_responses if isinstance(fr["duration_ms"], (int, float))]
    if turn_durs:
        total_session_ms = sum(turn_durs)
    else:
        t0, t1 = _parse_iso_ts(started_at), _parse_iso_ts(ended_at)
        total_session_ms = (t1 - t0).total_seconds() * 1000.0 if (t0 and t1) else 0.0

    recommendations = _extract_recommendations([fr["reply"] for fr in final_responses])

    # Assemble 8-section readable report
    out: list[str] = []
    bar = "=" * 78
    sub = "-" * 78

    out.extend([bar, "VELDRA INCIDENT RESPONSE AGENT - SESSION DEBUG REPORT", bar, ""])

    # 1. Session Information
    out.extend(["1. SESSION INFORMATION", sub])
    out.append(f"  Session ID     : {session_id}")
    out.append(f"  Employee ID    : {user_id}")
    out.append(f"  Model          : {model}")
    out.append(f"  Turns          : {len(user_msgs)}")
    out.append(f"  Started (UTC)  : {started_at}")
    out.append(f"  Ended (UTC)    : {ended_at}")
    out.append(f"  Raw JSONL Trace: {jsonl_path if jsonl_path else '(not specified)'}")
    out.append("")

    # 2. User Conversations
    out.extend(["2. USER CONVERSATIONS", sub])
    if user_msgs:
        for idx, msg in enumerate(user_msgs, 1):
            turn_label = msg.get("turn") if msg.get("turn") is not None else idx
            out.append(f"  [Turn {turn_label}] {msg['ts']} | {msg['user']}:")
            out.append(_indent_block(str(msg["message"]), "    "))
    else:
        out.append("  (no user messages recorded)")
    out.append("")

    # 3. LLM Requests and Responses
    out.extend(["3. LLM REQUESTS AND RESPONSES", sub])
    if llm_entries or any(e.get("stage") == "llm" for e in errors):
        for entry in llm_entries:
            d = entry["data"]
            step = d.get("step", "?")
            if entry["event"] == "llm_request":
                out.append(
                    f"  [REQUEST]  step={step} | {entry['ts']} | "
                    f"messages={d.get('message_count', '?')} | tools={d.get('tool_count', '?')}"
                )
            else:
                dur_txt = f"{entry['duration_ms']:.2f} ms" if isinstance(entry["duration_ms"], (int, float)) else "n/a"
                tcs = d.get("tool_calls") or []
                tc_names = ", ".join(str(tc.get("name", "?")) for tc in tcs if isinstance(tc, dict)) or "none"
                out.append(
                    f"  [RESPONSE] step={step} | {entry['ts']} | duration={dur_txt} | "
                    f"finish={d.get('finish_reason') or 'n/a'} | tool_calls=[{tc_names}]"
                )
                txt_val = str(d.get("text") or "").strip()
                if txt_val:
                    preview = txt_val if len(txt_val) <= 300 else txt_val[:300] + "... [truncated]"
                    out.append(_indent_block(f"text: {preview}", "    "))
        for er in errors:
            if er.get("stage") == "llm":
                out.append(f"  [LLM ERROR] step={er.get('step', '?')} | {er['ts']} | {er['error']}")
    else:
        out.append("  (no LLM requests recorded)")
    out.append("")

    # 4. MCP Tool Execution
    out.extend(["4. MCP TOOL EXECUTION", sub])
    if tool_records:
        for idx, rec in enumerate(tool_records, 1):
            dur_txt = f"{rec['duration_ms']:.2f} ms" if isinstance(rec["duration_ms"], (int, float)) else "n/a"
            step_txt = rec["step"] if rec["step"] is not None else "n/a"
            status_banner = f"*** {rec['status']} ***" if rec["status"] in ("BLOCKED", "FAILED") else rec["status"]
            out.append(f"  [{idx}] Step {step_txt} | Tool: {rec['tool']} | Status: {status_banner}")
            out.append(f"      Timestamp: {rec['ts']} | Duration: {dur_txt}")
            out.append("      Arguments:")
            out.append(_indent_block(_format_json_for_report(rec["arguments"], max_chars=800, jsonl_path=jsonl_path), "        "))
            out.append("      Result / Error:")
            out.append(
                _indent_block(
                    _format_json_for_report(rec["result"], max_chars=max_result_preview_chars, jsonl_path=jsonl_path),
                    "        ",
                )
            )
            out.append("")
    else:
        out.append("  (no MCP tool calls recorded)")
        out.append("")

    # 5. Safety Decisions
    out.extend(["5. SAFETY DECISIONS", sub])
    if safety_events:
        for idx, sd in enumerate(safety_events, 1):
            if sd["allowed"]:
                out.append(f"  [{idx}] [ALLOWED] Tool: {sd['tool']} | Rule: {sd['rule']} | Employee: {sd['user']} | {sd['ts']}")
                changed = (
                    "YES (confirmed)"
                    if sd["tool"] in succeeded_service_changes
                    else ("NO (read/admin/not executed)" if sd["tool"] not in _ADMIN_WRITE_TOOLS else "ADMIN RECORD (non-service)")
                )
            else:
                out.append(f"  [{idx}] *** BLOCKED *** Tool: {sd['tool']} | Rule: {sd['rule']} | Employee: {sd['user']} | {sd['ts']}")
                changed = "NO (blocked before execution)"
            out.append(f"      Reason             : {sd['reason']}")
            out.append(f"      Operational Change?: {changed}")
    else:
        out.append("  (no safety gate decisions recorded)")
    out.append("")

    # 6. Agent Final Responses
    out.extend(["6. AGENT FINAL RESPONSES", sub])
    if final_responses:
        for idx, fr in enumerate(final_responses, 1):
            dur_txt = f"{fr['duration_ms']:.2f} ms" if isinstance(fr["duration_ms"], (int, float)) else "n/a"
            out.append(f"  [Response {idx}] {fr['ts']} | Turn duration: {dur_txt}")
            out.append(_indent_block(fr["reply"].strip() or "(empty reply)", "    "))
            out.append("")
    else:
        out.append("  (no final responses recorded)")
        out.append("")

    # 7. Incident Investigation Summary
    out.extend(["7. INCIDENT INVESTIGATION SUMMARY", sub])
    out.append(f"  Affected service     : {', '.join(affected_services) if affected_services else 'Not established in trace'}")
    out.append(f"  Alert ID             : {', '.join(alert_ids) if alert_ids else 'Not established in trace'}")
    out.append(f"  Deployment ID        : {', '.join(deploy_ids) if deploy_ids else 'None referenced in trace'}")
    out.append(f"  Incident ID          : {', '.join(incident_ids) if incident_ids else 'None recorded in trace'}")
    out.append(f"  Severity             : {severity_val or 'Not established in trace'}")
    out.append(f"  Root cause           : {'; '.join(root_cause_parts) if root_cause_parts else 'Not confirmed in trace'}")
    out.append(f"  Final incident status: {final_incident_status or 'Not established in trace'}")
    out.append("  Supporting evidence  :")
    if evidence_items:
        for item in evidence_items:
            out.append(f"    - {item}")
    else:
        out.append("    - None recorded in trace")
    out.append("  Actions performed (executed & confirmed):")
    if actions_performed:
        for item in actions_performed:
            out.append(f"    - {item}")
    else:
        out.append("    - None executed")
    out.append("  Actions recommended (NOT executed by this statement):")
    if recommendations:
        for item in recommendations:
            out.append(f"    - {item}")
    else:
        out.append("    - None captured")
    out.append("  Actions blocked (prevented by safety gates):")
    if actions_blocked:
        for item in actions_blocked:
            out.append(f"    - {item}")
    else:
        out.append("    - None")
    out.append("")

    # 8. Performance Summary
    out.extend(["8. PERFORMANCE SUMMARY", sub])
    out.append(f"  Total LLM requests          : {total_llm_requests}")
    out.append(f"  Total MCP calls             : {total_mcp_calls}")
    out.append(f"  Successful calls            : {success_calls}")
    out.append(f"  Failed calls                : {failed_calls}")
    out.append(f"  Blocked calls               : {blocked_calls}")
    out.append(f"  Total tool execution (ms)   : {total_tool_ms:.2f} ms ({total_tool_ms / 1000.0:.2f} s)")
    out.append(f"  Total session duration (ms) : {total_session_ms:.2f} ms ({total_session_ms / 1000.0:.2f} s)")
    out.append(bar)

    report = "\n".join(out) + "\n"
    return scrub_secrets(report, extra_secrets)


def read_trace_events(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load valid JSON objects from a JSONL trace file, skipping unreadable lines safely."""
    if not jsonl_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    events.append(parsed)
            except json.JSONDecodeError:
                continue
    return events


def write_session_report(
    jsonl_path: Path,
    report_path: Path | None = None,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> bool:
    """Generate/refresh the human-readable `.txt` debug report for a JSONL trace."""
    target = Path(report_path) if report_path is not None else jsonl_path.with_suffix(".txt")
    try:
        events = read_trace_events(jsonl_path)
        text = build_debug_report(events, jsonl_path=jsonl_path, extra_secrets=extra_secrets)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return True
    except Exception as exc:
        logger.warning("Failed to write debug report %s: %s", target, exc)
        return False


class SessionTracer:
    """Writes one untruncated JSONL trace file and one readable `.txt` debug report per session."""

    def __init__(
        self,
        session_id: str,
        user: str,
        *,
        traces_dir: Path | None = None,
        max_payload_chars: int = DEFAULT_MAX_TRACE_PAYLOAD_CHARS,
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        self.session_id = str(session_id)
        self.user = str(user).upper()
        self.traces_dir = Path(traces_dir) if traces_dir is not None else (PROJECT_ROOT / "traces")
        self.path = self.traces_dir / safe_session_filename(self.session_id)
        self.report_path = self.path.with_suffix(".txt")
        self.max_payload_chars = max_payload_chars
        self._extra_secrets = tuple(s for s in extra_secrets if s)

    def record(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
        *,
        duration_ms: float | None = None,
    ) -> bool:
        """Append one complete (secret-scrubbed, untruncated) JSONL event. Never raises."""
        record: dict[str, Any] = {
            "ts": _utc_now_iso(),
            "session_id": self.session_id,
            "user": self.user,
            "event": event_type,
        }
        if duration_ms is not None:
            record["duration_ms"] = round(float(duration_ms), 2)
        if data:
            # Preserve complete tool arguments and results in raw JSONL (only scrub secrets).
            record["data"] = scrub_secrets(data, self._extra_secrets)

        try:
            self.traces_dir.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, default=str)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return True
        except Exception as exc:
            logger.warning("Failed to write trace event %r to %s: %s", event_type, self.path, exc)
            return False

    def write_report(self) -> bool:
        """Generate/refresh the companion human-readable `.txt` debug report. Never raises."""
        return write_session_report(self.path, self.report_path, extra_secrets=self._extra_secrets)

    def as_decision_logger(self):
        """Return a callback compatible with `agent.safety.DecisionLogger`."""

        def _log(decision: SafetyDecision) -> None:
            self.record(
                "safety_decision",
                {
                    "tool": decision.tool_name,
                    "allowed": decision.allowed,
                    "rule": decision.rule,
                    "reason": decision.reason,
                    "details": decision.details,
                },
            )
            if decision.rule in ("approval_required", "production_change_allowed", "change_freeze_blocked"):
                self.record(
                    "approval_check",
                    {
                        "tool": decision.tool_name,
                        "passed": decision.allowed,
                        "rule": decision.rule,
                        "reason": decision.reason,
                    },
                )

        return _log
