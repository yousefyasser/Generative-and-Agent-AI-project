"""
runtrace_builder_conversation.py
--------------------------------
Build one runtrace per conversation session.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from milestone_3.runtrace.runtrace_artifact_helpers import (
    CONVERSATION_AGENT_IDS,
    empty_agents_audit,
    merge_agents_audit,
)
from milestone_3.runtrace.runtrace_config import CONVERSATION_SCHEMA_VERSION


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_conversation_runtrace(session_log: dict[str, Any]) -> dict[str, Any]:
    session_id = session_log.get("session_id")
    if not session_id:
        raise ValueError("session_log.session_id is required.")

    started_at = session_log.get("started_at") or _iso_now()
    ended_at = session_log.get("ended_at") or _iso_now()
    retrieval_mode = session_log.get("retrieval_mode", "vector")
    turns_in = session_log.get("turns") or []
    if not turns_in:
        raise ValueError("session_log.turns must contain at least one turn.")

    turns_out: list[dict[str, Any]] = []
    session_agents = empty_agents_audit(CONVERSATION_AGENT_IDS)

    for turn in turns_in:
        turn_agents = merge_agents_audit(
            session_agents,
            turn.get("agents_audit"),
            CONVERSATION_AGENT_IDS,
        )
        for agent_id, payload in turn_agents.items():
            existing = session_agents[agent_id]
            existing_calls = existing.get("tool_calls") or []
            new_calls = payload.get("tool_calls") or []
            session_agents[agent_id] = {
                "tool_call_count": len(existing_calls) + len(new_calls),
                "tool_calls": existing_calls + new_calls,
            }

        conv_turn = {
            "thread_id": turn.get("thread_id", session_log.get("thread_id", "nda-agent-thread")),
            "turn_index": int(turn.get("turn_index", len(turns_out))),
            "user_prompt": turn.get("user_prompt", ""),
            "structured_prompt": turn.get("structured_prompt", ""),
            "agent_response": turn.get(
                "agent_response",
                {"content": "", "tool_used": "none", "latency_ms": 0.0, "retry_count": 0},
            ),
            "history_snapshot": turn.get("history_snapshot", []),
        }
        turns_out.append({"conversation_turn": conv_turn, "agents_audit": turn_agents})

    playbook = session_log.get("playbook") or {
        "playbook_id": "contractnli_nda_minimal",
        "version": "1.1",
        "ruleset_hash": hashlib.sha256(b"playbook").hexdigest(),
    }

    return {
        "schema_version": CONVERSATION_SCHEMA_VERSION,
        "session": {
            "session_id": session_id,
            "thread_id": session_log.get("thread_id", "nda-agent-thread"),
            "started_at": started_at,
            "ended_at": ended_at,
            "retrieval_mode": retrieval_mode,
            "turn_count": len(turns_out),
        },
        "contract": session_log.get("contract"),
        "playbook": playbook,
        "turns": turns_out,
        "agents_audit": session_agents,
        "run_validations": [
            {
                "validator_id": "conversation_turns_present",
                "status": "PASS",
                "message": f"Recorded {len(turns_out)} conversation turn(s).",
            },
            {
                "validator_id": "agents_audit_present",
                "status": "PASS",
                "message": "Per-agent tool call audit recorded for session.",
            },
        ],
    }
