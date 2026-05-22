"""
session_log_loader.py
---------------------
Load conversation session logs and derive execution-log payloads for contract runtraces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from milestone_3.runtrace.runtrace_artifact_helpers import (
    CONTRACT_AGENT_IDS,
    AgentAudit,
    filter_contract_analysis_agents_audit,
    merge_agents_audit,
)

DEFAULT_SESSION_LOGS_DIR = Path("milestone_3/conversation_agents/artifacts/session_logs")


def stem_to_contract_id(stem: str) -> str | None:
    """Map contract_000_runtrace stem -> contractnli_test_001."""
    if not stem.startswith("contract_"):
        return None
    try:
        index = int(stem.split("_")[1])
    except (IndexError, ValueError):
        return None
    return f"contractnli_test_{index + 1:03d}"


def contract_id_to_stem(contract_id: str) -> str | None:
    """Map contractnli_test_001 -> contract_000."""
    if not contract_id.startswith("contractnli_"):
        return None
    try:
        numeric = int(contract_id.rsplit("_", 1)[-1])
    except ValueError:
        return None
    return f"contract_{numeric - 1:03d}"


def load_session_log(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Session log must be a JSON object: {path}")
    return data


def merge_session_turns_agents_audit(session_log: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Merge per-turn agents_audit across all turns in one session."""
    merged: dict[str, dict[str, Any]] = {}
    for turn in session_log.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        turn_audit = turn.get("agents_audit")
        if not isinstance(turn_audit, dict):
            continue
        for agent_id, payload in turn_audit.items():
            if agent_id not in CONTRACT_AGENT_IDS:
                continue
            existing = AgentAudit.from_dict(agent_id, merged.get(agent_id))
            incoming = AgentAudit.from_dict(agent_id, payload)
            combined_calls = existing.tool_calls + incoming.tool_calls
            merged[agent_id] = AgentAudit(agent_id=agent_id, tool_calls=combined_calls).to_dict()
    return merged


def session_log_to_execution_log(session_log: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a conversation session log into an execution-log shape for contract runtrace mapping.
    """
    contract = session_log.get("contract") or {}
    contract_id = contract.get("contract_id", "")
    retrieval_mode = session_log.get("retrieval_mode", "vector")
    agents_audit = filter_contract_analysis_agents_audit(
        merge_session_turns_agents_audit(session_log),
    )

    retrieval_context: dict[str, Any] = {
        "mode": retrieval_mode,
        "retrieval_split": "train",
        "top_k": 5,
        "span_summaries": [],
        "context_text": "",
    }

    # Pull augmented prompt from rag_router / holmes tool output when present.
    rag_audit = agents_audit.get("rag_router", {})
    for call in rag_audit.get("tool_calls") or []:
        output = call.get("output") if isinstance(call, dict) else {}
        if isinstance(output, dict) and output.get("augmented_prompt"):
            retrieval_context["context_text"] = str(output["augmented_prompt"])[:5000]
            break

    last_turn = (session_log.get("turns") or [{}])[-1]
    conversation_turn = {
        "thread_id": session_log.get("thread_id", "nda-agent-thread"),
        "turn_index": int(last_turn.get("turn_index", 0)) if isinstance(last_turn, dict) else 0,
        "user_prompt": last_turn.get("user_prompt", "") if isinstance(last_turn, dict) else "",
        "structured_prompt": last_turn.get("structured_prompt", "") if isinstance(last_turn, dict) else "",
        "agent_response": last_turn.get("agent_response", {}) if isinstance(last_turn, dict) else {},
        "history_snapshot": last_turn.get("history_snapshot", []) if isinstance(last_turn, dict) else [],
    }

    return {
        "retrieval_mode": retrieval_mode,
        "contract_id": contract_id,
        "agents_audit": agents_audit,
        "retrieval_context": retrieval_context,
        "conversation_turn": conversation_turn,
        "conversation_turns": len(session_log.get("turns") or []),
        "source_session_id": session_log.get("session_id"),
    }


def index_session_logs_by_contract(session_logs_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Group session logs by contract_id (multiple sessions per contract possible)."""
    by_contract: dict[str, list[dict[str, Any]]] = {}
    if not session_logs_dir.exists():
        return by_contract

    for path in sorted(session_logs_dir.glob("session_*.json")):
        try:
            session_log = load_session_log(path)
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        contract_id = (session_log.get("contract") or {}).get("contract_id")
        if not contract_id:
            continue
        by_contract.setdefault(str(contract_id), []).append(session_log)
    return by_contract


def execution_log_for_contract_stem(
    stem: str,
    session_logs_dir: Path | None = None,
) -> dict[str, Any] | None:
    """
    Build a merged execution log for contract_000 from all session logs targeting that contract.
    """
    contract_id = stem_to_contract_id(stem)
    if not contract_id:
        return None

    logs_dir = session_logs_dir or DEFAULT_SESSION_LOGS_DIR
    by_contract = index_session_logs_by_contract(logs_dir)
    sessions = by_contract.get(contract_id)
    if not sessions:
        return None

    merged_audit: dict[str, dict[str, Any]] = {}
    execution: dict[str, Any] | None = None

    for session_log in sessions:
        partial = session_log_to_execution_log(session_log)
        merged_audit = merge_agents_audit(merged_audit, partial.get("agents_audit"), CONTRACT_AGENT_IDS)
        if execution is None:
            execution = partial
        else:
            if partial.get("retrieval_context", {}).get("context_text"):
                execution["retrieval_context"] = partial["retrieval_context"]

    if execution is None:
        return None

    execution["agents_audit"] = merged_audit
    return execution
