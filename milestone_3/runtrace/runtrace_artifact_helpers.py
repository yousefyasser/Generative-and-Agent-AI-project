"""
runtrace_artifact_helpers.py
----------------------------
JSON I/O, agent audit types, and batch writers for MS3 runtraces.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

@dataclass
class ToolCallRecord:
    tool_name: str
    args: dict[str, Any]
    output: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "args": self.args,
            "output": self.output,
        }


@dataclass
class AgentAudit:
    agent_id: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)

    @property
    def tool_call_count(self) -> int:
        return len(self.tool_calls)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_count": self.tool_call_count,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
        }

    @classmethod
    def from_dict(cls, agent_id: str, payload: dict[str, Any] | None) -> "AgentAudit":
        if not payload:
            return cls(agent_id=agent_id)
        calls = []
        for item in payload.get("tool_calls") or []:
            if not isinstance(item, dict):
                continue
            calls.append(
                ToolCallRecord(
                    tool_name=str(item.get("tool_name", "unknown")),
                    args=item.get("args") or item.get("tool_input") or {},
                    output=item.get("output") if "output" in item else item.get("tool_output"),
                )
            )
        return cls(agent_id=agent_id, tool_calls=calls)


CONTRACT_AGENT_IDS = (
    "agent_wall_e",
    "agent_polaris",
    "rag_router",
    "agent_holmes",
    "agent_dumbledore",
    "agent_dredd",
)

# Contract analysis (run_rag_contract_analysis / rag_pipeline) uses only these agents.
CONTRACT_ANALYSIS_AGENT_IDS = (
    "agent_wall_e",
    "rag_router",
    "agent_holmes",
)

CONTRACT_ANALYSIS_WALL_E_TOOLS = frozenset(
    {"run_rag_contract_analysis", "CONTRACT_ANALYSIS_PIPELINE"},
)

CONVERSATION_AGENT_IDS = CONTRACT_AGENT_IDS


def filter_contract_analysis_agents_audit(
    agents_audit: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Keep only RAG + Holmes audit entries (and WALL-E contract-analysis dispatches)."""
    filtered = empty_agents_audit(CONTRACT_AGENT_IDS)
    if not agents_audit:
        return filtered

    for agent_id in CONTRACT_ANALYSIS_AGENT_IDS:
        incoming = AgentAudit.from_dict(agent_id, agents_audit.get(agent_id))
        if agent_id == "agent_wall_e":
            incoming = AgentAudit(
                agent_id=agent_id,
                tool_calls=[
                    call
                    for call in incoming.tool_calls
                    if call.tool_name in CONTRACT_ANALYSIS_WALL_E_TOOLS
                ],
            )
        if incoming.tool_call_count > 0:
            filtered[agent_id] = incoming.to_dict()
    return filtered


def empty_agents_audit(agent_ids: tuple[str, ...] = CONTRACT_AGENT_IDS) -> dict[str, dict[str, Any]]:
    return {agent_id: AgentAudit(agent_id=agent_id).to_dict() for agent_id in agent_ids}


def merge_agents_audit(
    base: dict[str, dict[str, Any]],
    override: dict[str, dict[str, Any]] | None,
    agent_ids: tuple[str, ...] = CONTRACT_AGENT_IDS,
) -> dict[str, dict[str, Any]]:
    merged = empty_agents_audit(agent_ids)
    for agent_id in agent_ids:
        if agent_id in base:
            merged[agent_id] = AgentAudit.from_dict(agent_id, base[agent_id]).to_dict()
        if override and agent_id in override:
            override_audit = AgentAudit.from_dict(agent_id, override[agent_id])
            # Do not replace synthesized calls with an empty override from a partial log.
            if override_audit.tool_call_count > 0:
                merged[agent_id] = override_audit.to_dict()
    return merged


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _merge_execution_logs(primary: dict[str, Any] | None, secondary: dict[str, Any] | None) -> dict[str, Any] | None:
    if primary is None:
        return secondary
    if secondary is None:
        return primary
    merged = dict(primary)
    merged["agents_audit"] = merge_agents_audit(
        filter_contract_analysis_agents_audit(secondary.get("agents_audit")),
        filter_contract_analysis_agents_audit(primary.get("agents_audit")),
        CONTRACT_AGENT_IDS,
    )
    if not merged.get("retrieval_context", {}).get("context_text"):
        merged["retrieval_context"] = secondary.get("retrieval_context", merged.get("retrieval_context"))
    return merged


def write_ms3_contract_runtraces(  # noqa: C901
    source_traces_dir: Path,
    output_dir: Path,
    execution_logs_dir: Path | None = None,
    session_logs_dir: Path | None = None,
    retrieval_mode: str = "vector",
) -> list[str]:
    """
    Map existing per-contract traces (MS1 format) into MS3 runtraces.
    Does not regenerate Milestone 1 artifacts — reads source_traces_dir as input only.
    """
    from milestone_3.runtrace.runtrace_builder_core import build_contract_runtrace
    from milestone_3.runtrace.session_log_loader import (
        DEFAULT_SESSION_LOGS_DIR,
        execution_log_for_contract_stem,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    session_dir = session_logs_dir or DEFAULT_SESSION_LOGS_DIR

    for source_path in sorted(source_traces_dir.glob("contract_*_runtrace.json")):
        source_trace = load_json(source_path)
        stem = source_path.stem.replace("_runtrace", "")
        execution_log = None
        if execution_logs_dir:
            exec_path = execution_logs_dir / f"{stem}.json"
            if exec_path.exists():
                execution_log = load_json(exec_path)

        session_execution = execution_log_for_contract_stem(stem, session_dir)
        execution_log = _merge_execution_logs(session_execution, execution_log)

        ms3_trace = build_contract_runtrace(
            source_trace,
            execution_log=execution_log,
            retrieval_mode=retrieval_mode,
        )
        out_path = output_dir / source_path.name
        write_json(out_path, ms3_trace)
        written.append(str(out_path))

    per_contract_paths = [p for p in written if p.endswith("_runtrace.json")]
    combined_path = output_dir / "all_contracts_runtraces.json"
    traces = [load_json(Path(p)) for p in per_contract_paths]
    write_json(combined_path, traces)
    written.append(str(combined_path))
    return written


def write_all_conversation_runtraces_from_session_logs(
    session_logs_dir: Path,
    output_dir: Path,
) -> list[str]:
    """Convert every session_*.json under conversation_agents/artifacts/session_logs/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for session_path in sorted(session_logs_dir.glob("session_*.json")):
        payload = load_json(session_path)
        session_id = payload.get("session_id", session_path.stem)
        out_path = output_dir / f"{session_id}_runtrace.json"
        write_conversation_runtrace_from_session_log(session_path, out_path)
        written.append(str(out_path))
    return written


def write_conversation_runtrace_from_session_log(
    session_log_path: Path,
    output_path: Path,
) -> str:
    from milestone_3.runtrace.runtrace_builder_conversation import build_conversation_runtrace

    session_log = load_json(session_log_path)
    trace = build_conversation_runtrace(session_log)
    write_json(output_path, trace)
    return str(output_path)
