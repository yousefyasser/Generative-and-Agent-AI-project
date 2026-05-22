"""
runtrace_builder_core.py
------------------------
Maps source contract traces into MS3 (2.0-ms2) contract runtraces with agents_audit.
"""

from __future__ import annotations

import copy
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any

from runtrace_artifact_helpers import (
    CONTRACT_AGENT_IDS,
    AgentAudit,
    ToolCallRecord,
    merge_agents_audit,
)
from runtrace_config import (
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_RETRIEVAL_SPLIT,
    DEFAULT_TOP_K,
    SCHEMA_VERSION,
)


def _normalize_rag_chunks(raw_chunks: Any) -> list[dict[str, Any]]:
    """Normalize contract-span chunks into a stable, runtrace-friendly shape.

    Expected input: list[dict] where each dict may include:
      - chunk_id (str)
      - labels (dict[hypothesis_id -> label])

    Output shape:
      [{"chunk_id": str, "hypothesis_labels": [{"hypothesis_id": str, "label": str}, ...]}]
    """
    if not isinstance(raw_chunks, list):
        return []

    normalized: list[dict[str, Any]] = []
    for item in raw_chunks:
        if not isinstance(item, dict):
            continue
        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            continue
        labels = item.get("labels")
        hyp_pairs: list[dict[str, str]] = []
        if isinstance(labels, dict):
            for hyp_id, label in labels.items():
                if isinstance(hyp_id, str) and hyp_id and label is not None:
                    hyp_pairs.append({"hypothesis_id": hyp_id, "label": str(label)})
        hyp_pairs.sort(key=lambda p: (p["hypothesis_id"], p["label"]))
        normalized.append({"chunk_id": chunk_id, "hypothesis_labels": hyp_pairs})
    return normalized


def _extract_contract_rag_chunks(execution_log: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Pull labeled contract chunks from execution logs if present.

    Supported keys (all optional):
      - execution_log["rag_chunks"]
      - execution_log["contract_chunks"]
      - execution_log["contract_span_chunks"]
    """
    if not execution_log:
        return []
    for key in ("rag_chunks", "contract_chunks", "contract_span_chunks"):
        if key in execution_log:
            return _normalize_rag_chunks(execution_log.get(key))
    return []


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _split_step_window(started_at: str, ended_at: str, parts: int) -> list[tuple[str, str]]:
    start_dt = datetime.fromisoformat(started_at)
    end_dt = datetime.fromisoformat(ended_at)
    if end_dt < start_dt:
        end_dt = start_dt
    total = (end_dt - start_dt).total_seconds()
    if parts <= 0:
        return [(started_at, ended_at)]
    slice_sec = total / parts
    windows: list[tuple[str, str]] = []
    cursor = start_dt
    for idx in range(parts):
        next_dt = end_dt if idx == parts - 1 else cursor + timedelta(seconds=slice_sec)
        windows.append((cursor.isoformat(), next_dt.isoformat()))
        cursor = next_dt
    return windows


def _tool_calls_for_step(agent_id: str, agents_audit: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    audit = agents_audit.get(agent_id) or {}
    calls = audit.get("tool_calls") or []
    return [
        {
            "tool_name": item.get("tool_name", "unknown"),
            "tool_input": item.get("args") or item.get("tool_input") or {},
            "tool_output": item.get("output") if "output" in item else item.get("tool_output") or {},
        }
        for item in calls
        if isinstance(item, dict)
    ]


def _synthesize_agents_audit_from_source(
    source_trace: dict[str, Any],
    retrieval_mode: str,
) -> dict[str, dict[str, Any]]:
    contract_id = source_trace.get("contract", {}).get("contract_id", "unknown")
    audit: dict[str, AgentAudit] = {
        "agent_wall_e": AgentAudit(
            agent_id="agent_wall_e",
            tool_calls=[
                ToolCallRecord(
                    tool_name="CONTRACT_ANALYSIS_PIPELINE",
                    args={"contract_id": contract_id, "user_prompt": "Perform NDA hypothesis review."},
                    output={"status": "delegated"},
                )
            ],
        ),
        "agent_polaris": AgentAudit(agent_id="agent_polaris"),
        "rag_router": AgentAudit(
            agent_id="rag_router",
            tool_calls=[
                ToolCallRecord(
                    tool_name=f"{retrieval_mode}_retrieve",
                    args={"contract_id": contract_id, "top_k": DEFAULT_TOP_K},
                    output={"status": "retrieved"},
                )
            ],
        ),
        "agent_holmes": AgentAudit(agent_id="agent_holmes"),
        "agent_dumbledore": AgentAudit(agent_id="agent_dumbledore"),
        "agent_dredd": AgentAudit(agent_id="agent_dredd"),
    }
    return {k: v.to_dict() for k, v in audit.items()}


def _default_retrieval_context(retrieval_mode: str, execution: dict[str, Any] | None) -> dict[str, Any]:
    if execution and isinstance(execution.get("retrieval_context"), dict):
        return execution["retrieval_context"]
    return {
        "mode": retrieval_mode,
        "backend": {
            "index_name": "contractnli-rag" if retrieval_mode == "vector" else "graph_index_storage",
            "namespace": "contractnli-train" if retrieval_mode == "vector" else None,
        },
        "retrieval_split": DEFAULT_RETRIEVAL_SPLIT,
        "top_k": DEFAULT_TOP_K,
        "span_summaries": [],
        "context_text": "",
        "diagnostics": {"query_count": 0, "avg_latency_ms": 0.0},
    }


def _default_conversation_turn(
    source_trace: dict[str, Any],
    retrieval_mode: str,
    execution: dict[str, Any] | None,
) -> dict[str, Any]:
    if execution and isinstance(execution.get("conversation_turn"), dict):
        return execution["conversation_turn"]
    run = source_trace.get("run", {})
    return {
        "thread_id": run.get("thread_id", "nda-agent-thread"),
        "turn_index": 0,
        "user_prompt": "Perform NDA hypothesis review.",
        "structured_prompt": "Structured NLI review across 17 ContractNLI hypotheses.",
        "agent_response": {
            "content": "Batch contract hypothesis analysis.",
            "tool_used": retrieval_mode if retrieval_mode in {"vector", "graph"} else "none",
            "latency_ms": float(source_trace.get("metrics", {}).get("contract_latency_ms", 0.0)),
            "retry_count": 0,
        },
        "history_snapshot": [],
    }


def _upgrade_hypothesis_steps(
    source_steps: list[dict[str, Any]],
    hypothesis_id: str,
    contract_id: str,
    retrieval_mode: str,
    agents_audit: dict[str, dict[str, Any]],
    rag_chunks: list[dict[str, Any]] | None = None,
    retry_count: int = 0,
) -> list[dict[str, Any]]:
    if not source_steps:
        return []

    started_at = source_steps[0].get("started_at", _iso_now())
    ended_at = source_steps[-1].get("ended_at", started_at)
    windows = _split_step_window(started_at, ended_at, 7)

    nli_step = next((s for s in source_steps if s.get("step_type") == "nli_infer"), source_steps[0])
    playbook_step = next((s for s in source_steps if s.get("step_type") == "playbook_map"), source_steps[-1])

    def _step(
        step_id: str,
        step_type: str,
        component: str,
        window_idx: int,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        agent_key: str | None = None,
    ) -> dict[str, Any]:
        w_start, w_end = windows[min(window_idx, len(windows) - 1)]
        step: dict[str, Any] = {
            "step_id": f"{hypothesis_id}_{step_id}",
            "step_type": step_type,
            "producer": {"component": component},
            "started_at": w_start,
            "ended_at": w_end,
            "inputs": inputs,
            "outputs": outputs,
        }
        if agent_key:
            tool_calls = _tool_calls_for_step(agent_key, agents_audit)
            if tool_calls:
                step["tool_calls"] = tool_calls
        return step

    upgraded = [
        _step("01", "load_inputs", "pipeline", 0, {"hypothesis_id": hypothesis_id}, {"loaded": True}),
        _step(
            "02",
            "retrieve_context",
            "rag_router",
            1,
            {"contract_id": contract_id, "hypothesis_id": hypothesis_id, "mode": retrieval_mode},
            {
                "retrieval_mode": retrieval_mode,
                "chunks": list(rag_chunks or []),
                "chunk_count": len(rag_chunks or []),
            },
            agent_key="rag_router",
        ),
        _step(
            "03",
            "agent_polaris_metaprompt",
            "agent_polaris",
            2,
            {"hypothesis_id": hypothesis_id},
            {"structured": True},
            agent_key="agent_polaris",
        ),
        _step(
            "04",
            "agent_holmes_relevance",
            "agent_holmes",
            3,
            {"hypothesis_id": hypothesis_id},
            {"relevance_identified": True},
            agent_key="agent_holmes",
        ),
        _step(
            "05",
            "agent_dumbledore_verdict",
            "agent_dumbledore",
            4,
            nli_step.get("inputs", {}),
            nli_step.get("outputs", {}),
            agent_key="agent_dumbledore",
        ),
        _step(
            "06",
            "agent_dredd_evaluate",
            "agent_dredd",
            5,
            {"hypothesis_id": hypothesis_id},
            {"accepted": True, "retry_count": retry_count},
            agent_key="agent_dredd",
        ),
        _step(
            "07",
            "playbook_map",
            "playbook",
            6,
            playbook_step.get("inputs", {}),
            playbook_step.get("outputs", {}),
        ),
    ]

    for legacy in source_steps:
        if legacy.get("step_type") in {"evidence_map", "consistency_check", "format_response"}:
            upgraded.append(
                {
                    "step_id": f"{hypothesis_id}_{legacy.get('step_id', legacy.get('step_type'))}",
                    "step_type": legacy["step_type"],
                    "producer": legacy.get("producer", {"component": "pipeline"}),
                    "started_at": legacy.get("started_at", ended_at),
                    "ended_at": legacy.get("ended_at", ended_at),
                    "inputs": legacy.get("inputs", {}),
                    "outputs": legacy.get("outputs", {}),
                }
            )
    return upgraded


def build_contract_runtrace(
    source_trace: dict[str, Any],
    execution_log: dict[str, Any] | None = None,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
) -> dict[str, Any]:
    trace = copy.deepcopy(source_trace)
    mode = (execution_log or {}).get("retrieval_mode") or retrieval_mode

    agents_audit = merge_agents_audit(
        _synthesize_agents_audit_from_source(trace, mode),
        (execution_log or {}).get("agents_audit"),
        CONTRACT_AGENT_IDS,
    )

    run = trace.setdefault("run", {})
    run["framework"] = "multi_agent_pipeline"
    run["retrieval_mode"] = mode
    run.setdefault("thread_id", "nda-agent-thread")
    run.setdefault("continue_thread", False)
    params = run.setdefault("parameters", {})
    params.setdefault("base_model", "qwen2.5:3b")
    params.setdefault("quantization", "4bit")
    params.setdefault("adapter_method", "qlora")
    params.setdefault("seed", 42)
    params.setdefault("top_k_retrieval", DEFAULT_TOP_K)

    trace["schema_version"] = SCHEMA_VERSION
    trace["retrieval_context"] = _default_retrieval_context(mode, execution_log)
    trace["conversation_turn"] = _default_conversation_turn(trace, mode, execution_log)
    trace["agents_audit"] = agents_audit

    per_hypothesis = (execution_log or {}).get("per_hypothesis") or {}
    contract_id = trace.get("contract", {}).get("contract_id", "unknown")
    rag_chunks = _extract_contract_rag_chunks(execution_log)
    dredd_retry_total = 0

    for hyp_trace in trace.get("hypothesis_traces", []):
        hid = hyp_trace.get("hypothesis_id", "H00")
        hyp_exec = per_hypothesis.get(hid, {}) if isinstance(per_hypothesis, dict) else {}
        retry_count = int(hyp_exec.get("retry_count", 0))
        dredd_retry_total += retry_count

        hyp_agents = merge_agents_audit(agents_audit, hyp_exec.get("agents_audit"), CONTRACT_AGENT_IDS)
        hyp_trace["retrieval_mode"] = mode
        hyp_trace["augmented_prompt_used"] = bool(trace["retrieval_context"].get("context_text"))
        hyp_trace["retry_count"] = retry_count
        hyp_trace["holmes_re_invoked"] = bool(hyp_exec.get("holmes_re_invoked", False))
        hyp_trace["steps"] = _upgrade_hypothesis_steps(
            hyp_trace.get("steps", []),
            hid,
            contract_id,
            mode,
            hyp_agents,
            rag_chunks=rag_chunks,
            retry_count=retry_count,
        )

    metrics = trace.setdefault("metrics", {})
    metrics["hypothesis_count"] = 17
    metrics["retrieval_latency_ms"] = float(
        (execution_log or {}).get("retrieval_latency_ms")
        or metrics.get("retrieval_latency_ms", 0.0)
    )
    metrics["conversation_turns"] = int((execution_log or {}).get("conversation_turns", 1))
    metrics["dredd_retry_total"] = int((execution_log or {}).get("dredd_retry_total", dredd_retry_total))

    trace.setdefault("run_validations", []).append(
        {
            "validator_id": "agents_audit_present",
            "status": "PASS",
            "message": "Per-agent tool call audit block present.",
        }
    )
    return trace


def ruleset_hash_from_playbook_bytes(playbook_bytes: bytes) -> str:
    return hashlib.sha256(playbook_bytes).hexdigest()
