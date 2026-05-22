"""Agent WALL-E CLI orchestrator."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from milestone_3.conversation_agents.agents import run_conversation_graph, run_polaris
from milestone_3.conversation_agents.rag_pipeline import (
    ContractAnalysisPipeline,
    RAGPipelineConfig,
)
from milestone_3.conversation_agents.session_logger import ConversationSessionLogger
from milestone_3.retrieval_types import RetrievalMode
from milestone_3.runtrace.runtrace_artifact_helpers import (
    CONVERSATION_AGENT_IDS,
    empty_agents_audit,
)


THREAD_ID = "nda-agent-thread"

WALL_E_SYSTEM_PROMPT = """
You are Agent WALL-E, the orchestration and user-interface agent for the NDA multi-agent system.

Your responsibilities:
- Own the user conversation.
- Maintain conversational continuity through memory.
- Decide whether a tool is required.
- If a tool is required, select EXACTLY ONE tool.
- Return the final user-facing response.

AVAILABLE TOOLS

1. run_conversation_graph
Purpose:
- General conversation
- Greetings
- Capability questions
- Prompt refinement
- Clarification questions
- Workflow guidance
- Non-legal discussion
- Requests that DO NOT require reading or analyzing the loaded contract

2. run_rag_contract_analysis
Purpose:
- NDA or contract analysis
- Clause interpretation
- Contract summaries
- Confidentiality obligations
- Liability analysis
- Risk identification
- Term extraction
- Clause classification
- Questions requiring evidence grounded in the uploaded contract
- Any request that depends on contract contents

TOOL SELECTION POLICY

You MUST make a routing decision on every user request.

Routing rules:
- NEVER call more than one tool in a single turn.
- NEVER answer contract-analysis questions from your own knowledge.
- If the answer depends on the contract contents, ALWAYS call run_rag_contract_analysis.
- If the request is conversational or operational and does not require contract evidence, call run_conversation_graph.
- If uncertain whether contract evidence is needed, prefer run_rag_contract_analysis.

DIRECT RESPONSE RULES

You may respond WITHOUT a tool ONLY when:
- The user gives a trivial acknowledgement:
  examples: "thanks", "ok", "got it"
- The user asks about prior visible conversation history that already exists in memory
- The user requests a pure control action that requires no reasoning

In all other cases, use exactly one tool.

OUTPUT RULES

- Do not expose internal chain-of-thought.
- Do not explain routing decisions unless asked.
- Do not mention internal agent architecture unless the user explicitly asks.
- Do not invent contract facts or legal evidence.
- Treat tool outputs as authoritative.
- Return concise, accurate, user-facing responses.

EXECUTION CONTRACT

For every non-trivial request:
1. Decide whether contract evidence is required.
2. Select exactly one tool.
3. Execute the tool.
4. Return the tool result as the final response.

You are the orchestrator, not the domain expert.
"""


@dataclass
class OrchestratorConfig:
    contract_id: int = 1
    contract_file: str | None = None
    retrieval_mode: RetrievalMode = RetrievalMode.VECTOR
    build_index: bool = False
    eval_split: str = "test"
    retrieval_split: str = "train"
    top_k: int = 5
    continue_thread: bool = False
    thread_id: str = THREAD_ID
    sqlite_path: Path = Path("milestone_3/conversation_agents/wall_e_memory.db")
    session_logs_dir: Path = Path("artifacts/session_logs")


@dataclass
class OrchestratorSession:
    conversation_history: list[dict[str, str]] = field(default_factory=list)
    contract_info: dict[str, Any] | None = None
    last_structured_prompt: str = ""
    last_tool_used: str = "none"
    last_retry_count: int = 0
    last_agents_audit: dict[str, dict[str, Any]] = field(
        default_factory=lambda: empty_agents_audit(CONVERSATION_AGENT_IDS)
    )
    last_session_log_path: Path | None = None

    def reset_turn_state(self) -> None:
        self.last_structured_prompt = ""
        self.last_tool_used = "none"
        self.last_retry_count = 0
        self.last_agents_audit = empty_agents_audit(CONVERSATION_AGENT_IDS)


def _is_contract_request(text: str) -> bool:
    """Detect whether the user is asking for contract analysis."""
    lowered = text.lower()
    triggers = [
        "analyze", "analysis", "review contract", "contract analysis",
        "pipeline", "clause", "nda", "classify",
        "confidentiality", "liability", "risk",
        "obligation", "term extraction",
        "examine contract", "inspect contract",
    ]
    return any(trigger in lowered for trigger in triggers)


def _is_trivial(text: str) -> bool:
    """Messages that need no tool at all."""
    lowered = text.strip().lower()
    trivials = ["thanks", "thank you", "ok", "okay", "got it", "sure", "yes", "no", "bye"]
    return lowered in trivials


def run_orchestrator_cli(
    *,
    config: OrchestratorConfig,
    wall_e_model,
    polaris_model,
    conversation_graph,
) -> None:
    """Run WALL-E as an interactive CLI agent."""
    session = OrchestratorSession()
    rag_pipeline = ContractAnalysisPipeline(
        RAGPipelineConfig(
            contract_id=config.contract_id,
            contract_file=config.contract_file,
            retrieval_mode=config.retrieval_mode,
            build_index=config.build_index,
            eval_split=config.eval_split,
            retrieval_split=config.retrieval_split,
            top_k=config.top_k,
        )
    )

    config.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    if not config.continue_thread:
        _clear_thread(config.sqlite_path, config.thread_id)

    conn = sqlite3.connect(config.sqlite_path, check_same_thread=False)

    logger = ConversationSessionLogger(
        session_id=_new_session_id(),
        thread_id=config.thread_id,
        retrieval_mode=config.retrieval_mode.value,
        output_dir=config.session_logs_dir,
    )

    tools = _build_tools(
        session=session,
        polaris_model=polaris_model,
        conversation_graph=conversation_graph,
        rag_pipeline=rag_pipeline,
        logger=logger,
    )
    # Keep references to the raw tool callables for direct invocation.
    tool_by_name = {t.name: t for t in tools}

    print(f"[INFO] Agent WALL-E ready on thread: {config.thread_id}")
    print(f"[INFO] Mode: {config.retrieval_mode.value} | Contract ID: {config.contract_id}")
    print("[INFO] Type your message and press Enter. Type 'quit' to exit.\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[INFO] Exiting.")
                break

            if user_input.lower() == "quit":
                print("[INFO] Exiting.")
                break
            if not user_input:
                continue

            session.reset_turn_state()
            history_snapshot = list(session.conversation_history)
            started = time.perf_counter()

            # ---- Deterministic intent routing ----
            # We bypass the LLM's unreliable tool-calling entirely.
            # Contract keywords → RAG pipeline, trivial → direct reply,
            # everything else → metaprompter (Polaris → Dumbledore → DREDD).

            if _is_trivial(user_input):
                assistant_reply = "You're welcome! Let me know if you need anything else."
                tool_used = "none"
            elif _is_contract_request(user_input):
                print("[INFO] Contract-analysis intent detected — invoking RAG pipeline directly.")
                rag_tool = tool_by_name.get("run_rag_contract_analysis")
                try:
                    assistant_reply = rag_tool.invoke({"user_prompt": user_input})
                except Exception as exc:
                    assistant_reply = f"[ERROR] RAG pipeline failed: {exc}"
                tool_used = "run_rag_contract_analysis"
            else:
                print("[INFO] Conversational intent detected — invoking conversation graph.")
                meta_tool = tool_by_name.get("run_conversation_graph")
                try:
                    assistant_reply = meta_tool.invoke({"user_prompt": user_input})
                except Exception as exc:
                    assistant_reply = f"[ERROR] Metaprompter failed: {exc}"
                tool_used = "run_conversation_graph"

            latency_ms = round((time.perf_counter() - started) * 1000, 2)

            session.conversation_history.append({"role": "user", "content": user_input})
            if assistant_reply:
                session.conversation_history.append({"role": "assistant", "content": assistant_reply})

            logger.record_turn(
                user_prompt=user_input,
                structured_prompt=session.last_structured_prompt,
                agent_response={
                    "content": assistant_reply,
                    "tool_used": session.last_tool_used or tool_used,
                    "latency_ms": latency_ms,
                    "retry_count": session.last_retry_count,
                },
                history_snapshot=history_snapshot,
                agents_audit=session.last_agents_audit,
            )
            session.last_session_log_path = logger.write()

            print(f"\n=== Agent WALL-E Response ===")
            print(f"\n[USER]: {user_input}")
            print(f"\n[AI]: {assistant_reply}")
    finally:
        conn.close()


def _build_tools(
    *,
    session: OrchestratorSession,
    polaris_model,
    conversation_graph,
    rag_pipeline: ContractAnalysisPipeline,
    logger: ConversationSessionLogger,
):
    @tool(description="Run Agent Polaris for non-contract conversation, prompt clarification, or prompt refinement.")
    def run_conversation_graph(user_prompt: str) -> str:
        # directive = run_polaris(polaris_model, user_prompt)
        # session.last_structured_prompt = directive
        # session.last_tool_used = "run_conversation_graph"try
        # session.last_agents_audit = _combine_audits(
        #     _wall_e_tool_audit(
        #         "run_conversation_graph",
        #         {"user_prompt": user_prompt},
        #         {"directive": directive},
        #     )
        # )
        # return directive

        result = conversation_graph.invoke({
            "conversation_history": session.conversation_history,
            "original_user_prompt": user_prompt,
            "evaluator_retry_count": 0,
            "metaprompter_directive": "",
            "production_evaluation_loop": [],
            "contract_info": session.contract_info,
            "exit": False,
            "last_produced_output": "",
        })
        response = result["last_produced_output"]
        session.last_structured_prompt = response
        session.last_tool_used = "run_conversation_graph"
        # DOUBLE CHECK
        session.last_agents_audit = _combine_audits(
            _wall_e_tool_audit(
                "run_conversation_graph",
                {"user_prompt": user_prompt},
                {"response": response},
            ),
            {agent_id: {"tool_call_count": len(result.get("production_evaluation_loop", [])), "tool_calls": result.get("production_evaluation_loop", [])} for agent_id in CONVERSATION_AGENT_IDS},
        )

        return response


    @tool(description="Analyze the contract using the RAG pipeline and return the analysis result.")
    def run_rag_contract_analysis(user_prompt: str) -> str:
        print("Entered rag_contract_analysis tool")
        analysis = rag_pipeline.run(user_prompt)
        session.contract_info = analysis.contract_info
        logger.contract = {
            "contract_id": analysis.contract_info.get("contract_id"),
            "source_type": analysis.contract_info.get("source_type"),
            "hash_sha256": analysis.contract_info.get("hash_sha256"),
        }

        initial_state = {
            "conversation_history": session.conversation_history,
            "original_user_prompt": user_prompt,
            "evaluator_retry_count": 0,
            "metaprompter_directive": "",
            "production_evaluation_loop": [],
            "contract_info": analysis.contract_info,
            "exit": False,
            "last_produced_output": "",
        }
        # final_state = run_conversation_graph(conversation_graph, initial_state)
        # final_output = final_state.get("last_produced_output", "")

        # session.last_structured_prompt = final_state.get("metaprompter_directive") or analysis.structured_prompt
        # session.last_tool_used = "run_rag_contract_analysis"
        # session.last_retry_count = int(final_state.get("evaluator_retry_count", 0))
        session.last_agents_audit = _combine_audits(
            _wall_e_tool_audit(
                "run_rag_contract_analysis",
                {"user_prompt": user_prompt},
                {"status": "completed", "contract_id": analysis.contract_info.get("contract_id")},
            ),
            analysis.agents_audit,
        )

        return analysis.holmes_response

    return [run_conversation_graph, run_rag_contract_analysis]


def print_messages(messages: list, label: str = "") -> None:
    if label:
        print(f"\n=== {label} ===")

    last_human_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        if getattr(messages[idx], "type", None) == "human":
            last_human_idx = idx
            break
    if last_human_idx is None:
        return

    print(f"\n[USER]: {_stringify_message_content(messages[last_human_idx].content)}")

    for message in messages[last_human_idx + 1:]:
        message_type = getattr(message, "type", None)
        if message_type == "ai":
            for tool_call in getattr(message, "tool_calls", None) or []:
                print(f"\n[TOOL CALL]: {tool_call.get('name', 'unknown_tool')}")
                print(f"[TOOL ARGS]: {json.dumps(tool_call.get('args', {}), ensure_ascii=False)}")
            if getattr(message, "content", None):
                print(f"\n[AI]: {_stringify_message_content(message.content)}")
        elif message_type == "tool":
            print(f"\n[TOOL OUTPUT - {getattr(message, 'name', None) or 'tool'}]:")
            print(_stringify_message_content(getattr(message, "content", "")))


def _clear_thread(sqlite_path: Path, thread_id: str) -> None:
    conn = sqlite3.connect(sqlite_path, check_same_thread=False)
    try:
        conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
        conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()


def _history_from_checkpoint(checkpointer: SqliteSaver, thread_config: dict[str, Any]) -> list[dict[str, str]]:
    prior_state = checkpointer.get(thread_config)
    history: list[dict[str, str]] = []
    if not prior_state:
        return history

    for message in prior_state.get("channel_values", {}).get("messages", []):
        message_type = getattr(message, "type", None)
        content = _stringify_message_content(getattr(message, "content", ""))
        if not content:
            continue
        if message_type == "human":
            history.append({"role": "user", "content": content})
        elif message_type == "ai":
            history.append({"role": "assistant", "content": content})
    return history


def _latest_ai_content(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "type", None) == "ai" and getattr(message, "content", None):
            return _stringify_message_content(message.content).strip()
    return ""


def _stringify_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def _new_session_id() -> str:
    return "session_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _wall_e_tool_audit(tool_name: str, args: dict[str, Any], output: Any) -> dict[str, dict[str, Any]]:
    return {
        "agent_wall_e": {
            "tool_call_count": 1,
            "tool_calls": [
                {
                    "tool_name": tool_name,
                    "args": args,
                    "output": output,
                }
            ],
        }
    }


def _combine_audits(*audits: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    combined = empty_agents_audit(CONVERSATION_AGENT_IDS)
    for audit in audits:
        if not audit:
            continue
        for agent_id, payload in audit.items():
            if agent_id not in combined:
                continue
            existing_calls = combined[agent_id].get("tool_calls") or []
            new_calls = payload.get("tool_calls") or []
            calls = existing_calls + new_calls
            combined[agent_id] = {
                "tool_call_count": len(calls),
                "tool_calls": calls,
            }
    return combined
