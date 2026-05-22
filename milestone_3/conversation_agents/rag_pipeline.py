"""Agent Holmes adapter used by the WALL-E orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from milestone_3.analysis_agent.agent_holmes import AgentHolmes, make_tools
from milestone_3.retrieval_types import RetrievalMode
from milestone_3.runtime import RuntimeArgs


@dataclass
class RAGPipelineConfig:
    contract_id: int = 1
    contract_file: str | None = None
    retrieval_mode: RetrievalMode = RetrievalMode.VECTOR
    build_index: bool = False
    eval_split: str = "test"
    retrieval_split: str = "train"
    top_k: int = 5
    per_chunk_min_score: float = 0.5
    per_chunk_high_score: float = 0.8
    per_chunk_max_hits: int = 5


@dataclass
class ContractAnalysisResult:
    contract_info: dict[str, Any]
    agents_audit: dict[str, dict[str, Any]]
    structured_prompt: str
    holmes_response: str


class ContractAnalysisPipeline:
    """Delegates contract-aware analysis to Agent Holmes."""

    def __init__(self, config: RAGPipelineConfig):
        self.config = config

    def run(self, user_prompt: str) -> ContractAnalysisResult:
        if self.config.contract_file:
            raise ValueError("AgentHolmes currently accepts dataset contract IDs, not contract_file input.")

        agent_holmes = self._get_agent_holmes(user_prompt)
        holmes_result = agent_holmes.run_agent(user_prompt)
        print("[DEBUG] Agent Holmes raw result:", holmes_result)
        messages = holmes_result.get("messages", []) if isinstance(holmes_result, dict) else []

        holmes_response = _latest_ai_content(messages)
        tool_payloads = _extract_tool_payloads(messages)
        tool_output = tool_payloads[-1]["output"] if tool_payloads else {}
        structured_prompt = tool_output.get("augmented_prompt", "") if isinstance(tool_output, dict) else ""

        contract_info = {
            "contract_id": f"contractnli_{self.config.eval_split}_{self.config.contract_id:03d}",
            "retrieval_mode": self.config.retrieval_mode.value,
            "relevance_grounding_text": structured_prompt,
            "holmes_response": holmes_response,
            "holmes_tool_output": tool_output,
        }

        agents_audit = {
            "rag_router": {
                "tool_call_count": len(tool_payloads),
                "tool_calls": tool_payloads,
            },
            "agent_holmes": {
                "tool_call_count": 1,
                "tool_calls": [
                    {
                        "tool_name": "holmes_analyze_contract",
                        "args": {
                            "contract_id": contract_info["contract_id"],
                            "user_prompt": user_prompt,
                        },
                        "output": {
                            "response": holmes_response,
                        },
                    }
                ],
            },
        }

        return ContractAnalysisResult(
            contract_info=contract_info,
            agents_audit=agents_audit,
            structured_prompt=structured_prompt,
            holmes_response=holmes_response,
        )

    def _get_agent_holmes(self, user_prompt: str) -> AgentHolmes:
        runtime_args = RuntimeArgs(
            contract_id=self.config.contract_id,
            build_index=self.config.build_index,
            retrieval_mode=self.config.retrieval_mode,
            eval_split=self.config.eval_split,
            retrieval_split=self.config.retrieval_split,
            top_k=self.config.top_k,
            user_prompt=user_prompt,
            per_chunk_min_score=self.config.per_chunk_min_score,
            per_chunk_high_score=self.config.per_chunk_high_score,
            per_chunk_max_hits=self.config.per_chunk_max_hits,
        )

        graph_rag_tool, vector_rag_tool = make_tools(runtime_args)
        selected_tool = {
            RetrievalMode.GRAPH: graph_rag_tool,
            RetrievalMode.VECTOR: vector_rag_tool,
        }[self.config.retrieval_mode]

        return AgentHolmes(runtime_args, selected_tool)


def run_contract_analysis(user_prompt: str, config: RAGPipelineConfig) -> ContractAnalysisResult:
    """One-shot helper for callers that do not need Agent Holmes reuse."""
    return ContractAnalysisPipeline(config).run(user_prompt)


def _latest_ai_content(messages: list[Any]) -> str:
    for message in reversed(messages):
        if getattr(message, "type", None) == "ai" and getattr(message, "content", None):
            return _stringify_message_content(message.content).strip()
    return ""


def _extract_tool_payloads(messages: list[Any]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for message in messages:
        if getattr(message, "type", None) != "tool":
            continue
        content = _stringify_message_content(getattr(message, "content", ""))
        output: Any = content
        try:
            output = json.loads(content)
        except ValueError:
            pass
        payloads.append(
            {
                "tool_name": getattr(message, "name", None) or "rag_retrieve",
                "args": {},
                "output": output,
            }
        )
    return payloads


def _stringify_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    return str(content)
