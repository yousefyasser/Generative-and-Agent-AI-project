"""Session log writer for MS3 conversation runtraces."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from milestone_3.runtrace.runtrace_artifact_helpers import (
    CONVERSATION_AGENT_IDS,
    empty_agents_audit,
    merge_agents_audit,
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ConversationSessionLogger:
    session_id: str
    thread_id: str
    retrieval_mode: str
    output_dir: Path = Path("artifacts/session_logs")
    contract: dict[str, Any] | None = None
    started_at: str = field(default_factory=_iso_now)
    turns: list[dict[str, Any]] = field(default_factory=list)

    def record_turn(
        self,
        *,
        user_prompt: str,
        structured_prompt: str,
        agent_response: dict[str, Any],
        history_snapshot: list[dict[str, str]],
        agents_audit: dict[str, dict[str, Any]] | None,
    ) -> None:
        turn_agents = merge_agents_audit(
            empty_agents_audit(CONVERSATION_AGENT_IDS),
            agents_audit,
            CONVERSATION_AGENT_IDS,
        )
        self.turns.append(
            {
                "turn_index": len(self.turns),
                "thread_id": self.thread_id,
                "user_prompt": user_prompt,
                "structured_prompt": structured_prompt,
                "agent_response": agent_response,
                "history_snapshot": history_snapshot,
                "agents_audit": turn_agents,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "thread_id": self.thread_id,
            "started_at": self.started_at,
            "ended_at": _iso_now(),
            "retrieval_mode": self.retrieval_mode,
            "contract": self.contract,
            "turns": self.turns,
        }

    def write(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{self.session_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path
