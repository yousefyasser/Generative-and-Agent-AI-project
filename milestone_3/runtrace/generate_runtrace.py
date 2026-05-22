"""
generate_runtrace.py
--------------------
CLI entrypoint for Milestone 3 runtrace generation (contract + conversation).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow: python milestone_3/runtrace/generate_runtrace.py ...  (without -m)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from milestone_3.runtrace.runtrace_artifact_helpers import (
    write_all_conversation_runtraces_from_session_logs,
    write_conversation_runtrace_from_session_log,
    write_ms3_contract_runtraces,
)
from milestone_3.runtrace.session_log_loader import DEFAULT_SESSION_LOGS_DIR


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Milestone 3 runtraces (contract mapping + conversation sessions).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    contract_parser = sub.add_parser(
        "contract",
        help="Map source contract traces into MS3 format (2.0-ms2 + agents_audit).",
    )
    contract_parser.add_argument(
        "--source-dir",
        default="artifacts/runtraces",
        help="Input directory with per-contract source traces (read-only).",
    )
    contract_parser.add_argument(
        "--output-dir",
        default="artifacts/runtraces_ms3",
        help="Output directory for MS3 contract runtraces.",
    )
    contract_parser.add_argument(
        "--execution-logs-dir",
        default="artifacts/execution_logs",
        help="Optional per-contract execution logs (agents_audit / tool_calls).",
    )
    contract_parser.add_argument(
        "--session-logs-dir",
        default=str(DEFAULT_SESSION_LOGS_DIR),
        help="Conversation session logs from milestone_3/conversation_agents (used for agents_audit).",
    )
    contract_parser.add_argument(
        "--retrieval-mode",
        choices=["vector", "graph"],
        default="vector",
    )

    conv_parser = sub.add_parser(
        "conversation",
        help="Build one conversation-session runtrace from a session log JSON.",
    )
    conv_parser.add_argument("--session-log", required=True)
    conv_parser.add_argument("--output", default=None)

    conv_all_parser = sub.add_parser(
        "conversation-all",
        help="Build conversation runtraces for every session log in a directory.",
    )
    conv_all_parser.add_argument(
        "--session-logs-dir",
        default=str(DEFAULT_SESSION_LOGS_DIR),
    )
    conv_all_parser.add_argument(
        "--output-dir",
        default="artifacts/runtraces_conversation",
    )

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    root = _repo_root()

    if args.command == "contract":
        source_dir = root / args.source_dir
        output_dir = root / args.output_dir
        exec_dir = root / args.execution_logs_dir
        exec_path = exec_dir if exec_dir.exists() else None
        session_dir = root / args.session_logs_dir
        session_path = session_dir if session_dir.exists() else None

        written = write_ms3_contract_runtraces(
            source_traces_dir=source_dir,
            output_dir=output_dir,
            execution_logs_dir=exec_path,
            session_logs_dir=session_path,
            retrieval_mode=args.retrieval_mode,
        )
        print(f"Wrote {len(written)} file(s) under {output_dir}")
        if session_path:
            print(f"Session logs used from: {session_path}")
        else:
            print(f"Warning: session logs dir not found: {session_dir}")

    elif args.command == "conversation":
        session_log_path = Path(args.session_log)
        if not session_log_path.is_absolute():
            session_log_path = root / session_log_path

        if args.output:
            output_path = Path(args.output)
            if not output_path.is_absolute():
                output_path = root / output_path
        else:
            payload = json.loads(session_log_path.read_text(encoding="utf-8"))
            session_id = payload.get("session_id", session_log_path.stem)
            output_path = root / "artifacts" / "runtraces_conversation" / f"{session_id}_runtrace.json"

        out = write_conversation_runtrace_from_session_log(session_log_path, output_path)
        print(f"Conversation runtrace written to: {out}")

    elif args.command == "conversation-all":
        session_dir = root / args.session_logs_dir
        output_dir = root / args.output_dir
        written = write_all_conversation_runtraces_from_session_logs(session_dir, output_dir)
        print(f"Wrote {len(written)} conversation runtrace(s) under {output_dir}")


if __name__ == "__main__":
    main()
