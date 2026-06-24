# Generative and Agent AI Project

## System Overview

This repository implements an NDA-analysis system across three milestones:

- **Milestone 1**: fine-tuned model inference, playbook mapping, runtrace generation, and baseline metrics.
- **Milestone 2**: retrieval-augmented pipeline with **Vector RAG** and **Graph RAG**, plus agent/tool orchestration.
- **Milestone 3**: multi-agent conversation and contract-analysis flow (WALL-E orchestrator, RAG routing, Holmes analysis), with auditable runtraces and evaluation aggregation.

At a high level, the system ingests an NDA contract, retrieves supporting context (vector or graph), runs agent-driven analysis/classification, maps outputs through playbook rules, and writes standardized runtrace artifacts and metrics.

## Architecture

The end-to-end architecture diagram is available in the repository:

![System Architecture](milestone_2/Agentic%20Architecture%20Requirement/Agentic%20Arch-2.5.png)

## Repository Layout (high level)

- `main.py`: main entrypoint for the milestone 2 runtime pipeline.
- `milestone_1/`: baseline runtrace and evaluation components.
- `milestone_2/`: retrieval + agent runtime pipeline.
- `milestone_3/`: conversation agents, orchestration, and milestone 3 runtrace/metrics pipeline.
- `artifacts/`: runtraces, execution logs, and session logs.
- `Qwen2.5-3B/`: fine-tuned adapter/tokenizer assets.

## Run Instructions

1. (Optional) Run `Qwen2.5-3B_finetuning.ipynb` to fine-tune and export model weights.
2. Install dependencies:
   - `pip install -r requirements.txt`
   - `pip install pinecone` (required for Pinecone-backed vector retrieval)
3. If using Pinecone, set:
   - `export PINECONE_API_KEY=<your_key>`
4. Run the main pipeline:
   - `python3 main.py`
5. Run vector retrieval mode explicitly:
   - `python3 main.py --retrieval-mode=vector`
6. Generate evaluation metrics:
   - `python3 metrics.py`

## Outputs

- `evaluation_metrics.csv`: evaluation output summary.
- `artifacts/runtraces/`, `artifacts/runtraces_ms3/`, `artifacts/runtraces_conversation/`: trace artifacts for contract and conversation flows.
