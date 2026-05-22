# Milestone 3 — Runtrace mapping and metrics

This folder implements **your Milestone 3 deliverable only**: mapping pipeline execution into auditable runtraces (contract + conversation) and producing the final evaluation CSV that compares frozen Milestone 1 metrics with freshly aggregated Milestone 3 metrics.

It does **not** implement agents, RAG, Holmes, the CLI conversation loop, or Milestone 1 fine-tuning. Those live elsewhere in the repo; this code **consumes** their outputs and writes standardized trace files.

The layout mirrors Milestone 1 under `milestone_1/runtrace/`:

| Milestone 1 | Milestone 3 (`milestone_3/runtrace/`) |
|-------------|--------------------------------------|
| `runtrace_config.py` | `runtrace_config.py` |
| `runtrace_artifact_helpers.py` | `runtrace_artifact_helpers.py` |
| `runtrace_builder_core.py` | `runtrace_builder_core.py` |
| `runtrace_builder.py` | `runtrace_builder.py` |
| `generate_runtrace.py` | `generate_runtrace.py` |
| `runtrace_metrics.py` | `runtrace_metrics.py` |
| — | `runtrace_builder_conversation.py` (session traces) |

Schema basis: `milestone_2/playbook & runtrace/runtrace_ms2.schema.json`, plus an extra top-level **`agents_audit`** block (tool name, args, output, and count per agent) required by Milestone 3 section 3h.

---

## End-to-end workflow

```text
[Teammates: MAS pipeline run]
        │
        ├─► artifacts/execution_logs/contract_XXX.json   (optional, real tool calls)
        ├─► milestone_3/conversation_agents/artifacts/session_logs/session_*.json
        │       (teammate conversation runs — merged into contract agents_audit by contract_id)
        │
        ▼
artifacts/runtraces/contract_XXX_runtrace.json          (MS1-format source, read-only input)
        │
        ▼  python -m milestone_3.runtrace.generate_runtrace contract ...
        │
artifacts/runtraces_ms3/contract_XXX_runtrace.json      (MS3 deliverable, one per contract)
artifacts/runtraces_ms3/all_contracts_runtraces.json    (combined array for convenience)

[Teammates: conversation session]
        │
        ▼
milestone_3/conversation_agents/artifacts/session_logs/session_<timestamp>.json
        │
        ├─► python -m milestone_3.runtrace.generate_runtrace conversation-all ...
        │       (batch: all session logs → conversation runtraces)
        └─► python -m milestone_3.runtrace.generate_runtrace conversation --session-log ...
        │
artifacts/runtraces_conversation/<session_id>_runtrace.json

[Evaluation]
artifacts/runtraces_ms3/contract_*_runtrace.json
        │
        ▼  python -m milestone_3.runtrace.runtrace_metrics
        │
evaluation_metrics.csv   (row MS1 = frozen, row MS3 = computed)
```

---

## File-by-file reference

### `milestone_3/runtrace/runtrace_config.py`

Constants and configuration:

- `SCHEMA_VERSION` (`2.0-ms2`) for contract traces
- `CONVERSATION_SCHEMA_VERSION` (`2.0-ms2-conversation`) for session traces
- Default retrieval settings (`vector`, `train` split, `top_k=5`)
- `HYPOTHESES_PER_CONTRACT = 17`
- **`MS1_EVALUATION_BASELINE`**: frozen Milestone 1 metrics from the original `evaluation_metrics.csv` (commit `5862f4c`). These values are **never** recomputed from runtrace files during MS3 evaluation.

### `milestone_3/runtrace/runtrace_artifact_helpers.py`

Shared helpers (same role as MS1 `runtrace_artifact_helpers.py`):

- **`ToolCallRecord` / `AgentAudit`**: dataclasses for per-agent tool call auditing
- **`CONTRACT_AGENT_IDS` / `CONVERSATION_AGENT_IDS`**: `agent_wall_e`, `agent_polaris`, `rag_router`, `agent_holmes`, `agent_dumbledore`, `agent_dredd` (aligned with `milestone_2/playbook & runtrace/playbook_ms2.yml`)
- **`empty_agents_audit` / `merge_agents_audit`**: build or merge `agents_audit` payloads
- **`load_json` / `write_json`**: read/write trace JSON
- **`write_ms3_contract_runtraces`**: batch loop over `contract_*_runtrace.json` in a source directory; optionally merges **`session_logs_dir`** and **`execution_logs_dir`** into `agents_audit`, then writes output + `all_contracts_runtraces.json`
- **`write_all_conversation_runtraces_from_session_logs`**: batch over `session_*.json`
- **`write_conversation_runtrace_from_session_log`**: load session log → build conversation trace → write one file

### `milestone_3/runtrace/session_log_loader.py`

Loads teammate session logs and maps them into execution-log shape for contract runtraces:

- **`DEFAULT_SESSION_LOGS_DIR`**: `milestone_3/conversation_agents/artifacts/session_logs`
- **`stem_to_contract_id` / `contract_id_to_stem`**: `contract_000` ↔ `contractnli_test_001`
- **`execution_log_for_contract_stem`**: merge all sessions for one contract into one `agents_audit` payload
- Session logs are filtered to **contract analysis only**: `rag_router`, `agent_holmes`, and WALL-E `run_rag_contract_analysis` / `CONTRACT_ANALYSIS_PIPELINE` calls. Polaris/Dumbledore/DREDD conversation tools are not copied into contract `agents_audit`.
- Synthesized placeholders (when no log) cover only RAG + Holmes; Polaris/Dumbledore/DREDD remain at `tool_call_count: 0`.

### `milestone_3/runtrace/runtrace_builder_core.py`

Core contract runtrace mapping (same role as MS1 `runtrace_builder_core.py`):

- Takes a **source trace** (typically MS1 `1.0-ms1` format from `artifacts/runtraces/`) plus an optional **execution log**
- Produces one **MS3 contract runtrace** with:
  - `schema_version: 2.0-ms2`
  - `run.framework: multi_agent_pipeline`, `run.retrieval_mode`
  - `retrieval_context` (vector/graph backend metadata)
  - `conversation_turn` (batch-mode placeholder or from execution log)
  - **`agents_audit`**: per-agent `tool_call_count` and `tool_calls[]` with `tool_name`, `args`, `output`
  - Upgraded **`hypothesis_traces[].steps`**: `retrieve_context` → `agent_holmes_relevance` → `nli_infer` → `playbook_map` (contract analysis = RAG + Holmes only)
  - Extended **`metrics`**: `retrieval_latency_ms`, `conversation_turns`, `dredd_retry_total`
- If no execution log is provided, synthesizes RAG + Holmes placeholders only; Polaris/Dumbledore/DREDD stay at zero tool calls

### `milestone_3/runtrace/runtrace_builder_conversation.py`

Builds **one runtrace per conversation session**:

- Input: `session_log` JSON (see template below)
- Output structure: `session`, `contract` (optional ref), `playbook`, `turns[]` (each with `conversation_turn` + per-turn `agents_audit`), session-level `agents_audit`, `run_validations`

### `milestone_3/runtrace/runtrace_builder.py`

Thin orchestrator module that re-exports the public API (`build_contract_runtrace`, `build_conversation_runtrace`, batch writers) for imports from other packages.

### `milestone_3/runtrace/generate_runtrace.py`

CLI entrypoint (same role as MS1 `generate_runtrace.py`):

| Subcommand | Purpose |
|------------|---------|
| `contract` | Map all `contract_*_runtrace.json` from `--source-dir` into `--output-dir` (merges session logs by default) |
| `conversation` | Build one session runtrace from `--session-log` |
| `conversation-all` | Build conversation runtraces for every `session_*.json` in `--session-logs-dir` |

### `milestone_3/runtrace/runtrace_metrics.py`

Metrics aggregation (same role as MS1 `runtrace_metrics.py`, extended for comparison):

- Loads **only** MS3 contract runtraces from `--ms3-source` (per-file `contract_*_runtrace.json`; ignores `all_contracts_runtraces.json` when loading from a directory)
- Computes the same four Milestone 1 metrics: label accuracy, groundedness, quote-integrity pass rate, average latency
- Writes **`evaluation_metrics.csv`** with two rows:
  - **MS1**: frozen baseline from `runtrace_config.py`
  - **MS3**: freshly aggregated from MS3 runtraces

Root **`metrics.py`** is unchanged and still evaluates Milestone 1 only; use **`runtrace_metrics.py`** for the final MS1+MS3 deliverable CSV.

### `milestone_3/runtrace/__init__.py`

Package exports: `build_contract_runtrace`, `build_conversation_runtrace`.

### Input templates (not Python; for teammates)

| Path | Purpose |
|------|---------|
| `artifacts/execution_logs/contract_000.json.example` | Shape of per-contract execution log (`agents_audit`, `retrieval_context`, `per_hypothesis`) |
| `artifacts/session_logs/example_session.json.example` | Example session log shape (repo root; optional) |
| `milestone_3/conversation_agents/artifacts/session_logs/session_*.json` | **Primary input** — real logs from the conversation team |

### Other folders under `milestone_3/` (not this deliverable)

`milestone_3/conversation_agents/` is owned by the conversation/RAG teammates (orchestrator, `rag_pipeline.py`, Holmes tools). Your runtrace code **reads** their outputs under `milestone_3/conversation_agents/artifacts/session_logs/` and does not modify their Python modules.

---

## Commands and output locations

Run all commands from the **repository root**:

```powershell
cd c:\Users\tefah\OneDrive\Desktop\Github\Generative-and-Agent-AI-project
```

### 1. Generate MS3 contract runtraces (one file per contract)

Maps existing source traces into MS3 format. **Does not re-run or overwrite Milestone 1** `artifacts/runtraces/`; it only reads them.

```powershell
python -m milestone_3.runtrace.generate_runtrace contract `
  --source-dir artifacts/runtraces `
  --output-dir artifacts/runtraces_ms3 `
  --execution-logs-dir artifacts/execution_logs `
  --session-logs-dir milestone_3/conversation_agents/artifacts/session_logs `
  --retrieval-mode vector
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--source-dir` | `artifacts/runtraces` | Input MS1-format traces (read-only) |
| `--output-dir` | `artifacts/runtraces_ms3` | MS3 contract traces (write here) |
| `--execution-logs-dir` | `artifacts/execution_logs` | Optional per-contract execution logs; skipped if folder missing |
| `--session-logs-dir` | `milestone_3/conversation_agents/artifacts/session_logs` | Teammate session logs; merged by `contract_id` into `agents_audit` |
| `--retrieval-mode` | `vector` | `vector` or `graph` when log omits mode |

Contracts with matching session logs (e.g. `contractnli_test_002` → `contract_001`) get real RAG/Holmes tool calls (`vector_rag` / `holmes_analyze_contract`, etc.). Polaris/Dumbledore/DREDD stay empty on the contract-analysis path. Contracts with no session still get synthesized RAG + Holmes placeholders only.

**Outputs:**

| File | Description |
|------|-------------|
| `artifacts/runtraces_ms3/contract_000_runtrace.json` … `contract_103_runtrace.json` | One MS3 runtrace per test-split contract (104 files) |
| `artifacts/runtraces_ms3/all_contracts_runtraces.json` | JSON array of all contract traces (for bundling/zip) |

**Zip for submission (contract traces only):**

```powershell
Compress-Archive -Path artifacts\runtraces_ms3\contract_*_runtrace.json -DestinationPath runtraces_ms3_contracts.zip
```

### 2. Generate conversation session runtraces

**Batch (recommended)** — all teammate logs under `milestone_3/conversation_agents/artifacts/session_logs/`:

```powershell
python -m milestone_3.runtrace.generate_runtrace conversation-all
```

**Single session:**

```powershell
python -m milestone_3.runtrace.generate_runtrace conversation `
  --session-log milestone_3/conversation_agents/artifacts/session_logs/session_20260522_151024.json
```

For a local test without teammate logs, copy the repo example:

```powershell
Copy-Item artifacts\session_logs\example_session.json.example artifacts\session_logs\example_session.json

python -m milestone_3.runtrace.generate_runtrace conversation `
  --session-log artifacts/session_logs/example_session.json
```

Optional explicit output path:

```powershell
python -m milestone_3.runtrace.generate_runtrace conversation `
  --session-log artifacts/session_logs/example_session.json `
  --output artifacts/runtraces_conversation/my_session_runtrace.json
```

**Outputs:**

| File | Description |
|------|-------------|
| `artifacts/runtraces_conversation/<session_id>_runtrace.json` | Default path (`session_id` from the log) |
| Custom path | If `--output` is set |

**Zip conversation traces:**

```powershell
Compress-Archive -Path artifacts\runtraces_conversation\*_runtrace.json -DestinationPath runtraces_conversation.zip
```

### 3. Evaluate metrics (final CSV)

Aggregates **only** MS3 runtraces. MS1 numbers are the frozen baseline, not recomputed.

```powershell
python -m milestone_3.runtrace.runtrace_metrics `
  --ms3-source artifacts/runtraces_ms3 `
  --output-csv evaluation_metrics.csv
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--ms3-source` | `artifacts/runtraces_ms3` | Directory of MS3 `contract_*_runtrace.json` or a single combined JSON file |
| `--output-csv` | `evaluation_metrics.csv` | Final evaluation CSV at repo root |

**Output:**

| File | Description |
|------|-------------|
| `evaluation_metrics.csv` | Two rows: `MS1` (frozen) and `MS3` (computed from `artifacts/runtraces_ms3/`) |

Example content:

```csv
milestone,label_accuracy,groundedness,quote_integrity_pass_rate,avg_latency_ms,evaluation_timestamp
MS1,0.461502,0.894309,0.05165,1988.59,2026-04-10T20:14:03.852499Z
MS3,<computed>,<computed>,<computed>,<computed>,<current UTC timestamp>
```

---

## Recommended order for submission

1. Teammates finish MS3 pipeline runs and (optionally) drop execution logs into `artifacts/execution_logs/`.
2. Run **contract** `generate_runtrace` → `artifacts/runtraces_ms3/`.
3. After conversation testing, export session logs → run **conversation** `generate_runtrace` → `artifacts/runtraces_conversation/`.
4. Run **`runtrace_metrics.py`** → `evaluation_metrics.csv`.
5. Zip `artifacts/runtraces_ms3/contract_*_runtrace.json` and `artifacts/runtraces_conversation/*_runtrace.json` for the runtrace deliverable.

---

## Integration notes for teammates

**Contract pipeline** should emit `artifacts/execution_logs/contract_<index>.json` with:

- `retrieval_mode`, `retrieval_context`, `retrieval_latency_ms`
- `agents_audit`: each agent with `tool_calls: [{ tool_name, args, output }]` and implicit count
- Optional `per_hypothesis`: `{ "H01": { "retry_count", "holmes_re_invoked", "agents_audit" } }`

**Conversation pipeline** should emit `artifacts/session_logs/<session_id>.json` with:

- `session_id`, `thread_id`, timestamps, `retrieval_mode`
- `turns[]` with `user_prompt`, `structured_prompt`, `agent_response`, `agents_audit` per turn

When those logs exist, re-run the **contract** or **conversation** `generate_runtrace` commands; tool calls in the written runtraces will reflect real execution instead of placeholders.

---

## Troubleshooting (for teammates)

Share this section when someone cannot run the runtrace scripts.

### 1. `ModuleNotFoundError: No module named 'milestone_3'`

**Cause:** Running the `.py` file as a script from the wrong folder, or not from the repo root.

**Fix (pick one):**

```powershell
cd c:\Users\<you>\...\Generative-and-Agent-AI-project   # repo root — required

# Option A (recommended)
python -m milestone_3.runtrace.generate_runtrace contract
python -m milestone_3.runtrace.runtrace_metrics

# Option B (also works after latest bootstrap fix)
python milestone_3/runtrace/generate_runtrace.py contract
python milestone_3/runtrace/runtrace_metrics.py
```

Do **not** run from inside `milestone_3/runtrace/` unless you use `-m` from the repo root.

### 2. `FileNotFoundError: No contract_*_runtrace.json` or empty output

**Cause:** Missing input traces or wrong `--source-dir` / `--ms3-source`.

**Fix:**

- Contract mapping needs **`artifacts/runtraces/contract_000_runtrace.json`** (and siblings). Pull latest repo or generate MS1 traces first (other teammate).
- Metrics needs **`artifacts/runtraces_ms3/`** after running the **contract** command above.

### 3. `ValueError: hypothesis_count is X, expected 17`

**Cause:** A runtrace file is incomplete or corrupted.

**Fix:** Regenerate that contract’s source trace or execution log; each contract must have exactly 17 hypothesis entries in `metrics.hypothesis_count`.

### 4. `session_log.turns must contain at least one turn`

**Cause:** Conversation session JSON is empty or missing `turns`.

**Fix:** Use `artifacts/session_logs/example_session.json.example` as a template; copy to `example_session.json` and fill in at least one turn.

### 5. Wrong working directory → outputs not where expected

All paths are relative to the **repository root**. If they run from another folder, outputs land in the wrong place or inputs are not found.

```powershell
cd <path-to>\Generative-and-Agent-AI-project
python -m milestone_3.runtrace.generate_runtrace contract
# Expect: artifacts\runtraces_ms3\contract_000_runtrace.json
```

### 6. Still stuck?

Ask them to paste the **full terminal error** and the **exact command** they ran. You need:

1. Command line (copy/paste)
2. Current directory (`pwd` / `cd`)
3. Whether `artifacts/runtraces/` exists and roughly how many `contract_*_runtrace.json` files are present

---

## What was intentionally not changed

- `artifacts/runtraces/` (Milestone 1 traces) — read-only input for mapping
- Root `metrics.py` — Milestone 1-only evaluation script
- `milestone_1/runtrace/*` — unchanged
- Agent / RAG / playbook implementation code — owned by other milestone owners
