# Generative-and-Agent-AI-project

After authorizing github with collab, 
To open fine-tuning notebok, go to google collab, file>open>github>repo_dir>the notebook

## Project Outline (Structured for Milestone 1)

### 1) Milestone 1 Goal
Build a **reliable baseline NDA review system** using **QLoRA fine-tuning** on the official ContractNLI dataset, with:
- label prediction for all 17 hypotheses (H01-H17),
- evidence-grounded outputs,
- deterministic playbook decisions,
- schema-valid RunTrace logging.

### 2) Scope and Constraints
- Dataset source: **official ContractNLI only**.
- Fixed hypothesis set: **17 per contract**.
- Label set: `ENTAILED`, `CONTRADICTED`, `NOT_MENTIONED`.
- Use and keep consistent across milestones:
  - selected Milestone 1 evaluation split,
  - base model choice,
  - playbook-driven deterministic mapping.

### 3) Required Inputs
- `ContractNLI` fields:
  - `text`
  - `spans`
  - `annotation_sets[0].annotations`
  - `labels`
- Project resources:
  - `artifacts/playbook.yaml`
  - `artifacts/runtrace_ms1.schema.json`
  - selected Milestone 1 evaluation split

### 4) System Pipeline (Milestone 1)
1. **Data loading & preprocessing**
   - Parse contracts, hypotheses, gold labels, and canonical spans.
2. **Model training (QLoRA)**
   - 4-bit quantization + LoRA adapters.
   - Document reproducible hyperparameters/config.
3. **Inference routine**
   - For each contract, iterate `H01..H17`.
   - Predict one label per hypothesis.
   - Attach supporting evidence spans (`char_start`, `char_end`, `quote`).
4. **Deterministic playbook layer**
   - Map `(hypothesis_id, label)` via playbook rules (`label_to_status`, defaults, overrides).
   - Output standardized risk/action fields.
5. **RunTrace generation**
   - Emit per-contract trace conforming to schema.
   - Include fields needed for grading metrics.
6. **Evaluation aggregation**
   - Compute aggregate metrics and produce final milestone CSV.

### 5) Output Contract (Per Hypothesis)
- `label`: `ENTAILED | CONTRADICTED | NOT_MENTIONED`
- `evidence`: one or more span refs with:
  - `char_start`
  - `char_end`
  - `quote`
- playbook-derived fields:
  - criticality
  - severity
  - action
  - template/rationale outputs

### 6) Evaluation Metrics
- **Label Accuracy**
- **Groundedness (Evidence Compliance Rate)**
  - evidence required when label is `ENTAILED` or `CONTRADICTED`;
  - empty evidence allowed for `NOT_MENTIONED`.
- **Quote-Integrity Pass Rate**
  - all reported quotes must match canonical referenced text.
- **Average Latency (ms)**
  - measured per contract from hypothesis processing start to final outputs + RunTrace write.

### 7) Required Deliverables (Milestone 1)
- Model/training/inference code.
- Reproducible run instructions.
- One final evaluation CSV with columns:
  - `label_accuracy`
  - `groundedness`
  - `quote_integrity_pass_rate`
  - `avg_latency_ms`
  - `evaluation_timestamp`
- One RunTrace file for the submitted evaluation run.
- Playbook file used in evaluation.
- Team contribution markdown file.

### 8) Team Execution Structure
- Assign clear ownership:
  - model fine-tuning,
  - playbook mapping,
  - runtrace generation,
  - metric evaluation,
  - integration/reproducibility.
- Track member responsibilities in `contributions.md`.
