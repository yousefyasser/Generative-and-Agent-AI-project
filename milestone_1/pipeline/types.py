"""
types.py
--------
Shared dataclasses that flow through the entire MS1 pipeline.
Every method signature uses these types as inputs and outputs —
no raw dicts cross module boundaries.

Hierarchy
---------
ContractNLIEntry          raw dataset record (one NDA)
  └─ ContractChunk        a single text span (chunk_id, text, char_start/end)
  └─ GoldAnnotation       gold label + evidence span IDs for one hypothesis

NLIPrediction             model output for one (contract, hypothesis) pair
  └─ EvidenceSpan         a quoted passage with char coordinates

PlaybookDecision          deterministic policy output for one prediction

HypothesisResult          merged: prediction + playbook decision (one row)

ContractResult            all 17 HypothesisResults for one contract + latency

RunMetrics                aggregate numbers across all evaluated contracts
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ──────────────────────────────────────────────────────────────────────────────
# Enumerations
# ──────────────────────────────────────────────────────────────────────────────

class NLILabel(str, Enum):
    ENTAILED      = "ENTAILED"
    CONTRADICTED  = "CONTRADICTED"
    NOT_MENTIONED = "NOT_MENTIONED"


class RiskSeverity(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"


class ReviewAction(str, Enum):
    ACCEPT    = "ACCEPT"
    CLARIFY   = "CLARIFY"
    NEGOTIATE = "NEGOTIATE"
    ESCALATE  = "ESCALATE"


class Criticality(str, Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"


# ──────────────────────────────────────────────────────────────────────────────
# Dataset / input layer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ContractChunk:
    """
    One text window extracted from a contract.

    Produced by: DataLoader.load_contract()
    Consumed by: NLIModel.predict()
    """
    chunk_id:   str    # e.g. "contract_42_chunk_003"
    text:       str    # the raw contract text for this window
    char_start: int    # byte offset in the full contract text
    char_end:   int    # byte offset (exclusive) in the full contract text
    page:       Optional[int]         = None  # 1-indexed, if available
    section_path: Optional[str]       = None  # e.g. "§3.2 Obligations"


@dataclass
class GoldAnnotation:
    """
    Ground-truth label and evidence for one (contract, hypothesis) pair.

    Produced by: DataLoader.load_annotations()
    Consumed by: Evaluator.score_prediction()
    """
    hypothesis_id:  str       # "H01" … "H17"
    gold_label:     NLILabel
    evidence_span_ids: list[str] = field(default_factory=list)
    # ^ references into the dataset's canonical span list


@dataclass
class ContractNLIEntry:
    """
    One NDA from the ContractNLI dataset, fully loaded.

    Produced by: DataLoader.load_entry()
    Consumed by: Pipeline.run_contract()
    """
    contract_id:  str
    source_name:  str            # original filename or dataset key
    full_text:    str            # complete raw contract text
    hash_sha256:  str            # SHA-256 of full_text UTF-8 bytes
    chunks:       list[ContractChunk]
    annotations:  list[GoldAnnotation]   # one per hypothesis (17 total)
    source_type:  str = "txt"    # "txt" | "pdf" | "docx" | "unknown"
    language:     str = "en"


# ──────────────────────────────────────────────────────────────────────────────
# Model output layer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EvidenceSpan:
    """
    A single piece of supporting (or counter) evidence extracted from the contract.

    Produced by: NLIModel.predict()
    Consumed by: the deterministic playbook stage and RunTraceBuilder.build_trace()
    """
    chunk_id:        str    # which chunk this quote came from
    quote:           str    # verbatim text from the contract
    relevance_score: float  # 0.0–1.0
    char_start:      Optional[int] = None
    char_end:        Optional[int] = None


@dataclass
class NLIPrediction:
    """
    The raw output of the NLI model for one (contract, hypothesis) pair.

    Produced by: NLIModel.predict()
    Consumed by: the deterministic playbook stage
    """
    hypothesis_id:    str
    hypothesis_text:  str
    predicted_label:  NLILabel
    confidence:       float              # 0.0–1.0 softmax probability
    supporting_evidence: list[EvidenceSpan] = field(default_factory=list)
    counter_evidence:    list[EvidenceSpan] = field(default_factory=list)
    latency_ms:       float = 0.0        # wall-clock for this single inference


# ──────────────────────────────────────────────────────────────────────────────
# Playbook / policy layer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PlaybookDecision:
    """
    Deterministic policy output derived from playbook.yaml for one prediction.

    Produced by: the deterministic playbook stage
    Consumed by: HypothesisResult, RunTraceBuilder
    """
    hypothesis_id:      str
    status:             str          # "satisfied" | "conflict" | "missing"
    severity:           RiskSeverity
    recommended_action: ReviewAction
    criticality:        Criticality
    rationale:          str          # filled template from playbook rationale_templates
    playbook_rule_ids:  list[str]    # e.g. ["H04", "global_defaults"]
    negotiation_notes:  Optional[str]  = None
    suggested_redline:  Optional[str]  = None


# ──────────────────────────────────────────────────────────────────────────────
# Merged result layer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class HypothesisResult:
    """
    Combined output for one (contract, hypothesis) pair:
    prediction + policy decision + compliance flags.

    Produced by: Pipeline.run_hypothesis()
    Consumed by: ContractResult, RunTraceBuilder, Evaluator
    """
    hypothesis_id:   str
    gold_label:      NLILabel       # from dataset annotations
    prediction:      NLIPrediction
    decision:        PlaybookDecision

    # compliance flags ─────────────────────────────────────────────────────────
    # True iff predicted label ∈ {ENTAILED, CONTRADICTED}
    compliant_evidence_required: bool
    # True iff every evidence quote exactly matches the referenced span text
    quote_integrity_pass:        bool

    latency_ms: float  # wall-clock for this hypothesis end-to-end


@dataclass
class ContractResult:
    """
    All 17 HypothesisResults for a single contract run.

    Produced by: Pipeline.run_contract()
    Consumed by: RunTraceBuilder, Evaluator
    """
    contract_id:        str
    hypothesis_results: list[HypothesisResult]   # always exactly 17
    contract_latency_ms: float   # wall-clock from first hypothesis to RunTrace write


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation / metrics layer
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class HypothesisMetrics:
    """
    Per-hypothesis correctness flags used to aggregate run-level metrics.

    Produced by: Evaluator.score_hypothesis()
    Consumed by: Evaluator.aggregate()
    """
    hypothesis_id:         str
    correct:               bool   # predicted_label == gold_label
    compliant:             bool   # evidence present when required
    quote_integrity_pass:  bool
    latency_ms:            float


@dataclass
class RunMetrics:
    """
    Aggregate metrics across all evaluated contracts, matching the final CSV schema.

    Produced by: Evaluator.aggregate()
    Consumed by: CSVWriter.write_final_csv()

    Equations (from project spec):
      label_accuracy          = Σ correct_i  / N_total
      groundedness            = Σ compliant_i / N_total
      quote_integrity_pass_rate = Σ qi_pass_i / N_total
      avg_latency_ms          = Σ contract_latency_c / N_contracts
    """
    hypothesis_count:          int    # always 17 per contract
    correct_count:             int
    compliant_count:           int
    quote_integrity_count:     int

    label_accuracy:            float  # [0, 1]
    groundedness_rate:         float  # [0, 1]
    quote_integrity_rate:      float  # [0, 1]
    avg_latency_ms:            float

    label_counts: dict[str, int] = field(
        default_factory=lambda: {"ENTAILED": 0, "CONTRADICTED": 0, "NOT_MENTIONED": 0}
    )
    # optional confusion matrix: keys like "ENTAILED->NOT_MENTIONED"
    confusion_counts: dict[str, int] = field(default_factory=dict)
    evaluation_timestamp: str = ""   # ISO-8601, filled at write time