"""
pipeline.py
-----------
Top-level orchestrator for the MS1 single-model pipeline.

Wires DataLoader → NLIModel → PlaybookMapper → RunTraceBuilder → Evaluator
in the correct order, respecting the latency measurement points required
by the spec.

This is the only module that knows the full execution order. Every other
module is stateless or self-contained.

Public API
----------
Pipeline(config: PipelineConfig) -> Pipeline
Pipeline.run_contract(entry: ContractNLIEntry) -> ContractResult
Pipeline.run_split(entries: list[ContractNLIEntry],
                   output_dir: str) -> RunMetrics
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipeline.types import (
    ContractNLIEntry, ContractResult, HypothesisResult,
    NLIPrediction, PlaybookDecision, NLILabel,
)
from pipeline.nli_model import NLIModel, InferenceRequest
from playbook.playbook_mapper import PlaybookMapper
from runtrace.runtrace_builder import RunTraceBuilder, RunConfig
from evaluation.evaluator import Evaluator


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """
    All configuration needed to run the full MS1 pipeline.

    Fields
    ------
    checkpoint_dir : str
        Path to the fine-tuned model checkpoint (passed to NLIModel.load).
    playbook_path  : str
        Path to playbook.yaml (passed to PlaybookMapper.from_yaml).
    output_dir     : str
        Directory where RunTrace files and the evaluation CSV are written.
    run_config     : RunConfig
        Static run metadata embedded in every RunTrace.
    hypotheses     : list[dict]
        The 17 hypothesis dicts from playbook.yaml:
          [ { "hypothesis_id": "H01", "hypothesis_text": "...", ... }, … ]
        Populated automatically when from_playbook() is called.
    batch_size     : int
        Number of (contract, hypothesis) pairs to infer in one model call.
        1 = sequential (safe default); >1 requires GPU.
    """
    checkpoint_dir: str
    playbook_path:  str
    output_dir:     str
    run_config:     RunConfig
    hypotheses:     list[dict[str, str]] = field(default_factory=list)
    batch_size:     int = 1


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────

class Pipeline:
    """
    Orchestrates the end-to-end MS1 evaluation loop.

    Attributes
    ----------
    config          : PipelineConfig
    model           : NLIModel     (loaded lazily on first run_contract call)
    playbook_mapper : PlaybookMapper
    trace_builder   : RunTraceBuilder
    evaluator       : Evaluator
    """

    def __init__(self, config: PipelineConfig):
        self.config          = config
        self.model           = None          # loaded lazily
        self.playbook_mapper = PlaybookMapper.from_yaml(config.playbook_path)
        self.trace_builder   = RunTraceBuilder(
            run_config=config.run_config,
            playbook_mapper=self.playbook_mapper,
        )
        self.evaluator = Evaluator()

    # ──────────────────────────────────────────────────────────────────────────
    # Primary: single contract
    # ──────────────────────────────────────────────────────────────────────────

    def run_contract(self, entry: ContractNLIEntry) -> ContractResult:
        """
        Run the full MS1 pipeline for one contract.

        Input
        -----
        entry : ContractNLIEntry
            A loaded contract with chunks and gold annotations.

        Output
        ------
        ContractResult
            All 17 HypothesisResults and the total contract latency.

        Execution order
        ---------------
        1. Lazy-load model if not yet loaded.
        2. Start wall-clock timer (t0).
        3. For each hypothesis H01–H17:
           a. Build InferenceRequest from entry.chunks + hypothesis metadata.
           b. Call model.predict() (or batch it — see batch_size).
           c. Call playbook_mapper.apply(prediction) → PlaybookDecision.
           d. Compute compliance flags (compliant_evidence_required,
              quote_integrity_pass).
           e. Build HypothesisResult.
        4. Stop wall-clock timer; record contract_latency_ms.
        5. Return ContractResult.

        Notes
        -----
        - Latency is measured from the start of step 3 to the end of step 4,
          inclusive of the RunTrace write (as required by the spec:
          "measured from the start of hypothesis processing to final outputs
           plus RunTrace write").
        - run_hypothesis() handles steps 3a–3e for a single hypothesis.
        - Raises RuntimeError if len(entry.annotations) != 17.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Primary: full split
    # ──────────────────────────────────────────────────────────────────────────

    def run_split(
        self,
        entries:    list[ContractNLIEntry],
        output_dir: str | Path | None = None,
    ) -> RunMetrics:
        """
        Run the pipeline over an entire dataset split.

        Input
        -----
        entries    : list[ContractNLIEntry]
            All contracts in the evaluation split.
        output_dir : str | Path | None
            Directory for RunTrace files and the CSV. Falls back to
            self.config.output_dir if None.

        Output
        ------
        RunMetrics
            Aggregated metrics across all contracts.

        Execution order
        ---------------
        For each entry in entries:
          1. result = self.run_contract(entry)
          2. trace  = trace_builder.build_trace(entry, result)
          3. trace_builder.write_trace(trace, output_dir / f"{entry.contract_id}.json")
          4. Collect per-hypothesis HypothesisMetrics via evaluator.score_contract()
          5. Collect contract_latency_ms from result.

        After all contracts:
          6. metrics = evaluator.aggregate(all_hypothesis_metrics, contract_latencies)
          7. evaluator.write_csv(metrics, output_dir / "eval_metrics.csv")
          8. Return metrics.

        Notes
        -----
        - Progresses sequentially; a future batched variant can parallelise
          at the contract level (each contract is independent).
        - Raises ValueError if entries is empty.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Per-hypothesis execution
    # ──────────────────────────────────────────────────────────────────────────

    def run_hypothesis(
        self,
        entry:           ContractNLIEntry,
        hypothesis_id:   str,
        hypothesis_text: str,
        gold_annotation: Any,        # GoldAnnotation for this hypothesis
    ) -> HypothesisResult:
        """
        Run the pipeline for one (contract, hypothesis) pair.

        Input
        -----
        entry            : ContractNLIEntry
        hypothesis_id    : "H01" … "H17"
        hypothesis_text  : the hypothesis string from the playbook
        gold_annotation  : GoldAnnotation — gold label + evidence span IDs

        Output
        ------
        HypothesisResult
            - hypothesis_id
            - gold_label           : from gold_annotation
            - prediction           : from model.predict()
            - decision             : from playbook_mapper.apply(prediction)
            - compliant_evidence_required : True iff prediction is ENTAILED or
                                           CONTRADICTED AND evidence is non-empty
            - quote_integrity_pass : True iff all evidence quotes are verbatim
                                     substrings of the contract text
            - latency_ms           : wall-clock for this hypothesis end-to-end

        Notes
        -----
        - Hypothesis-level latency is measured around the model.predict() call.
        - compliant_evidence_required:
            predicted ∈ {ENTAILED, CONTRADICTED} → len(supporting_evidence) > 0
            predicted == NOT_MENTIONED            → always True
        - quote_integrity_pass:
            For each EvidenceSpan in supporting_evidence + counter_evidence,
            check that span.quote is a verbatim substring of
            entry.full_text[span.char_start : span.char_end] (if offsets given)
            or anywhere in entry.full_text (fallback).
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _ensure_model_loaded(self) -> None:
        """
        Lazily load the NLIModel if it has not been loaded yet.

        Input  : None (uses self.config.checkpoint_dir)
        Output : None (sets self.model)

        Notes
        -----
        Thread-unsafe — do not call from multiple threads simultaneously.
        """
        raise NotImplementedError

    def _get_hypothesis_meta(self, hypothesis_id: str) -> dict[str, str]:
        """
        Look up hypothesis metadata from self.config.hypotheses by ID.

        Input
        -----
        hypothesis_id : "H01" … "H17"

        Output
        ------
        dict with at least { "hypothesis_id": str, "hypothesis_text": str }

        Notes
        -----
        Raises KeyError if hypothesis_id is not found.
        """
        raise NotImplementedError

    def _check_quote_integrity(
        self,
        prediction: NLIPrediction,
        full_text:  str,
    ) -> bool:
        """
        Check that every evidence span quote is a verbatim substring of
        the contract text.

        Input
        -----
        prediction : NLIPrediction (supporting + counter evidence)
        full_text  : entry.full_text

        Output
        ------
        bool : True iff all quotes pass verbatim-substring check.
               True if there are no quotes (nothing to fail).

        Notes
        -----
        Uses the same logic as Evaluator._check_quote_integrity(),
        duplicated here to allow early-binding in the HypothesisResult
        before the Evaluator is invoked.
        """
        raise NotImplementedError

    def _build_inference_requests(
        self,
        entry: ContractNLIEntry,
    ) -> list[InferenceRequest]:
        """
        Build all 17 InferenceRequests for one contract at once.

        Input
        -----
        entry : ContractNLIEntry

        Output
        ------
        list[InferenceRequest]
            Length 17, in hypothesis order H01–H17.
            Each request: { contract_id, chunks, hypothesis_id, hypothesis_text }

        Notes
        -----
        Used when batch_size > 1 to hand all 17 requests to
        model.predict_batch() in a single call.
        """
        raise NotImplementedError