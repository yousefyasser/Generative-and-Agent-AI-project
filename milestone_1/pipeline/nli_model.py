"""
nli_model.py
------------
Thin wrapper around the QLoRA fine-tuned model.
Responsible ONLY for: tokenise → forward pass → decode label + evidence.

All training logic lives outside this module (train.py).
This module is the inference boundary: callers hand in a contract chunk
list and a hypothesis, and get back an NLIPrediction.

Public API
----------
NLIModel.load(checkpoint_dir: str) -> NLIModel
NLIModel.predict(chunks: list[ContractChunk],
                 hypothesis_id: str,
                 hypothesis_text: str) -> NLIPrediction
NLIModel.predict_batch(requests: list[InferenceRequest]) -> list[NLIPrediction]
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

from .types import ContractChunk, NLIPrediction, EvidenceSpan, NLILabel


# ──────────────────────────────────────────────────────────────────────────────
# Helper: request bundle (used for batching)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class InferenceRequest:
    """
    One unit of work for predict_batch.

    Fields
    ------
    contract_id    : used for trace correlation only (not fed to the model)
    chunks         : all chunks for the contract being evaluated
    hypothesis_id  : "H01" … "H17"
    hypothesis_text: the hypothesis string from playbook.yaml
    """
    contract_id:    str
    chunks:         list[ContractChunk]
    hypothesis_id:  str
    hypothesis_text: str


# ──────────────────────────────────────────────────────────────────────────────
# Model wrapper
# ──────────────────────────────────────────────────────────────────────────────

class NLIModel:
    """
    Inference wrapper for the QLoRA fine-tuned ContractNLI classifier.

    Attributes
    ----------
    checkpoint_dir : str
        Path to the directory that contains the merged adapter weights
        (or the base model + adapter, depending on the save strategy).
    model : Any
        The loaded transformers model (set by load()).
    tokenizer : Any
        The matching tokenizer (set by load()).
    device : str
        "cuda", "mps", or "cpu" — resolved at load time.

    Notes
    -----
    - The model is loaded once at startup and reused across all contracts.
    - Temperature is set to 0 (greedy) for reproducibility; the schema
      requires deterministic=True when temperature==0 and seed is fixed.
    """

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.model          = None
        self.tokenizer      = None
        self.device         = "cpu"

    # ──────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, checkpoint_dir: str) -> "NLIModel":
        """
        Instantiate and load the model from a checkpoint directory.

        Input
        -----
        checkpoint_dir : str
            Directory produced by the training script containing:
              - adapter_config.json
              - adapter_model.safetensors (or .bin)
              - tokenizer files

        Output
        ------
        NLIModel
            A fully initialised instance with model and tokenizer loaded
            onto the best available device.

        Notes
        -----
        - Uses BitsAndBytesConfig for 4-bit inference (same config as training).
        - LoRA adapters are loaded via peft.PeftModel.from_pretrained().
        - Sets model.eval() and disables gradient computation.
        - Raises FileNotFoundError if checkpoint_dir does not exist.
        - Raises RuntimeError if the adapter config does not match the base model.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Inference (single)
    # ──────────────────────────────────────────────────────────────────────────

    def predict(
        self,
        chunks: list[ContractChunk],
        hypothesis_id: str,
        hypothesis_text: str,
    ) -> NLIPrediction:
        """
        Run NLI inference for one (contract, hypothesis) pair.

        Input
        -----
        chunks : list[ContractChunk]
            All chunks for the contract being evaluated.
            The model processes each chunk independently and then
            aggregates across chunks (majority vote or max-confidence).
        hypothesis_id : str
            "H01" … "H17"
        hypothesis_text : str
            The hypothesis string, e.g.
            "Receiving Party shall not use any Confidential Information
             for any purpose other than the purposes stated in Agreement."

        Output
        ------
        NLIPrediction
            - predicted_label  : NLILabel (ENTAILED | CONTRADICTED | NOT_MENTIONED)
            - confidence       : float 0–1 (max softmax probability across chunks)
            - supporting_evidence : list[EvidenceSpan] — chunks that supported
                                    the winning label, sorted by relevance_score desc
            - counter_evidence    : list[EvidenceSpan] — chunks that opposed it
            - latency_ms          : wall-clock time for this call

        Notes
        -----
        Prompt format (instruction-tuned models):
            "[INST] Contract excerpt:\n{chunk.text}\n\nHypothesis:\n{hypothesis_text}
             \n\nDoes the excerpt ENTAIL, CONTRADICT, or NOT_MENTION the hypothesis?
             Also quote the most relevant passage. [/INST]"

        Evidence extraction:
            - Parse the model's quoted passage back to char offsets via
              substring search in chunk.text, then map to absolute offsets
              using chunk.char_start.
            - If no explicit quote is generated, the entire chunk is the
              evidence with relevance_score = confidence.

        Aggregation across chunks:
            - Collect (label, confidence, evidence) for every chunk.
            - The final label is the one with the highest summed confidence.
            - supporting_evidence = all spans from chunks that voted for
              the winning label; counter_evidence = the rest.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Inference (batched)
    # ──────────────────────────────────────────────────────────────────────────

    def predict_batch(
        self,
        requests: list[InferenceRequest],
    ) -> list[NLIPrediction]:
        """
        Run NLI inference for multiple (contract, hypothesis) pairs.

        Input
        -----
        requests : list[InferenceRequest]
            Each entry carries contract_id, chunks, hypothesis_id,
            hypothesis_text. Order is preserved in the output.

        Output
        ------
        list[NLIPrediction]
            Same length and order as requests.
            Each element is identical to what predict() would return for
            the corresponding request.

        Notes
        -----
        - Internally calls predict() sequentially unless a GPU is available,
          in which case it builds batched token tensors for throughput.
        - contract_id is threaded through for error-logging only; it is
          not fed to the model.
        - Raises RuntimeError if the model has not been loaded (load() not called).
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _build_prompt(self, chunk_text: str, hypothesis_text: str) -> str:
        """
        Format a single (chunk, hypothesis) pair into the model's prompt.

        Input
        -----
        chunk_text       : raw text of one ContractChunk
        hypothesis_text  : the hypothesis string

        Output
        ------
        str : fully formatted prompt ready for tokenization.
              Format follows the instruction template used during fine-tuning
              so that the model sees the same structure at inference time.
        """
        raise NotImplementedError

    def _decode_label(self, generated_text: str) -> tuple[NLILabel, float]:
        """
        Extract the NLI label and a proxy confidence from generated text.

        Input
        -----
        generated_text : the model's raw decoded output string

        Output
        ------
        (NLILabel, float)
            - NLILabel parsed from the output (first occurrence of
              "ENTAILED", "CONTRADICTED", or "NOT_MENTIONED",
              case-insensitive).
            - Confidence: if the model outputs log-probabilities, convert
              them here; otherwise return a fixed fallback (0.6).
            - Falls back to NLILabel.NOT_MENTIONED with confidence 0.0
              if no label is found in the output.
        """
        raise NotImplementedError

    def _extract_evidence_span(
        self,
        generated_text: str,
        chunk: ContractChunk,
    ) -> EvidenceSpan | None:
        """
        Parse a quoted passage from the model's output and map it to
        absolute character offsets in the original contract.

        Input
        -----
        generated_text : the model's raw decoded output
        chunk          : the ContractChunk the model was reading

        Output
        ------
        EvidenceSpan | None
            - chunk_id       : chunk.chunk_id
            - quote          : verbatim extracted passage
            - char_start/end : absolute offsets in the full contract text
                               (chunk.char_start + local offset)
            - relevance_score: same as the label confidence for this chunk
            Returns None if no quoted passage is found in the output.

        Notes
        -----
        Quote detection: look for text between quotation marks or after
        "quote:" / "passage:" in the model output. Use str.find() to
        locate the quote in chunk.text for offset calculation.
        """
        raise NotImplementedError