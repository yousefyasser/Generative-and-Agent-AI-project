"""
train.py
--------
QLoRA fine-tuning script for the ContractNLI NLI classifier.

This module is separate from the inference pipeline — it runs once
offline to produce the checkpoint that NLIModel.load() reads.

After training, the saved checkpoint directory is passed as
PipelineConfig.checkpoint_dir.

Public API
----------
TrainingConfig                  — all hyperparameters, documented below
build_dataset(entries, tokenizer, config) -> DatasetDict
build_model(config)             -> (model, tokenizer)
train(config: TrainingConfig)   -> str   (returns checkpoint_dir)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ──────────────────────────────────────────────────────────────────────────────
# Training configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """
    All hyperparameters for the QLoRA fine-tuning run.

    These fields map 1-to-1 to the "parameters" block in the RunTrace schema,
    so they must also be stored in RunConfig for traceability.

    Fields
    ------
    base_model     : str
        HuggingFace model ID, e.g. "mistralai/Mistral-7B-Instruct-v0.2".
        FIXED for the project — cannot change across milestones.
    output_dir     : str
        Directory where the trained adapter and tokenizer will be saved.
    seed           : int
        Random seed for reproducibility (torch, numpy, Python random).
    quantization   : str
        Always "4bit" for this project.
    adapter_method : str
        Always "qlora" for this project.
    learning_rate  : float
    batch_size     : int   — per-device train batch size
    gradient_accumulation_steps : int
    max_steps      : int   — total training steps (use instead of num_epochs
                            for reproducibility across different dataset sizes)
    max_seq_length : int   — maximum token length per training example
    lora_r         : int   — LoRA rank
    lora_alpha     : int   — LoRA scaling factor (typically 2 × lora_r)
    lora_dropout   : float — LoRA dropout rate
    lora_target_modules : list[str]
        Which linear layers to apply LoRA to.
        Typical: ["q_proj", "v_proj"] or ["q_proj","k_proj","v_proj","o_proj"]
    """
    base_model:    str  = "mistralai/Mistral-7B-Instruct-v0.2"
    output_dir:    str  = "checkpoints/contractnli_qlora"
    seed:          int  = 42
    quantization:  str  = "4bit"
    adapter_method:str  = "qlora"

    # core hyperparameters
    learning_rate:               float = 2e-4
    batch_size:                  int   = 4
    gradient_accumulation_steps: int   = 4
    max_steps:                   int   = 500
    max_seq_length:              int   = 2048

    # LoRA hyperparameters
    lora_r:              int   = 16
    lora_alpha:          int   = 32
    lora_dropout:        float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dataset preparation
# ──────────────────────────────────────────────────────────────────────────────

def build_dataset(
    entries:   list[Any],   # list[ContractNLIEntry]
    tokenizer: Any,
    config:    TrainingConfig,
) -> Any:                   # HuggingFace DatasetDict
    """
    Convert ContractNLIEntry objects into a tokenised HuggingFace DatasetDict.

    Input
    -----
    entries   : list[ContractNLIEntry]
        The training split, already loaded via DataLoader.load_split().
    tokenizer : PreTrainedTokenizer
        The tokenizer matching config.base_model.
    config    : TrainingConfig

    Output
    ------
    DatasetDict with splits "train" and "validation".
        Each example has keys: input_ids, attention_mask, labels.

    Prompt format per (chunk, hypothesis, label) triple:
        "[INST] Contract excerpt:\n{chunk.text}\n\nHypothesis:\n{hypothesis_text}
         \n\nIs the hypothesis ENTAILED, CONTRADICTED, or NOT_MENTIONED by the
         excerpt? Quote the most relevant passage. [/INST]
         Label: {label}\nEvidence: \"{quote}\""

    Notes
    -----
    - One training example is generated per (chunk, hypothesis) pair.
      For a contract with K chunks and 17 hypotheses, this yields 17K examples.
    - Only chunks that contain at least one gold evidence span for the
      hypothesis are used as positive examples. All chunks are used for
      NOT_MENTIONED hypotheses.
    - Labels in the input are masked (set to -100) so loss is computed
      only over the generated portion.
    - Sequences longer than config.max_seq_length are truncated from the left
      (preserving the hypothesis and label portions at the end).
    - An 80/20 train/validation split is applied per contract to avoid
      data leakage.

    Raises
    ------
    ValueError if entries is empty.
    """
    raise NotImplementedError


# ──────────────────────────────────────────────────────────────────────────────
# Model initialisation
# ──────────────────────────────────────────────────────────────────────────────

def build_model(config: TrainingConfig) -> tuple[Any, Any]:
    """
    Load the base model with 4-bit quantisation and attach LoRA adapters.

    Input
    -----
    config : TrainingConfig

    Output
    ------
    (model, tokenizer)
        model     : PeftModel with LoRA adapters applied, in training mode.
        tokenizer : matching AutoTokenizer with pad_token set.

    Notes
    -----
    Steps:
      1. Load tokenizer via AutoTokenizer.from_pretrained(config.base_model).
         Set tokenizer.pad_token = tokenizer.eos_token if pad_token is None.
         Set tokenizer.padding_side = "right" for causal LM training.
      2. Load base model via AutoModelForCausalLM.from_pretrained() with:
           quantization_config = BitsAndBytesConfig(
               load_in_4bit=True,
               bnb_4bit_compute_dtype=torch.float16,
               bnb_4bit_use_double_quant=True,
               bnb_4bit_quant_type="nf4",
           )
           device_map = "auto"
      3. Call prepare_model_for_kbit_training(model).
      4. Attach LoRA via get_peft_model(model, LoraConfig(
             r=config.lora_r,
             lora_alpha=config.lora_alpha,
             lora_dropout=config.lora_dropout,
             target_modules=config.lora_target_modules,
             task_type="CAUSAL_LM",
         )).
      5. Return (peft_model, tokenizer).

    Raises RuntimeError if config.quantization != "4bit".
    """
    raise NotImplementedError


# ──────────────────────────────────────────────────────────────────────────────
# Training entry point
# ──────────────────────────────────────────────────────────────────────────────

def train(config: TrainingConfig) -> str:
    """
    Run the full QLoRA fine-tuning loop.

    Input
    -----
    config : TrainingConfig

    Output
    ------
    str : path to the saved checkpoint directory (config.output_dir).

    Steps
    -----
    1. Set all random seeds (torch, numpy, random, transformers).
    2. Load the training split via DataLoader.load_split().
    3. Build dataset via build_dataset().
    4. Build model + tokenizer via build_model().
    5. Instantiate SFTTrainer (from trl) with:
         - dataset_text_field = None (use pre-tokenised examples)
         - max_seq_length = config.max_seq_length
         - TrainingArguments:
             output_dir                  = config.output_dir
             per_device_train_batch_size = config.batch_size
             gradient_accumulation_steps = config.gradient_accumulation_steps
             learning_rate               = config.learning_rate
             max_steps                   = config.max_steps
             seed                        = config.seed
             fp16                        = True
             logging_steps               = 10
             save_strategy               = "steps"
             save_steps                  = 100
             evaluation_strategy         = "steps"
             eval_steps                  = 100
             load_best_model_at_end      = True
    6. Call trainer.train().
    7. Save final adapter: trainer.model.save_pretrained(config.output_dir).
    8. Save tokenizer: tokenizer.save_pretrained(config.output_dir).
    9. Return config.output_dir.

    Notes
    -----
    - Gradient checkpointing is enabled to reduce VRAM usage.
    - Mixed precision (fp16) is used unless running on CPU.
    - The saved checkpoint is usable directly by NLIModel.load().
    """
    raise NotImplementedError