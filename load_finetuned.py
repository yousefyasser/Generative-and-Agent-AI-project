import gc
import torch
from transformers import AutoTokenizer
from peft import PeftModel
from load_base import load_base_model
from config import BASE_MODEL_ID, ADAPTER_DIR

def load_finetuned_model(base_model_id: str = BASE_MODEL_ID, adapter_dir: str = ADAPTER_DIR):
    base_model, _ = load_base_model(model_id=base_model_id)

    print(f"\nLoading LoRA Adapter from {adapter_dir}...")
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = PeftModel.from_pretrained(base_model, adapter_dir)

    free, total = torch.cuda.mem_get_info()
    print(f"✓ Model loaded with Adapter. VRAM free: {free/1e9:.2f} GB / {total/1e9:.2f} GB total")
    
    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = load_finetuned_model()
