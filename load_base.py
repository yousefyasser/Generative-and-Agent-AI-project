import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import BASE_MODEL_ID, get_quantization_config

def load_base_model(model_id: str = BASE_MODEL_ID):
    gc.collect()
    torch.cuda.empty_cache()

    quant_config, compute_dtype = get_quantization_config()

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map="auto",
        attn_implementation="sdpa",
        torch_dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    free, total = torch.cuda.mem_get_info()
    print(f"✓ Base Model loaded. VRAM free: {free/1e9:.2f} GB / {total/1e9:.2f} GB total")
    
    return base_model, tokenizer

if __name__ == "__main__":
    model, tokenizer = load_base_model()
