from __future__ import annotations

import json
import math

import torch


def run_inference(model, tokenizer, system_prompt: str, user_prompt: str):
    """Run one inference call and return normalized JSON payload or None."""
    print("\n" + "=" * 60)
    print("Testing Inference Generation")
    print("=" * 60)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[1]

    print("Generating response (this may take a moment)...\n")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=2048,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
            repetition_penalty=1.1,
            output_scores=True,
            return_dict_in_generate=True,
        )

    output_tokens = outputs.sequences[0]
    generated = output_tokens[input_len:]

    token_probs = []
    for gen_idx, logits in enumerate(outputs.scores):
        probs = torch.nn.functional.softmax(logits, dim=-1)
        token_id = generated[gen_idx]
        prob = probs[0, token_id].item()
        token_probs.append(prob)

    if token_probs:
        mean_conf = sum(token_probs) / len(token_probs)
        geom_mean_conf = (
            math.exp(sum(math.log(p) for p in token_probs if p > 0.0) / len(token_probs))
            if all(p > 0 for p in token_probs)
            else 0.0
        )
        min_conf = min(token_probs)
    else:
        mean_conf, geom_mean_conf, min_conf = 0.0, 0.0, 0.0

    conf_summary_str = (
        "Confidence summary (generation-level):\n"
        f"- Mean token confidence:      {mean_conf:.4f} ({mean_conf * 100:.2f}%)\n"
        f"- Geometric mean confidence:  {geom_mean_conf:.4f} ({geom_mean_conf * 100:.2f}%)\n"
        f"- Minimum token confidence:   {min_conf:.4f} ({min_conf * 100:.2f}%)\n"
    )
    print(conf_summary_str)

    with open("confidence_summary.txt", "a", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(conf_summary_str + "\n")

    response = tokenizer.decode(generated, skip_special_tokens=True)

    json_start = response.find("{")
    if json_start != -1:
        depth = 0
        for i, c in enumerate(response[json_start:]):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        extracted = json.loads(response[json_start:json_start + i + 1])
                        extracted["confidence_metadata"] = {
                            "mean_confidence": f"{mean_conf:.4f}",
                            "geometric_mean": f"{geom_mean_conf:.4f}",
                            "minimum_confidence": f"{min_conf:.4f}",
                        }
                        print("✓ JSON Output Successfully Extracted:\n")
                        print(json.dumps(extracted, indent=2))
                        return extracted
                    except json.JSONDecodeError:
                        break

    print("--- RAW Model Response (JSON parsing failed) ---")
    print(response)
    print("------------------------------------------------\n")
    return None
