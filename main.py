import json
# import torch
import math
# from load_base import load_base_model
# from load_finetuned import load_finetuned_model
# from data_loader import load_data, build_compiled_hypothesis, build_nda_annotation_prompt
from datetime import datetime
from play_book import finalOutput
from milestone_1.runtrace.generate_runtrace import generate_runtraces_from_outputs

# def run_inference(model, tokenizer, system_prompt: str, user_prompt: str):
#     """Utility to test the generated model using chat completions format."""
#     print("\n" + "="*60)
#     print("Testing Inference Generation")
#     print("="*60)
    
#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_prompt},
#     ]

#     prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
#     input_len = inputs["input_ids"].shape[1]

#     print("Generating response (this may take a moment)...\n")
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=2048,
#             pad_token_id=tokenizer.pad_token_id,
#             eos_token_id=tokenizer.eos_token_id,
#             do_sample=False,
#             repetition_penalty=1.1,
#             output_scores=True,
#             return_dict_in_generate=True,
#         )
    
#     output_tokens = outputs.sequences[0]
#     generated = output_tokens[input_len:]
    
#     token_probs = []
#     for gen_idx, logits in enumerate(outputs.scores):
#         probs = torch.nn.functional.softmax(logits, dim=-1)
#         token_id = generated[gen_idx]
#         prob = probs[0, token_id].item()
#         token_probs.append(prob)
        
#     if token_probs:
#         mean_conf = sum(token_probs) / len(token_probs)
#         geom_mean_conf = math.exp(sum(math.log(p) for p in token_probs if p > 0.0) / len(token_probs)) if all(p > 0 for p in token_probs) else 0.0
#         min_conf = min(token_probs)
#     else:
#         mean_conf, geom_mean_conf, min_conf = 0.0, 0.0, 0.0

#     conf_summary_str = (
#         "Confidence summary (generation-level):\n"
#         f"- Mean token confidence:      {mean_conf:.4f} ({mean_conf*100:.2f}%)\n"
#         f"- Geometric mean confidence:  {geom_mean_conf:.4f} ({geom_mean_conf*100:.2f}%)\n"
#         f"- Minimum token confidence:   {min_conf:.4f} ({min_conf*100:.2f}%)\n"
#     )
#     print(conf_summary_str)
    
#     with open("confidence_summary.txt", "a", encoding="utf-8") as f:
#         f.write("="*60 + "\n")
#         f.write(conf_summary_str + "\n")

#     response = tokenizer.decode(generated, skip_special_tokens=True)
    
#     json_start = response.find("{")
#     if json_start != -1:
#         depth = 0
#         for i, c in enumerate(response[json_start:]):
#             if c == "{":
#                 depth += 1
#             elif c == "}":
#                 depth -= 1
#                 if depth == 0:
#                     try:
#                         extracted = json.loads(response[json_start:json_start + i + 1])
#                         extracted["confidence_metadata"] = {
#                             "mean_confidence": f"{mean_conf:.4f}",
#                             "geometric_mean": f"{geom_mean_conf:.4f}",
#                             "minimum_confidence": f"{min_conf:.4f}"
#                         }
#                         print("✓ JSON Output Successfully Extracted:\n")
#                         print(json.dumps(extracted, indent=2))
#                         return extracted
#                     except json.JSONDecodeError:
#                         break

#     print("--- RAW Model Response (JSON parsing failed) ---")
#     print(response)
#     print("------------------------------------------------\n")
#     return None


if __name__ == "__main__":
    # results = []
    # print("Loading model and tokenizer...")
    # model, tokenizer = load_finetuned_model()
    
    
    # print("Loading Contract-NLI dataset...")
    # dataset_documents, train_json = load_data()
    # compiled_hypotheses = build_compiled_hypothesis(train_json)
    # test_docs = dataset_documents["test"]
    
    # for sample_idx in range(2):
    #     print(f"\nProcessing sample {sample_idx}...")
        
    #     doc = test_docs[sample_idx]
    #     text = doc["text"]
    #     spans = doc["spans"]
        
    #     doc_annotations = {}
    #     doc_mean_confs = []
    #     doc_geom_confs = []
    #     doc_min_confs = []
        
    #     for clause_id, hyp_info in compiled_hypotheses.items():
    #         print(f"  Evaluating clause: {clause_id}...")
    #         single_hyp = {clause_id: hyp_info}
    #         prompts = build_nda_annotation_prompt(text, spans, single_hyp)
            
    #         start_time = datetime.now()
    #         result = run_inference(model, tokenizer, prompts["system"], prompts["user"])
    #         end_time = datetime.now()
            
    #         start_time_str = start_time.isoformat()
    #         end_time_str = end_time.isoformat()
            
    #         if result is not None and "annotations" in result and clause_id in result["annotations"]:
    #             clause_result = result["annotations"][clause_id]
    #             conf_meta = result.get("confidence_metadata", {})
                
    #             clause_result["start_time"] = start_time_str
    #             clause_result["end_time"] = end_time_str
    #             clause_result["relevance_score"] = conf_meta.get("mean_confidence", "0.0")
                
    #             doc_annotations[clause_id] = clause_result
                
    #             doc_mean_confs.append(float(conf_meta.get("mean_confidence", 0.0)))
    #             doc_geom_confs.append(float(conf_meta.get("geometric_mean", 0.0)))
    #             doc_min_confs.append(float(conf_meta.get("minimum_confidence", 0.0)))
    #         else:
    #             doc_annotations[clause_id] = {
    #                 "choice": "NOT_MENTIONED",
    #                 "spans": [],
    #                 "start_time": start_time_str,
    #                 "end_time": end_time_str,
    #                 "relevance_score": "0.0"
    #             }

    #     overall_mean = sum(doc_mean_confs) / len(doc_mean_confs) if doc_mean_confs else 0.0
    #     overall_geom = sum(doc_geom_confs) / len(doc_geom_confs) if doc_geom_confs else 0.0
    #     overall_min = min(doc_min_confs) if doc_min_confs else 0.0

    #     final_doc_result = {
    #         "annotations": doc_annotations,
    #         "confidence_metadata": {
    #             "mean_confidence": f"{overall_mean:.4f}",
    #             "geometric_mean": f"{overall_geom:.4f}",
    #             "minimum_confidence": f"{overall_min:.4f}"
    #         }
    #     }
        
    #     results.append(final_doc_result)
            
    # print("\n" + "="*60)
    # print("Final Collected Results:")
    # print("="*60)

    with open("llm_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    
    play_book_results = finalOutput(results)

    # with open("play_book_results.json", "w", encoding="utf-8") as f:
    #     json.dump(play_book_results, f, indent=2, ensure_ascii=False)

    # print("\nResults saved to llm_results.json")


    if isinstance(results, dict):
        model_results = [results]
    elif isinstance(results, list):
        model_results = results

    if isinstance(play_book_results, list) and play_book_results and isinstance(play_book_results[0], dict):
        play_book_results = [play_book_results]

    runtrace_paths = generate_runtraces_from_outputs(
        model_outputs=model_results,
        playbook_results=play_book_results,
        dataset_path="contract-nli/contract-nli/test.json",
        playbook_path="artifacts/playbook.yaml",
        output_dir="artifacts/runtraces",
    )
    print(f"Generated {len(runtrace_paths)} runtrace file(s).")