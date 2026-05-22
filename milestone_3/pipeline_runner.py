from __future__ import annotations

import json
from datetime import datetime

from data_loader import (
    build_compiled_hypothesis,
    build_nda_annotation_prompt,
    build_contract_chunks,
    build_retrieval_chunks,
    load_data,
)
from milestone_3.graph_rag.graph_retriever import (
    find_similar_contracts_via_spans,
)
from milestone_3.prompt_builder import build_augmented_prompt
from milestone_3.retrieval_service import RetrievalService
from milestone_3.retrieval_types import RetrievalChunk, RetrievalMode
from milestone_3.runtime import RuntimeArgs


class NDAPipelineRunner:
    def __init__(self, runtime: RuntimeArgs, driver=None):
        self.runtime = runtime
        self.driver = driver

    def _build_retrieval_service(self, dataset_documents) -> RetrievalService:
        raw_chunks = build_retrieval_chunks(dataset_documents, split_name=self.runtime.retrieval_split)
        return RetrievalService.from_raw_chunks(
            mode=self.runtime.retrieval_mode,
            top_k=self.runtime.top_k,
            raw_chunks=raw_chunks,
            build_index=self.runtime.build_index,
        )

    def run(self) -> dict:
        # print("Loading model and tokenizer...")

        # model, tokenizer = load_finetuned_model()

        print("Loading Contract-NLI dataset...")
        dataset_documents, train_json = load_data()
        compiled_hypotheses = build_compiled_hypothesis(train_json)
        eval_docs = dataset_documents[self.runtime.eval_split]
        eval_docs = [d for d in eval_docs if d['id'] == self.runtime.contract_id]

        if not eval_docs:
            print(f"Warning: Contract ID '{self.runtime.contract_id}' not found in {self.runtime.eval_split} split.")
            return {"error": "contract_not_found", "contract_id": self.runtime.contract_id}

        retrieval_service = self._build_retrieval_service(dataset_documents)

        results = []
        doc = eval_docs[0]

        print(f"\nProcessing ID: {doc['id']}...")

        contract_id = f"{self.runtime.eval_split}_{doc['id']}"

        text = doc["text"]
        spans = doc["spans"]

        latest_doc_result = None
        doc_annotations = {}
        doc_mean_confs = []
        doc_geom_confs = []
        doc_min_confs = []
        contract_chunks_raw = build_contract_chunks(
            dataset_documents,
            split_name=self.runtime.eval_split,
            contract_id=self.runtime.contract_id,
        )
        if not contract_chunks_raw:
            print("Warning: No chunks found for selected contract. Retrieval context will be empty.")

        contract_chunks = [
            RetrievalChunk(
                contract_id=chunk["contract_id"],
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                char_start=chunk["char_start"],
                char_end=chunk["char_end"],
                labels=chunk.get("labels", {}),
            )
            for chunk in contract_chunks_raw
        ]

        per_chunk_response = retrieval_service.retrieve_per_chunk(
            contract_chunks,
            min_score=self.runtime.per_chunk_min_score,
            high_score=self.runtime.per_chunk_high_score,
            max_hits=self.runtime.per_chunk_max_hits,
        )

        span_retrieval_context = per_chunk_response.context_text
        turn_retrieval_context = list(per_chunk_response.serialized_context)

        prompts = build_nda_annotation_prompt(text, spans, compiled_hypotheses)

        augmented_user_prompt = build_augmented_prompt(
            base_prompt=prompts["user"],
            user_prompt=self.runtime.user_prompt,
            span_retrieval_context=span_retrieval_context,
        )

        if self.runtime.retrieval_mode == RetrievalMode.GRAPH:
            if self.driver is None:
                raise RuntimeError("A Neo4j driver is required for GRAPH retrieval mode.")
            similar = find_similar_contracts_via_spans(self.driver, text, top_k=1)
            return {
                "augmented_prompt": augmented_user_prompt,
                "all_clauses": list(compiled_hypotheses.keys()),
                "similar_contracts": similar,
            }

        return {"augmented_prompt": augmented_user_prompt, "all_clauses": list(compiled_hypotheses.keys())}

#             start_time = datetime.now()
#             result = run_inference(model, tokenizer, prompts["system"], augmented_user_prompt)
#             end_time = datetime.now()

#             start_time_str = start_time.isoformat()
#             end_time_str = end_time.isoformat()

#             if result is not None and "annotations" in result and clause_id in result["annotations"]:
#                 clause_result = result["annotations"][clause_id]
#                 conf_meta = result.get("confidence_metadata", {})

#                 clause_result["start_time"] = start_time_str
#                 clause_result["end_time"] = end_time_str
#                 clause_result["relevance_score"] = conf_meta.get("mean_confidence", "0.0")

#                 doc_annotations[clause_id] = clause_result

#                 doc_mean_confs.append(float(conf_meta.get("mean_confidence", 0.0)))
#                 doc_geom_confs.append(float(conf_meta.get("geometric_mean", 0.0)))
#                 doc_min_confs.append(float(conf_meta.get("minimum_confidence", 0.0)))
#             else:
#                 doc_annotations[clause_id] = {
#                     "choice": "NOT_MENTIONED",
#                     "spans": [],
#                     "start_time": start_time_str,
#                     "end_time": end_time_str,
#                     "relevance_score": "0.0",
#                 }

#         overall_mean = sum(doc_mean_confs) / len(doc_mean_confs) if doc_mean_confs else 0.0
#         overall_geom = sum(doc_geom_confs) / len(doc_geom_confs) if doc_geom_confs else 0.0
#         overall_min = min(doc_min_confs) if doc_min_confs else 0.0

#         latest_doc_result = {
#             "annotations": doc_annotations,
#             "confidence_metadata": {
#                 "mean_confidence": f"{overall_mean:.4f}",
#                 "geometric_mean": f"{overall_geom:.4f}",
#                 "minimum_confidence": f"{overall_min:.4f}",
#             },
#             "retrieval_metadata": {
#                 "mode": self.runtime.retrieval_mode.value,
#                 "top_k": self.runtime.top_k,
#                 "retriever": retrieval_service.retriever_name,
#                 "retrieval_context_count": len(turn_retrieval_context),
#             },
#         }

#         summary = (
#             f"Processed {len(compiled_hypotheses)} hypotheses, "
#             f"mean confidence {latest_doc_result['confidence_metadata']['mean_confidence']}"
#         )

    #     if latest_doc_result is not None:
    #         results.append(latest_doc_result)

        # print("\n" + "=" * 60)
        # print("Final Collected Results:")
        # print("=" * 60)

        # with open("llm_results.json", "w", encoding="utf-8") as f:
        #     json.dump(results, f, indent=2, ensure_ascii=False)

        # play_book_results = finalOutput(results)

        # print("\nResults saved to llm_results.json")

        # model_results = results if isinstance(results, list) else [results]

        # if isinstance(play_book_results, list) and play_book_results and isinstance(play_book_results[0], dict):
        #     play_book_results = [play_book_results]

        # runtrace_paths = generate_runtraces_from_outputs(
        #     model_outputs=model_results,
        #     playbook_results=play_book_results,
        #     dataset_path="contract-nli/contract-nli/test.json",
        #     playbook_path="artifacts/playbook.yaml",
        #     output_dir="artifacts/runtraces",
        # )
        # print(f"Generated {len(runtrace_paths)} runtrace file(s).")

        # return {
        #     "results_path": "llm_results.json",
        #     "runtrace_paths": runtrace_paths,
        # }
