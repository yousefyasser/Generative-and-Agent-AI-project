import json
from pathlib import Path
from datasets import Dataset, DatasetDict

DATA_DIR = Path.cwd() / "contract-nli"

def load_data(data_dir=DATA_DIR):
    with open(data_dir / "train.json") as f:
        train_json = json.load(f)
    with open(data_dir / "test.json") as f:
        test_json = json.load(f)
    with open(data_dir / "dev.json") as f:
        dev_json = json.load(f)

    def normalize_documents(split_docs):
        docs = []
        for doc in split_docs:
            item = dict(doc)
            annotations = item.get("annotation_sets", [])
            if annotations and isinstance(annotations, list):
                item["annotation_sets"] = annotations[0].get("annotations", {})
            docs.append(item)
        return docs

    dataset_documents = DatasetDict({
        "train": Dataset.from_list(normalize_documents(train_json["documents"])),
        "validate": Dataset.from_list(normalize_documents(dev_json["documents"])),
        "test": Dataset.from_list(normalize_documents(test_json["documents"])),
    })
    
    return dataset_documents, train_json


def _build_doc_chunks(doc, split_name: str, skip_unlabeled: bool) -> list[dict]:
    contract_id = f"{split_name}_{doc['id']}"
    text = doc["text"]
    labels = doc.get("annotation_sets", {})
    chunks = []

    for idx, span in enumerate(doc["spans"]):
        char_start, char_end = span
        chunk_text = text[char_start:char_end].strip()
        if not chunk_text:
            continue

        # Only include labels where this specific span is evidence.
        relevant_labels = {}
        for hyp_id, annotation in labels.items():
            if idx in annotation.get("spans", []):
                relevant_labels[hyp_id] = annotation["choice"]

        if skip_unlabeled and not relevant_labels:
            continue

        chunks.append(
            {
                "contract_id": contract_id,
                "chunk_id": f"{contract_id}_chunk_{idx:03d}",
                "text": chunk_text,
                "char_start": int(char_start),
                "char_end": int(char_end),
                "labels": relevant_labels,
                "span_index": idx,
            }
        )
    return chunks


def build_retrieval_chunks(dataset_documents, split_name: str = "train", skip_unlabeled: bool = True):
    split_docs = dataset_documents[split_name]
    chunks = []
    for doc in split_docs:
        chunks.extend(_build_doc_chunks(doc, split_name, skip_unlabeled=skip_unlabeled))
    return chunks


def build_contract_chunks(dataset_documents, split_name: str, contract_id: int) -> list[dict]:
    split_docs = dataset_documents[split_name]
    for doc in split_docs:
        if doc["id"] == contract_id:
            return _build_doc_chunks(doc, split_name, skip_unlabeled=False)
    return []


def build_compiled_hypothesis(train_json):
    compiled_hypothesis = {
        clause_id: {
            "title": info.get("short_description", ""),
            "short_description": info.get("short_description", ""),
            "hypothesis": info["hypothesis"],
        }
        for clause_id, info in train_json["labels"].items()
    }
    return compiled_hypothesis


def build_nda_annotation_prompt(text, spans, hypotheses):
    spans_text = "\n\n".join(
        f"{i}: {text[span[0]:span[1]].strip()}"
        for i, span in enumerate(spans)
    )

    def clause_sort_key(item):
        parts = item[0].split("-")
        return (parts[0], int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else parts[1])

    sorted_clauses = sorted(hypotheses.items(), key=clause_sort_key)
    clause_ids = [clause_id for clause_id, _ in sorted_clauses]

    hypotheses_text = "\n".join(
        f'  "{clause_id}": {{ "hypothesis": "{info["hypothesis"]}" }}'
        for clause_id, info in sorted_clauses
    )

    required_keys_text = ", ".join(f'"{cid}"' for cid in clause_ids)

    system_prompt = """You are a legal NDA analysis assistant. Your task is to analyze NDA (Non-Disclosure Agreement) documents and classify each predefined clause hypothesis as either "ENTAILED", "CONTRADICTED", or "NOT_MENTIONED", while identifying the specific paragraph/sentence spans that support each classification.

Label Abbreviations:
- E = Entailment
- C = Contradiction
- NM = Not Mentioned

Definitions:
- "Entailment" (E): The NDA text contains a provision that entails or satisfies the clause hypothesis.
- "Not Mentioned" (NM): The NDA text does not contain any provision related to the clause hypothesis.
- "Contradiction" (C): The NDA text contains a provision that directly contradicts or negates the clause hypothesis.

Rules:
- COMPLETENESS IS MANDATORY: Your output JSON must contain an entry for EVERY clause ID listed. Missing even one clause ID is a critical error.
- Process and annotate each clause ID one by one, in order, before writing the final JSON.
- A span is identified by its integer index (the number before the colon in the document spans list).
- Only reference span indices that genuinely support or contradict the classification when the verdict is "ENTAILED" or "CONTRADICTED".
- You may reference more than one span as evidence for a clause being "ENTAILED" or "CONTRADICTED".
- If the choice is "NOT_MENTIONED", spans must be an empty list [].
- Do not include any explanation, preamble, or text outside the JSON object.

Return your output strictly as a JSON object in this format:
{
  "annotations": {
    "<clause-id>": {
      "choice": "<ENTAILED|CONTRADICTED|NOT_MENTIONED>",
      "spans": [<list of integer span indices, empty if NOT_MENTIONED>]
    }
  }
}"""

    user_prompt = f"""Analyze the following NDA document and classify each clause hypothesis.

## NDA Document Spans ({len(spans)} total, indexed 0–{len(spans) - 1})
{{
{spans_text}
}}

## Clause Hypotheses to Classify ({len(clause_ids)} total)
{{
{hypotheses_text}
}}

## Output Requirements
You MUST produce a JSON entry for ALL {len(clause_ids)} clauses listed above.
Required clause IDs in your output: {required_keys_text}

Before finalizing your response, verify that your JSON contains exactly {len(clause_ids)} entries — one for each of the clause IDs above. If any are missing, add them before responding.

Return only the JSON annotations object."""

    return {"system": system_prompt, "user": user_prompt}


def get_test_prompts():
    print("Loading Contract-NLI dataset from disk...")
    dataset_documents, train_json = load_data()
    compiled_hypothesis = build_compiled_hypothesis(train_json)
    
    print("Building test prompts...")
    test_prompts = dataset_documents["test"].map(
        lambda x: build_nda_annotation_prompt(x["text"], x["spans"], compiled_hypothesis)
    )
    return test_prompts
