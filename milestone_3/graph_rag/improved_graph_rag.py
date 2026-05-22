"""
GraphRAG Knowledge Graph Builder for NDA Dataset
------------------------------------------------
Reads a JSON file in the format:
{
  "documents": [ ... ],
  "labels": { ... }
}
and populates a Neo4j graph with nodes and edges.

Requirements:
  pip install neo4j sentence-transformers
  or for Ollama embeddings: pip install ollama
"""

import json
import os
from typing import Dict, Any, List, Optional
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable


# -------------------------------------------------------------------
# 1. Configuration
# -------------------------------------------------------------------
NEO4J_URI = "bolt://localhost:7687"       # Change if needed
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"            # Replace with your password

# Set to True if you want to compute embeddings and store them as node properties
ENABLE_EMBEDDINGS = True
# 'ollama' or 'sentence-transformers'
EMBEDDING_MODE = "sentence-transformers"  # Change to "ollama" if Ollama is running
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_EMBED_MODEL = "nomic-embed-text-v2-moe:latest"   # or any model you have pulled
# For sentence-transformers, the model will be downloaded automatically
ST_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Path to your dataset JSON file
DATASET_PATH = "../../../contract-nli/train.json"  # <-- replace with your actual file path


# -------------------------------------------------------------------
# 2. Neo4j Connection
# -------------------------------------------------------------------
def connect_to_neo4j(uri, user, password):
    """Create and verify a Neo4j driver connection."""
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        print("✅ Connected to Neo4j.")
    except ServiceUnavailable:
        print("❌ Could not connect to Neo4j. Check URI and credentials.")
        raise
    return driver


# -------------------------------------------------------------------
# 3. Schema Constraints and Indexes
# -------------------------------------------------------------------
def create_constraints(driver):
    """Create uniqueness constraints and indexes to speed up merges."""
    queries = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Span) REQUIRE s.span_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (h:Hypothesis) REQUIRE h.key IS UNIQUE",
        # Indexes for full-text search and vector search (if using Neo4j vector plugin)
        "CREATE INDEX IF NOT EXISTS FOR (s:Span) ON (s.text)",
        "CREATE INDEX IF NOT EXISTS FOR (h:Hypothesis) ON (h.hypothesis_text)",
    ]
    with driver.session() as session:
        for q in queries:
            try:
                session.run(q)
                print(f"  ✔  {q[:60]}...")
            except Exception as e:
                print(f"  ⚠️  Could not run '{q[:30]}...': {e}")
    print("✅ Constraints/indexes created.")


# -------------------------------------------------------------------
# 4. Data Loading
# -------------------------------------------------------------------
def load_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------------------------------------------------
# 5. Graph Construction
# -------------------------------------------------------------------
def build_knowledge_graph(driver, data: Dict[str, Any]):
    """
    Iterate over documents, spans, and annotations to create the KG.
    """
    documents = data["documents"]
    labels = data.get("labels", {})

    total_docs = len(documents)
    print(f"\n📄 Processing {total_docs} documents...")

    with driver.session() as session:
        # 5a. Create hypothesis nodes once (they are shared across documents)
        for hyp_key, hyp_info in labels.items():
            session.run(
                """
                MERGE (h:Hypothesis {key: $key})
                SET h.short_description = $short_desc,
                    h.hypothesis_text = $hyp_text
                """,
                key=hyp_key,
                short_desc=hyp_info.get("short_description", ""),
                hyp_text=hyp_info.get("hypothesis", "")
            )
        print(f"✅ {len(labels)} Hypothesis nodes created/merged.")

        # 5b. Process each document
        for doc_idx, doc in enumerate(documents, 1):
            doc_id = str(doc["id"])
            file_name = doc.get("file_name", "")
            doc_type = doc.get("document_type", "")
            url = doc.get("url", "")
            # text not stored as a property (we use spans), but you can add it if needed
            text = doc.get("text", "")

            # Merge Document node
            session.run(
                """
                MERGE (d:Document {id: $doc_id})
                SET d.file_name = $file_name,
                    d.document_type = $doc_type,
                    d.url = $url
                """,
                doc_id=doc_id, file_name=file_name, doc_type=doc_type, url=url
            )

            # 5c. Create Span nodes and CONTAINS relationships
            spans = doc.get("spans", [])
            span_nodes = []  # store span_ids for later annotation linking
            for span_idx, span in enumerate(spans):
                start, end = span[0], span[1]
                # Extract the span text from the full document text
                span_text = text[start:end] if start < len(text) and end <= len(text) else ""
                span_id = f"{doc_id}_span{span_idx}"

                session.run(
                    """
                    MATCH (d:Document {id: $doc_id})
                    MERGE (s:Span {span_id: $span_id})
                    SET s.text = $text,
                        s.start_char = $start,
                        s.end_char = $end,
                        s.span_index = $span_idx
                    MERGE (d)-[:CONTAINS]->(s)
                    """,
                    doc_id=doc_id, span_id=span_id, text=span_text,
                    start=start, end=end, span_idx=span_idx
                )
                span_nodes.append(span_id)

            # 5d. Process annotations (use annotation_sets[0] as you mentioned)
            annotation_sets = doc.get("annotation_sets", [])
            if not annotation_sets:
                continue
            annotations = annotation_sets[0].get("annotations", {})

            for hyp_key, ann_data in annotations.items():
                choice = ann_data.get("choice", "")
                span_indices = ann_data.get("spans", [])  # indices into the spans list

                if choice == "NotMentioned" or not span_indices:
                    # No explicit span; link directly from Document to Hypothesis
                    session.run(
                        """
                        MATCH (d:Document {id: $doc_id})
                        MATCH (h:Hypothesis {key: $hyp_key})
                        MERGE (d)-[r:HAS_ANNOTATION]->(h)
                        SET r.choice = $choice
                        """,
                        doc_id=doc_id, hyp_key=hyp_key, choice=choice
                    )
                else:
                    # Entailment or Contradiction with specific spans
                    for idx in span_indices:
                        if 0 <= idx < len(span_nodes):
                            span_id = span_nodes[idx]
                            session.run(
                                """
                                MATCH (s:Span {span_id: $span_id})
                                MATCH (h:Hypothesis {key: $hyp_key})
                                MERGE (s)-[r:ANNOTATED]->(h)
                                SET r.choice = $choice
                                """,
                                span_id=span_id, hyp_key=hyp_key, choice=choice
                            )

            if doc_idx % 10 == 0:
                print(f"   Processed {doc_idx}/{total_docs} docs")

    print("✅ Knowledge graph construction complete.")


# -------------------------------------------------------------------
# 6. Embedding Generation (Optional)
# -------------------------------------------------------------------
def generate_embeddings(driver):
    """
    Compute text embeddings for Span.text and Hypothesis.hypothesis_text
    and store them as properties (embedding). Uses either Ollama or SentenceTransformers.
    """
    if EMBEDDING_MODE == "ollama":
        try:
            import ollama
            client = ollama.Client(host=OLLAMA_BASE_URL)
        except ImportError:
            print("❌ ollama not installed. Run 'pip install ollama' or switch to sentence-transformers.")
            return
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(ST_EMBED_MODEL_NAME)

    def get_embedding(text: str) -> List[float]:
        if EMBEDDING_MODE == "ollama":
            resp = client.embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)
            return resp["embedding"]
        else:
            return model.encode(text).tolist()

    with driver.session() as session:
        # 6a. Embed hypotheses
        print("🧠 Embedding hypotheses...")
        result = session.run("MATCH (h:Hypothesis) RETURN h.key, h.hypothesis_text")
        for record in result:
            key = record["h.key"]
            text = record["h.hypothesis_text"]
            if text:
                emb = get_embedding(text)
                session.run(
                    "MATCH (h:Hypothesis {key: $key}) SET h.embedding = $emb",
                    key=key, emb=emb
                )
        # 6b. Embed spans (batch processing to avoid memory issues)
        print("🧠 Embedding spans...")
        result = session.run("MATCH (s:Span) RETURN s.span_id, s.text")
        count = 0
        for record in result:
            span_id = record["s.span_id"]
            text = record["s.text"]
            if text and len(text.strip()) > 0:
                emb = get_embedding(text)
                session.run(
                    "MATCH (s:Span {span_id: $span_id}) SET s.embedding = $emb",
                    span_id=span_id, emb=emb
                )
                count += 1
                if count % 100 == 0:
                    print(f"   Embedded {count} spans...")
        print(f"✅ Embeddings stored for {count} spans and all hypotheses.")


# -------------------------------------------------------------------
# 7. Main
# # -------------------------------------------------------------------
# def main():
#     # Load data
#     if not os.path.exists(DATASET_PATH):
#         print(f"❌ Dataset file '{DATASET_PATH}' not found. Please update the path.")
#         return
#     print(f"📂 Loading dataset from {DATASET_PATH}...")
#     data = load_dataset(DATASET_PATH)

#     # Connect
#     driver = connect_to_neo4j(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

#     try:
#         # Build graph
#         create_constraints(driver)
#         build_knowledge_graph(driver, data)

#         # Optional embeddings
#         if ENABLE_EMBEDDINGS:
#             generate_embeddings(driver)

#         # Quick verification
#         with driver.session() as session:
#             doc_count = session.run("MATCH (d:Document) RETURN count(d) AS cnt").single()["cnt"]
#             span_count = session.run("MATCH (s:Span) RETURN count(s) AS cnt").single()["cnt"]
#             hyp_count = session.run("MATCH (h:Hypothesis) RETURN count(h) AS cnt").single()["cnt"]
#             ann_rels = session.run("MATCH ()-[r:ANNOTATED]->() RETURN count(r) AS cnt").single()["cnt"]
#             print(f"\n📊 Graph Statistics:")
#             print(f"   Documents: {doc_count}")
#             print(f"   Spans: {span_count}")
#             print(f"   Hypotheses: {hyp_count}")
#             print(f"   ANNOTATED relationships: {ann_rels}")
#     finally:
#         driver.close()
#         print("🔌 Neo4j connection closed.")


# if __name__ == "__main__":
#     main()