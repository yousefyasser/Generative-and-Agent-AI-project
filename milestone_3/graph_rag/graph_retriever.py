"""
Test GraphRAG tools without LLM.
- Connects to Neo4j
- Creates fulltext & vector indexes if missing
- Runs each tool and prints results
"""

import json
from neo4j import GraphDatabase
import sys

# -------------------------------------------------------------------
# CONFIGURATION (update these)
# -------------------------------------------------------------------
NEO4J_URI = "neo4j://127.0.0.1:7687"       # Change if needed
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "123456789"
EMBEDDING_MODE = "sentence-transformers"   # or "ollama"
ST_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_EMBED_MODEL = "nomic-embed-text-v2-moe:latest"

# -------------------------------------------------------------------
# Connect
# -------------------------------------------------------------------
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
try:
    driver.verify_connectivity()
    print("✅ Connected to Neo4j.\n")
except Exception as e:
    print("❌ Connection failed:", e)
    sys.exit(1)

# -------------------------------------------------------------------
# Lazy embedding function
# -------------------------------------------------------------------
_embed_model = None
def embed_query(text: str):
    global _embed_model
    if EMBEDDING_MODE == "ollama":
        import ollama
        client = ollama.Client(host=OLLAMA_BASE_URL)
        return client.embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)["embedding"]
    else:
        if _embed_model is None:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer(ST_EMBED_MODEL_NAME)
        return _embed_model.encode(text).tolist()

# -------------------------------------------------------------------
# Create necessary indexes (if not exist)
# -------------------------------------------------------------------
def create_indexes():
    with driver.session() as session:
        # Fulltext index
        try:
            session.run(
                "CREATE FULLTEXT INDEX spanFullText IF NOT EXISTS FOR (s:Span) ON EACH [s.text]"
            )
            print("✔ Fulltext index 'spanFullText' ensured.")
        except Exception as e:
            print("⚠️ Could not create fulltext index (maybe already exists?):", e)

        # Vector index (requires Neo4j 5.x+ with vector plugin)
        try:
            session.run(
                """
                CREATE VECTOR INDEX span_embedding_index IF NOT EXISTS
                FOR (s:Span) ON (s.embedding)
                OPTIONS {indexConfig: {
                  `vector.dimensions`: 384,
                  `vector.similarity_function`: 'cosine'
                }}
                """
            )
            print("✔ Vector index 'span_embedding_index' ensured.")
        except Exception as e:
            print("⚠️ Could not create vector index (plugin not installed?):", e)

create_indexes()

# -------------------------------------------------------------------
# Tool definitions (exactly as before)
# -------------------------------------------------------------------
def get_hypothesis_status(doc_id: str, hyp_key: str):
    with driver.session() as session:
        result = session.run(
            """
            MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(s:Span)-[r:ANNOTATED]->(h:Hypothesis {key: $hyp_key})
            RETURN r.choice AS choice, collect(s.text) AS span_texts
            """, doc_id=doc_id, hyp_key=hyp_key
        )
        record = result.single()
        if record and record["span_texts"]:
            return {"choice": record["choice"], "spans": record["span_texts"]}
        result2 = session.run(
            """
            MATCH (d:Document {id: $doc_id})-[r:HAS_ANNOTATION]->(h:Hypothesis {key: $hyp_key})
            RETURN r.choice AS choice
            """, doc_id=doc_id, hyp_key=hyp_key
        )
        record2 = result2.single()
        if record2:
            return {"choice": record2["choice"], "spans": []}
        return {"choice": "Unknown", "spans": []}

def list_hypotheses():
    with driver.session() as session:
        result = session.run(
            "MATCH (h:Hypothesis) RETURN h.key AS key, h.short_description AS description, h.hypothesis_text AS hypothesis"
        )
        return [record.data() for record in result]

def search_spans_by_text(query: str, top_k: int = 3, mode: str = "hybrid"):
    with driver.session() as session:
        vector_results = []
        if mode in ("vector", "hybrid"):
            emb = embed_query(query)
            vector_spans = session.run(
                """
                CALL db.index.vector.queryNodes('span_embedding_index', $k, $embedding)
                YIELD node AS s, score
                MATCH (d:Document)-[:CONTAINS]->(s)
                OPTIONAL MATCH (s)-[r:ANNOTATED]->(h:Hypothesis)
                RETURN s.span_id AS span_id, s.text AS text, d.id AS doc_id,
                       score, collect({key: h.key, choice: r.choice}) AS annotations
                ORDER BY score DESC LIMIT $k
                """, embedding=emb, k=top_k
            )
            vector_results = [record.data() for record in vector_spans]

        ft_results = []
        if mode in ("fulltext", "hybrid"):
            ft_spans = session.run(
                """
                CALL db.index.fulltext.queryNodes('spanFullText', $query)
                YIELD node AS s, score
                MATCH (d:Document)-[:CONTAINS]->(s)
                OPTIONAL MATCH (s)-[r:ANNOTATED]->(h:Hypothesis)
                RETURN s.span_id AS span_id, s.text AS text, d.id AS doc_id,
                       score, collect({key: h.key, choice: r.choice}) AS annotations
                ORDER BY score DESC LIMIT $k
                """, query=query, k=top_k
            )
            ft_results = [record.data() for record in ft_spans]

        if mode == "hybrid":
            combined = {}
            for item in vector_results + ft_results:
                sid = item["span_id"]
                if sid in combined:
                    combined[sid]["score"] = max(combined[sid]["score"], item["score"])
                else:
                    combined[sid] = item
            return sorted(combined.values(), key=lambda x: x["score"], reverse=True)[:top_k]
        elif mode == "vector":
            return vector_results
        else:
            return ft_results

def run_cypher_query(cypher: str, parameters=None):
    dangerous = ["DELETE", "SET", "REMOVE", "CREATE", "MERGE", "DETACH"]
    if any(word in cypher.upper() for word in dangerous):
        return [{"error": "Read-only queries only."}]
    with driver.session() as session:
        try:
            result = session.run(cypher, parameters or {})
            records = [record.data() for record in result]
            if len(records) > 10:
                records = records[:10] + [{"warning": "Truncated to 10 results."}]
            return records
        except Exception as e:
            return [{"error": str(e)}]


import numpy as np
from collections import defaultdict
from neo4j import Driver

# Assumes the embedding function used elsewhere (e.g., SentenceTransformer or Ollama) is available.
# Import or re‑define here – we'll use the same lazy loader.
def get_embedding_fn():
    # Try importing your existing embedder, or fall back to a new one
    try:
        from embedding_utils import embed_query   # your existing one
        return embed_query
    except ImportError:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        return lambda text: model.encode(text).tolist()

embed_fn = get_embedding_fn()


def find_similar_contracts_via_spans(
    driver: Driver,
    contract_text: str,
    top_k: int = 5,
    span_candidates: int = 50
) -> list:
    """
    GraphRAG-based retrieval: embed the new contract, find similar spans via
    the vector index, group by document, rank documents, and return their
    17‑hypothesis annotations.

    Args:
        driver: Neo4j driver instance.
        contract_text: The full text of the new contract.
        top_k: Number of most similar documents to return.
        span_candidates: How many top similar spans to retrieve initially.
    Returns:
        List of dicts as before, each containing doc_id, similarity, and annotations.
    """
    # 1. Embed the new contract (we embed the whole text; you could also chunk it)
    query_emb = embed_fn(contract_text)

    # 2. Find the most similar spans across all documents
    with driver.session() as session:
        # Vector search on span_embedding_index
        spans_result = session.run(
            """
            CALL db.index.vector.queryNodes('span_embedding_index', $k, $embedding)
            YIELD node AS span, score
            MATCH (d:Document)-[:CONTAINS]->(span)
            WHERE d.document_type <> 'upload'
            RETURN span.span_id AS span_id, d.id AS doc_id, score
            ORDER BY score DESC
            LIMIT $k
            """,
            embedding=query_emb, k=span_candidates
        )
        span_data = [record.data() for record in spans_result]

    if not span_data:
        return []

    # 3. Aggregate document relevance: sum of top span scores per document
    doc_scores = defaultdict(float)
    for item in span_data:
        doc_scores[item["doc_id"]] += item["score"]

    # Normalize by number of spans in each document? Optional, but we can keep raw sum.
    # Sort documents by aggregated score
    sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # 4. Retrieve annotations for each top document
    with driver.session() as session:
        # Get all hypothesis keys and texts
        hypotheses = session.run(
            "MATCH (h:Hypothesis) RETURN h.key AS key, h.hypothesis_text AS hypothesis"
        ).data()

    results = []
    for doc_id, agg_score in sorted_docs:
        annotations = []
        for h in hypotheses:
            status = get_hypothesis_status(driver, doc_id, h["key"])
            annotations.append({
                "key": h["key"],
                "hypothesis_text": h["hypothesis"],
                "choice": status["choice"],
                "evidence": status["spans"]
            })
        results.append({
            "doc_id": doc_id,
            "similarity": round(float(agg_score), 4),
            "annotations": annotations
        })

    return results


def get_hypothesis_status(driver: Driver, doc_id: str, hyp_key: str) -> dict:
    """
    Small helper (same as earlier) to return {choice, spans} for a doc/hypothesis pair.
    """
    with driver.session() as session:
        result = session.run(
            """
            MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(s:Span)-[r:ANNOTATED]->(h:Hypothesis {key: $hyp_key})
            RETURN r.choice AS choice, collect(s.text) AS span_texts
            """, doc_id=doc_id, hyp_key=hyp_key
        )
        record = result.single()
        if record and record["span_texts"]:
            return {"choice": record["choice"], "spans": record["span_texts"]}
        result2 = session.run(
            """
            MATCH (d:Document {id: $doc_id})-[r:HAS_ANNOTATION]->(h:Hypothesis {key: $hyp_key})
            RETURN r.choice AS choice
            """, doc_id=doc_id, hyp_key=hyp_key
        )
        record2 = result2.single()
        if record2:
            return {"choice": record2["choice"], "spans": []}
        return {"choice": "Unknown", "spans": []}

# -------------------------------------------------------------------
# Test the tools
# -------------------------------------------------------------------
def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print("✅ Connected to Neo4j.\n")
    except Exception as e:
        print("❌ Connection failed:", e)
        return

    # Get the first document's text from the graph to use as query
    with driver.session() as session:
        first_doc = session.run(
            "MATCH (d:Document)-[:CONTAINS]->(s:Span) WHERE d.document_type <> 'upload' "
            "RETURN d.id AS doc_id, s.text AS text ORDER BY s.span_index"
        ).data()
        if not first_doc:
            print("❌ No documents found in the graph.")
            driver.close()
            return
        # Reconstruct full text
        query_text = " ".join(r["text"] for r in first_doc)
        query_doc_id = first_doc[0]["doc_id"]
        print(f"🔍 Using document {query_doc_id} as query (first doc in graph).")
        print(f"   Preview: {query_text[:200]}...\n")

    print("🚀 Finding similar contracts...")
    similar = find_similar_contracts_via_spans(driver, query_text, top_k=3)

    if not similar:
        print("No similar contracts found.")
    else:
        for i, doc in enumerate(similar, 1):
            print(f"\n📄 Rank {i}: Document {doc['doc_id']} (similarity: {doc['similarity']})")
            # Print a summary of annotations (Entailment/Contradiction only)
            for ann in doc["annotations"]:
                if ann["choice"] in ("Entailment", "Contradiction"):
                    evidence_preview = (ann["evidence"][0][:80] + "...") if ann["evidence"] else ""
                    print(f"  • {ann['key']}: {ann['choice']} – {evidence_preview}")
            # For brevity, we skip NotMentioned; you can uncomment to see all.

    driver.close()

if __name__ == "__main__":
    main()