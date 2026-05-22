# from __future__ import annotations

# import json
# import os
# import time

# import httpx
# import nest_asyncio
# from dotenv import load_dotenv
# from llama_index.core import (
#     Document,
#     PropertyGraphIndex,
#     Settings,
#     StorageContext,
#     load_index_from_storage,
# )
# from llama_index.core.indices.property_graph import SimpleLLMPathExtractor
# from llama_index.core.vector_stores import SimpleVectorStore
# from llama_index.embeddings.ollama import OllamaEmbedding
# from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
# from llama_index.llms.ollama import Ollama
# from neo4j import GraphDatabase

# from milestone_3.retrieval_types import (
#     RetrievalChunk,
#     RetrievalDiagnostics,
#     RetrievalMode,
#     RetrievalQuery,
#     RetrievalResult,
# )

# load_dotenv()
# nest_asyncio.apply()

# PERSIST_DIR = "./graph_index_storage"
# os.makedirs(PERSIST_DIR, exist_ok=True)

# _settings_initialized = False


# def _init_llama_settings() -> None:
#     global _settings_initialized
#     if _settings_initialized:
#         return
#     http_client = httpx.Client(timeout=httpx.Timeout(120.0, connect=60.0))
#     Settings.llm = Ollama(
#         model="gpt-oss:120b-cloud",
#         temperature=0,
#         request_timeout=120.0,
#         http_client=http_client,
#     )
#     Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text-v2-moe:latest")
#     Settings.chunk_size = 1024
#     _settings_initialized = True


# def _get_neo4j_store() -> Neo4jPropertyGraphStore:
#     return Neo4jPropertyGraphStore(
#         url=os.getenv("NEO4J_URL", "bolt://localhost:7687"),
#         username=os.getenv("NEO4J_USER", "neo4j"),
#         password=os.getenv("NEO4J"),
#         database="neo4j",
#     )


# def _graph_has_nodes() -> bool:
#     driver = GraphDatabase.driver(
#         os.getenv("NEO4J_URL", "bolt://localhost:7687"),
#         auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J")),
#     )
#     try:
#         with driver.session() as session:
#             result = session.run("MATCH (n:__Node__) RETURN n LIMIT 1")
#             return result.single() is not None
#     finally:
#         driver.close()


# def _index_exists() -> bool:
#     vector_store_path = os.path.join(PERSIST_DIR, "vector_store.json")
#     return os.path.exists(vector_store_path) and _graph_has_nodes()


# class GraphRetriever:
#     """LlamaIndex PropertyGraphIndex + Neo4j backed retriever."""

#     def __init__(self, chunks: list[RetrievalChunk]):
#         self._chunks = chunks
#         self._chunk_by_id = {c.chunk_id: c for c in chunks}
#         self._diag = RetrievalDiagnostics(mode=RetrievalMode.GRAPH, index_size=0)
#         self._query_engine = None
#         self._build_graph()

#     def _build_graph(self) -> None:
#         _init_llama_settings()
#         graph_store = _get_neo4j_store()

#         if _index_exists():
#             print("GraphRetriever: loading existing index from storage...")
#             vector_store = SimpleVectorStore.from_persist_path(
#                 os.path.join(PERSIST_DIR, "vector_store.json")
#             )
#             storage_context = StorageContext.from_defaults(
#                 graph_store=graph_store,
#                 vector_store=vector_store,
#                 persist_dir=PERSIST_DIR,
#             )
#             index = load_index_from_storage(storage_context)
#             print("GraphRetriever: index loaded.")
#         else:
#             print("GraphRetriever: building new index (this may take a while)...")
#             documents = [
#                 Document(
#                     text=chunk.text,
#                     metadata={
#                         "chunk_id": chunk.chunk_id,
#                         "contract_id": chunk.contract_id,
#                         "labels": json.dumps(chunk.labels),
#                     },
#                     excluded_embed_metadata_keys=["labels"],
#                     excluded_llm_metadata_keys=["labels"],
#                 )
#                 for chunk in self._chunks
#             ]
#             vector_store = SimpleVectorStore()
#             storage_context = StorageContext.from_defaults(
#                 graph_store=graph_store,
#                 vector_store=vector_store,
#             )
#             kg_extractor = SimpleLLMPathExtractor(
#                 llm=Settings.llm,
#                 max_paths_per_chunk=3,
#                 num_workers=1,
#             )
#             index = PropertyGraphIndex.from_documents(
#                 documents[:1],
#                 kg_extractors=[kg_extractor],
#                 storage_context=storage_context,
#                 show_progress=True,
#                 property_graph_store=graph_store,
#                 use_async=False,
#             )
#             vector_store.persist(persist_path=os.path.join(PERSIST_DIR, "vector_store.json"))
#             storage_context.persist(persist_dir=PERSIST_DIR)
#             print("GraphRetriever: index built and persisted.")

#         self._query_engine = index.as_query_engine()
#         self._diag.index_size = len(self._chunks)

#     def retrieve(self, query: RetrievalQuery) -> list[RetrievalResult]:
#         started = time.perf_counter()

#         response = self._query_engine.query(query.query_text)

#         results: list[RetrievalResult] = []
#         for node_with_score in getattr(response, "source_nodes", []):
#             metadata = node_with_score.node.metadata or {}
#             chunk_id = metadata.get("chunk_id")
#             chunk = self._chunk_by_id.get(chunk_id) if chunk_id else None
#             if chunk is None:
#                 continue
#             score = float(node_with_score.score or 0.0)
#             results.append(RetrievalResult(chunk=chunk, score=score, reason="graph"))

#         results.sort(key=lambda r: r.score, reverse=True)
#         results = results[: query.top_k]

#         elapsed_ms = (time.perf_counter() - started) * 1000
#         prev_count = self._diag.query_count
#         self._diag.query_count = prev_count + 1
#         self._diag.avg_latency_ms = (
#             self._diag.avg_latency_ms * prev_count + elapsed_ms
#         ) / self._diag.query_count

#         return results

#     @property
#     def diagnostics(self) -> RetrievalDiagnostics:
#         return self._diag