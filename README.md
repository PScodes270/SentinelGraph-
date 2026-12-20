# SentinelGraph

Local Cyber Threat Intelligence (CTI) Retrieval-Augmented Generation (RAG) assistant combining hybrid lexical/dense search, cross-encoder reranking, a NetworkX knowledge graph, a LangGraph verification workflow, and a Streamlit investigation workspace.

## Architecture

- **Corpus & Normalization:** CISA KEV, MITRE ATT&CK, and NVD threat records normalized into unified documents and chunked for retrieval[cite: 14, 15].
- **Retrieval & Reranking:** Local Qdrant vector search, BM25 + Reciprocal Rank Fusion (RRF) hybrid retrieval, and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking (`retrieval/vector_search.py`, `retrieval/hybrid_search.py`, `retrieval/reranker.py`)[cite: 14, 15].
- **Knowledge Graph:** Persisted NetworkX threat graph (`threat_graph.pkl`) with entity extraction, graph building, 1-hop/2-hop neighborhood retrieval, and PyVis rendering (`graph/entity_extractor.py`, `graph/graph_builder.py`, `graph/graph_retriever.py`, `graph/visualize_graph.py`, `graph/ui_graph.py`)[cite: 14, 15].
- **Workflow (`rag/workflow.py`):** Stateful LangGraph pipeline (`retrieve -> generate -> verify_evidence -> finalize/fallback`) backed by Ollama (`llama3.2:3b`) with inline `[chunk_id]` citations and refusal routing for out-of-scope queries[cite: 14, 15].
- **Interface (`app/streamlit_app.py`):** Split investigation workspace with query/answer/chunks on the left, interactive PyVis graph explorer on the right, and a full-width benchmark snapshot below.

## Project Structure

- `app/streamlit_app.py` — Streamlit UI and interactive graph explorer.
- `rag/baseline_rag.py` — CLI RAG pipeline with hybrid retrieval and reranking toggle[cite: 15].
- `rag/workflow.py` — LangGraph workflow with evidence verification and fallback routing[cite: 14, 15].
- `retrieval/` — Vector search, hybrid RRF retriever, and cross-encoder reranker[cite: 14, 15].
- `graph/` — Entity extractor, NetworkX graph builder, retriever, and PyVis UI helpers[cite: 14, 15].
- `evaluation/` — Benchmark harness (`evaluate.py`), test questions (`test_questions.json`), and saved results (`results.json`)[cite: 14, 15].
- `run_app.sh` — Helper launcher script[cite: 14].

## Setup & Usage

Run commands from `/Users/parvsaini/Desktop/SentinelGraph/SentinelGraph` with your `sentinelgraph` environment active and Ollama running locally (`llama3.2:3b`)[cite: 14, 15]:

```bash
conda activate sentinelgraph
cd /Users/parvsaini/Desktop/SentinelGraph/SentinelGraph
ollama list
