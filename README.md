# SentinelGraph

A local threat intelligence assistant and retrieval pipeline I've been building around CISA KEV, MITRE ATT&CK, and NVD data.

The goal of the project is to combine semantic vector search, keyword matching (BM25 + Reciprocal Rank Fusion), cross-encoder reranking, and a NetworkX knowledge graph with a local LLM (`llama3.2:3b` via Ollama) so answers stay grounded in actual records instead of guessing.

## What's Built So Far

- **Data normalization (`ingestion/`):** Parses raw CISA KEV, MITRE ATT&CK, and NVD records into a shared schema (`2,591` unique normalized documents) and splits them into `2,752` overlapping chunks.
- **Embeddings & vector search (`embeddings/`, `retrieval/vector_search.py`):** Embeds chunks locally with `all-MiniLM-L6-v2` (384-dim cosine vectors) and indexes them in a local embedded Qdrant collection (`sentinelgraph_chunks`).
- **Baseline RAG CLI (`rag/baseline_rag.py`):** Connects retrieval to `llama3.2:3b` via Ollama with CLI flags (`-q`, `-k`, `-s`, `--mode`, `--no-rerank`) and strict context-only instructions so it refuses or admits when context isn't available.
- **Evaluation script (`eval/run_eval.py`):** Checks behavior across exact CVE lookups, MITRE ATT&CK queries, KEV remediation, aggregation/count limits, and out-of-scope prompts.
- **Hybrid search (`retrieval/hybrid_search.py`):** Combines BM25 lexical search with Qdrant dense search using Reciprocal Rank Fusion (RRF) so exact IDs like `CVE-2021-44228` aren't missed by pure semantic similarity.
- **Cross-encoder reranking (`retrieval/reranker.py`):** Reranks candidate chunks using `cross-encoder/ms-marco-MiniLM-L-6-v2` before sending context to the LLM.
- **Knowledge graph & visualization (`graph/`):** Extracts CVEs, weaknesses (CWEs), techniques, tactics, vendors, and products into a NetworkX graph (`3,814` nodes and `5,857` edges) and exports interactive PyVis subgraphs to HTML.

## Project Structure

```text
SentinelGraph/
├── data/
│   ├── raw/
│   └── processed/
├── embeddings/
│   └── embedding_model.py
├── eval/
│   └── run_eval.py
├── graph/
│   ├── entity_extractor.py
│   ├── graph_builder.py
│   └── visualize_graph.py
├── ingestion/
│   ├── document_processor.py
│   ├── cisa_loader.py
│   ├── nvd_loader.py
│   ├── mitre_loader.py
│   └── chunking.py
├── rag/
│   └── baseline_rag.py
└── retrieval/
    ├── vector_search.py
    ├── hybrid_search.py
    └── reranker.py
