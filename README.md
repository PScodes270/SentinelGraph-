# SentinelGraph

**SentinelGraph** is a local-first **Cyber Threat Intelligence (CTI) Retrieval-Augmented Generation (RAG)** and **Knowledge Graph** investigation assistant. It unifies structured security advisories from **CISA KEV**, **NVD**, and **MITRE ATT&CK** into a hybrid vector + lexical search index, a NetworkX entity graph, a LangGraph evidence-verification workflow, and an interactive Streamlit workspace.

---

## Architecture Overview

SentinelGraph pairs unstructured text retrieval with multi-hop entity traversal so security analysts can trace vulnerabilities, weaknesses, affected products, and attack techniques with inline citations[cite: 14, 15]:

1. **Data Ingestion & Normalization (`ingestion/`)**
   - Normalizes CISA Known Exploited Vulnerabilities (KEV), NVD CVE records, and MITRE ATT&CK STIX objects into a unified schema with deterministic chunk IDs (e.g., `cisa_kev:CVE-2021-44228#chunk_0`).
2. **Hybrid Retrieval & Reranking (`retrieval/`)**
   - **Dense Vector Search:** Local Qdrant vector store using `all-MiniLM-L6-v2` embeddings[cite: 14, 15].
   - **Lexical Search + RRF:** BM25 keyword matching fused via Reciprocal Rank Fusion (RRF) to preserve exact identifier matches (`CVE-*`, `CWE-*`, `T1003`)[cite: 12, 14].
   - **Cross-Encoder Reranking:** Jointly scores top candidate chunks with `cross-encoder/ms-marco-MiniLM-L-6-v2` before generation[cite: 15].
3. **Threat Knowledge Graph (`graph/`)**
   - Extracts entities (`CVE`, `CWE`, `Product`, `Vendor`, `MITRE Technique`, `Tactic`) and directed relationships (`HAS_WEAKNESS`, `AFFECTS_PRODUCT`, `BELONGS_TO_TACTIC`) into a persisted NetworkX graph (`threat_graph.pkl`)[cite: 14, 15].
   - Supports seed matching, 1-hop / 2-hop neighborhood traversal, and interactive PyVis graph rendering[cite: 14, 15].
4. **Stateful Verification Workflow (`rag/workflow.py`)**
   - Built with **LangGraph** (`retrieve → generate → verify_evidence → finalize / fallback`) running locally on **Ollama (`llama3.2:3b`)**[cite: 14, 15].
   - Enforces inline `[chunk_id]` citations and routes unsupported or out-of-scope queries to a safe refusal fallback[cite: 14, 15].
5. **Evaluation & Investigation UI (`evaluation/`, `app/`)**
   - Benchmark harness measuring **Recall@K**, **Precision@K**, **MRR**, grounding/refusal accuracy, and latency across `vector`, `hybrid`, and `graph_workflow` modes[cite: 14, 15].
   - Two-column **Streamlit** workspace featuring query investigation, inline citations, retrieved evidence inspection, and an interactive knowledge graph explorer.

---

## Project Structure

```text
SentinelGraph/
├── app/
│   └── streamlit_app.py        # 2-column Streamlit threat investigation UI & graph explorer
├── evaluation/
│   ├── evaluate.py             # Benchmark harness (Recall@K, Precision@K, MRR, grounding, latency)
│   ├── test_questions.json     # Evaluation queries (CVE, ATT&CK, KEV, aggregation, out-of-scope)
│   └── results.json            # Latest benchmark metrics
├── graph/
│   ├── entity_extractor.py     # Security entity & relationship extraction
│   ├── graph_builder.py        # NetworkX graph construction & persistence
│   ├── graph_retriever.py      # Seed resolution & neighborhood triple extraction
│   ├── ui_graph.py             # Subgraph filtering & PyVis HTML rendering
│   └── visualize_query.py      # Query-level graph visualization helper
├── ingestion/                  # CISA KEV, NVD, and MITRE ATT&CK loaders & chunkers
├── rag/
│   ├── baseline_rag.py         # Linear dense/hybrid + reranker RAG CLI
│   └── workflow.py             # LangGraph stateful RAG + evidence verification pipeline
├── retrieval/
│   ├── vector_search.py        # Qdrant dense retrieval
│   ├── hybrid_search.py        # BM25 + dense RRF hybrid retriever
│   └── reranker.py             # Cross-encoder reranking
└── run_app.sh                  # Helper script to launch the Streamlit app
