# SentinelGraph (v1.0 & v2.0)

SentinelGraph is a local-first Cyber Threat Intelligence (CTI) RAG and log-investigation workspace combining **CISA KEV**, **NVD**, and **MITRE ATT&CK** knowledge with session-scoped company log correlation. It pairs **BM25 + Qdrant hybrid retrieval (RRF)**, **cross-encoder reranking**, a persisted **NetworkX knowledge graph** (`3,814` nodes, `5,857` edges), and a **LangGraph verification/refusal workflow** (`llama3.2:3b` via Ollama) inside a 50/50 split **Streamlit + PyVis** UI, with v1.0 frozen at tag `v1.0.0` and v2.0 adding event-aware log parsing, `kb_only` / `correlated` / `logs_only` scope routing, and IOC graph seeding.

## Architecture, Setup, Usage & Structure

- **Ingestion & Normalization (`ingestion/`):** Normalizes CISA KEV, NVD, and MITRE ATT&CK records into deterministic chunk IDs (`cisa_kev:CVE-2021-44228#chunk_0`, `2,591` docs / `2,752` chunks), while `ingestion/log_loader.py` parses `.jsonl`, `.json`, `.csv`, and `.txt` company logs into event records and time windows with `IPv4`, `CVE-*`, and `T####` IOC extraction.
- **Hybrid Retrieval & Isolation (`embeddings/`, `retrieval/`):** Uses `all-MiniLM-L6-v2` embeddings in local Qdrant (`sentinelgraph_chunks`) fused with `rank-bm25` via RRF and reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2`; `retrieval/log_retriever.py` keeps uploaded logs in memory/session so the Qdrant KB and `evaluation/results.json` stay untouched.
- **Knowledge Graph & Workflow (`graph/`, `rag/workflow.py`):** Traverses a persisted NetworkX `MultiDiGraph` (`threat_graph.pkl`) and runs `retrieve -> generate -> verify_evidence -> finalize / fallback` over `SentinelState` with `scope` defaulting to `kb_only` and accepting `[upload:...]` citations in `logs_only` and `correlated` modes.
- **UI & Evaluation (`app/streamlit_app.py`, `evaluation/`):** Provides a left-side investigation panel (uploader, scope toggle, verification/refusal banner, cited answer, expandable chunks), a right-side PyVis explorer (1-2 hop traversal, focus stepping, edge table), and the frozen v1.0 benchmark snapshot (`Recall@4`, `Precision@4`, `MRR`, grounding/refusal, latency).
- **Environment & Setup:** Built and run in the `sentinelgraph` Conda environment (Python 3.11) with Ollama running locally (`ollama pull llama3.2:3b`); avoid Apple's system Python 3.9 / stray `.venv` interpreters where ML packages are absent.
  ```bash
  conda activate sentinelgraph
  cd /Users/parvsaini/Desktop/SentinelGraph/SentinelGraph
  python -m pip install -r requirements.txt
  ollama pull llama3.2:3b
  python -m rag.workflow --scope kb_only -q "What product, weaknesses, and remediation are linked to CVE-2021-44228?"
  python -m evaluation.evaluate
  python -m streamlit run app/streamlit_app.py
  SentinelGraph/
├── app/streamlit_app.py          # 50/50 Streamlit UI, uploader, scope controls & PyVis graph
├── embeddings/embedding_model.py # Cached MiniLM embedding generation
├── evaluation/                   # evaluate.py, test_questions.json, results.json (v1.0 snapshot)
├── graph/                        # entity_extractor.py, graph_builder.py, graph_retriever.py, ui_graph.py
├── ingestion/                    # cisa_loader.py, nvd_loader.py, mitre_loader.py, chunking.py, log_loader.py
├── rag/                          # baseline_rag.py, workflow.py (LangGraph + scope routing)
├── retrieval/                    # vector_search.py, hybrid_search.py, reranker.py, log_retriever.py
├── run_app.sh                    # Streamlit launcher
└── README.md
