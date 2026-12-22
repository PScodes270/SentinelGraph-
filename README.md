# SentinelGraph v2.0
### Cyber Threat Intelligence and Security Log Investigation using Graph-Enhanced RAG

SentinelGraph is a local-first cybersecurity investigation system that combines Retrieval-Augmented Generation (RAG), hybrid search, knowledge graphs, and security log analysis.

It integrates threat intelligence from CISA KEV, NIST NVD, and MITRE ATT&CK to provide context-aware, evidence-grounded answers to cybersecurity queries.

Version 2.0 extends the original knowledge-base RAG pipeline with session-scoped company security log ingestion and cross-source investigation.

The system uses Llama 3.2:3B through Ollama for local inference, eliminating the need for hosted LLM APIs.

## Key Features

**1. Hybrid Retrieval**
- Dense semantic search using Sentence Transformers and Qdrant.
- Sparse retrieval using BM25.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Cross-encoder reranking for improved relevance.

**2. Cyber Threat Intelligence**
- CISA Known Exploited Vulnerabilities (KEV).
- NIST National Vulnerability Database (NVD).
- MITRE ATT&CK techniques and mitigations.
- Document normalization, chunking, and metadata extraction.

**3. Knowledge Graph**
- Entity and relationship extraction from threat intelligence.
- Persistent NetworkX MultiDiGraph.
- CVE, CWE, MITRE technique, vendor, product, and tactic relationships.
- Graph-based context retrieval and interactive exploration.

**4. Security Log Investigation**
- Upload JSON, JSONL, CSV, and TXT security logs.
- Extract timestamps, IP addresses, hosts, users, CVEs, and MITRE identifiers.
- Parse events and group them into investigation windows.
- Correlate uploaded log evidence with the CTI knowledge base.

Uploaded logs remain session-scoped and are not inserted into the persistent CTI Qdrant collection.

**5. Three Investigation Scopes**

| Scope | Description |
|---|---|
| `kb_only` | Retrieves information from the persistent CTI knowledge base. |
| `logs_only` | Investigates uploaded security logs and associated graph entities. |
| `correlated` | Combines uploaded log evidence with CTI retrieval and graph context. |

**6. Evidence-Aware Workflow**

LangGraph orchestrates the investigation pipeline:

`Retrieve → Generate → Verify Evidence → Finalize / Fallback`

The workflow checks supporting evidence and citation markers before accepting generated responses. Unsupported answers can be routed to fallback responses.

**7. Local LLM Inference**
- Llama 3.2:3B using Ollama.
- Local inference without hosted LLM APIs.
- Context-grounded response generation.

## System Architecture

```mermaid
flowchart TD
    A["CISA KEV / NVD / MITRE ATT&CK"] --> B["Document Processing"]
    B --> C["Chunking and Embeddings"]
    C --> D["Qdrant Vector Database"]
    B --> E["NetworkX Knowledge Graph"]

    F["Company Security Logs"] --> G["Event Parsing and IOC Extraction"]
    G --> H["Session-Scoped Log Retrieval"]
    G --> I["Graph Seed Identification"]

    D --> J["Dense Retrieval"]
    D --> K["BM25 Retrieval"]
    J --> L["RRF Fusion"]
    K --> L
    L --> M["Cross-Encoder Reranking"]

    M --> N["LangGraph Workflow"]
    E --> N
    H --> N
    I --> N

    N --> O["Llama 3.2:3B via Ollama"]
    O --> P["Evidence Verification"]
    P --> Q["Final Answer / Fallback"]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| LLM | Llama 3.2:3B |
| Inference | Ollama |
| Embeddings | Sentence Transformers (MiniLM) |
| Vector Database | Qdrant |
| Sparse Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Knowledge Graph | NetworkX |
| Workflow | LangGraph |
| Frontend | Streamlit |
| Visualization | PyVis |

## Project Structure

```text
SentinelGraph/
│
├── app/
│   └── streamlit_app.py
│
├── embeddings/
│   └── embedding_model.py
│
├── eval/
│   └── run_eval.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── test_questions.json
│   └── results.json
│
├── graph/
│   ├── entity_extractor.py
│   ├── graph_builder.py
│   ├── graph_retriever.py
│   ├── ui_graph.py
│   └── visualization scripts
│
├── ingestion/
│   ├── cisa_loader.py
│   ├── nvd_loader.py
│   ├── mitre_loader.py
│   ├── document_processor.py
│   ├── chunking.py
│   ├── fetch_samples.py
│   └── log_loader.py
│
├── rag/
│   ├── baseline_rag.py
│   └── workflow.py
│
├── retrieval/
│   ├── vector_search.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   └── log_retriever.py
│
├── scripts/
├── requirements.txt
├── run_app.sh
└── README.md
```

## Installation and Setup

### Prerequisites
- Python 3.11 or later.
- Git.
- Ollama.

### 1. Clone the repository

```bash
git clone https://github.com/PScodes270/SentinelGraph-.git
cd SentinelGraph-
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Ollama

Install Ollama from https://ollama.com/ and download the model:

```bash
ollama pull llama3.2:3b
```

### 5. Prepare datasets

Fetch the CISA KEV catalog and configured NVD sample:

```bash
python -m ingestion.fetch_samples
```

Download the MITRE ATT&CK Enterprise STIX dataset from:

https://github.com/mitre-attack/attack-stix-data

Place the downloaded file at:

```text
data/raw/mitre/enterprise-attack.json
```

### 6. Build the knowledge base

Run the following commands in order:

```bash
python -m ingestion.mitre_loader
python -m ingestion.chunking
python -m embeddings.embedding_model
python -m retrieval.vector_search
python -m graph.graph_builder
```

### 7. Run SentinelGraph

```bash
chmod +x run_app.sh
./run_app.sh
```

Alternatively:

```bash
python -m streamlit run app/streamlit_app.py
```

## Evaluation

The current benchmark compares three retrieval configurations:

| Metric | Vector | Hybrid | Graph Workflow |
|---|---:|---:|---:|
| Recall@4 | 0.667 | 1.000 | 1.000 |
| Precision@4 | 0.167 | 0.250 | 0.250 |
| MRR | 0.444 | 0.833 | 1.000 |
| Grounding / Refusal | 0.400 | 0.600 | 0.800 |
| Average Latency | 7.816s | 6.699s | 5.484s |

These are preliminary results from the existing five-question benchmark, not independently reproduced measurements. The current evaluation uses simplified retrieval and grounding checks and should not be interpreted as proof of production-level reliability.

Evaluation script:

```bash
python -m evaluation.evaluate
```

## Data Isolation

- LLM inference runs locally through Ollama.
- The CTI knowledge base is stored locally using Qdrant.
- Uploaded company logs are processed in session memory.
- Uploaded logs are not added to the persistent CTI collection.
- Local datasets and database files are excluded from Git.

## Current Limitations

- Evidence verification requires stronger citation and semantic validation.
- The evaluation dataset needs expansion.
- More comprehensive testing is required.
- Large-scale security log processing and correlation need further optimization.

## Author

**Parv Saini**

GitHub: https://github.com/PScodes270

Repository: https://github.com/PScodes270/SentinelGraph-

---

SentinelGraph is an experimental cybersecurity engineering project intended to support threat intelligence research and security log investigation. It is not a replacement for enterprise SOC or incident response systems.
