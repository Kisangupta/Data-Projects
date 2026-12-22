# InsureGuide — Evidence-Grounded Insurance Document Assistant

A portfolio-grade Retrieval-Augmented Generation (RAG) application for searching insurance policy, claims and compliance documents. It ingests PDFs and text files, retrieves semantically relevant passages, generates evidence-constrained answers and returns source/page citations. When evidence is weak, it abstains instead of guessing.

> **Portfolio demo, not a production insurance product.** Bundled content is synthetic. Do not upload customer PII, personal data or confidential employer documents. Verify real policy and regulatory information against current official publications.

## Problem
Insurance documents are lengthy and difficult to search. Keyword search misses semantically relevant clauses, while unconstrained chatbots can hallucinate. InsureGuide demonstrates a traceable workflow: retrieve first, constrain generation to retrieved evidence, cite sources and abstain when evidence is insufficient.

## Architecture
```mermaid
flowchart TD
 A[PDF / TXT / MD] --> B[Validation and parsing]
 B --> C[Chunking with source and page metadata]
 C --> D[Sentence Transformer embeddings]
 D --> E[FAISS cosine-similarity index]
 Q[Question] --> F[Question embedding]
 F --> E
 E --> G[Top-k evidence passages]
 G --> H{Similarity threshold}
 H -->|Weak evidence| I[Abstain]
 H -->|Sufficient evidence| J[Grounded LLM prompt]
 J --> K[Groq-hosted Llama]
 K --> L[Answer with citations]
```

## Stack
- **API/UI:** FastAPI, Pydantic, responsive HTML/JavaScript
- **Parsing:** PyMuPDF with page metadata
- **Embeddings:** Sentence Transformers `all-MiniLM-L6-v2`
- **Vector retrieval:** FAISS exact inner-product search over normalized vectors
- **Generation:** Groq API with configurable Llama model
- **Packaging/deployment:** Docker for local use; Vercel Python/FastAPI serverless runtime for the public demo
- **Quality:** Pytest and GitHub Actions CI

## Features
- PDF, TXT and Markdown ingestion with a 15 MB per-file limit
- Page-aware chunks and source metadata
- Semantic top-k retrieval and similarity threshold
- Evidence-constrained generation with prompt-injection boundary instructions
- Deterministic insufficient-evidence fallback
- Source excerpts, page references and retrieval scores
- Health endpoint and interactive API documentation
- Synthetic demo knowledge base; no employer or customer data

## Run locally
Python 3.11 recommended. A Groq API key is required for generated answers; retrieval can be demonstrated without it.

```bash
git clone https://github.com/Kisangupta/Data-Projects.git
cd Data-Projects/insureguide-rag
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env` (never commit secrets), then run:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, index the sample documents and ask a question. API docs: http://127.0.0.1:8000/docs.

## API
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service status and indexed chunk count |
| POST | `/ingest/sample` | Index synthetic sample documents |
| POST | `/ingest/upload` | Upload PDF/TXT/MD |
| POST | `/query` | Retrieve evidence and generate answer |

## Evaluation
A starter set is in `evaluation/questions.json`. It includes answerable and should-abstain examples; it is not a statistically meaningful benchmark. For a credible evaluation, report Retrieval Recall@k, MRR/nDCG, faithfulness, citation precision, abstention precision/recall, latency and token cost on a manually reviewed held-out dataset. No accuracy score is claimed until that evaluation is run.

## Run tests
```bash
pytest -q
```

## Deployment on Vercel (free Hobby demo)

The project is configured for Vercel's native Python/FastAPI runtime. The serverless version uses lightweight TF-IDF retrieval instead of Sentence Transformers and FAISS, and loads the bundled synthetic sample documents into memory when an instance starts.

1. Import `Kisangupta/Data-Projects` into Vercel.
2. Set the Vercel project **Root Directory** to `insureguide-rag`.
3. Let Vercel detect the Python/FastAPI framework. Do not set a custom build or start command.
4. Add these environment variables:
   - `GROQ_API_KEY`: your Groq API key (secret)
   - `GROQ_MODEL`: `openai/gpt-oss-120b`
   - `SIMILARITY_THRESHOLD`: `0.08`
5. Deploy. The public homepage is the recruiter demo; `/health` reports service status and indexed sample chunks, and `/docs` exposes the API schema.

The Vercel version is intentionally a controlled portfolio demo: it uses a small bundled synthetic corpus and in-memory retrieval. Serverless instances can restart, so user uploads and runtime changes are not persistent. The public demo does not expose document upload. Do not submit confidential, personal or customer information.

For local Docker development, the Dockerfile remains available. For production insurance use, add authentication, tenant isolation, persistent storage, rate limits, audit logs, upload scanning and a reviewed evaluation benchmark.

## Limitations and next steps
- Scanned PDFs need OCR; current parsing extracts embedded text.
- Dense-only retrieval; hybrid BM25 + vector retrieval and cross-encoder reranking are future improvements.
- Local FAISS persistence is single-node and not multi-tenant.
- Add authentication, tenant isolation, deletion/retention controls and audit logs before enterprise use.
- Build a larger labelled benchmark for groundedness, citations, abstention and prompt-injection regression.

## Author
**Krishna Gupta** · Data Scientist · [GitHub](https://github.com/Kisangupta)

Built to demonstrate applied NLP, retrieval systems, API engineering, evaluation thinking and responsible AI design.
