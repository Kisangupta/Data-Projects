# InsureGuide — Evidence-Grounded Insurance Document Assistant

**InsureGuide** is a customer-focused insurance document companion. It helps people explore insurance information through cited answers and review a life insurance policy PDF for key terms, benefits, exclusions and clauses worth checking.

> **Portfolio demonstration only.** This is not financial, legal or insurance advice. The bundled knowledge base is synthetic. Do not upload customer PII, personal data or confidential employer documents. Verify all important terms with the insurer and the complete policy wording.

## Live demo

https://insureguide-rag.vercel.app/

## What it does

### 1. Ask the knowledge base
- Answers questions against a small bundled synthetic insurance corpus.
- Uses TF-IDF retrieval to find relevant passages.
- Sends retrieved evidence to the configured Groq chat model.
- Returns source excerpts and similarity scores.
- Abstains when evidence is too weak.

### 2. Review a life insurance policy PDF
- Upload a text-based PDF (maximum 10 MB).
- Extracts text with PyMuPDF and preserves page references.
- Produces a structured, customer-friendly review:
  - Policy summary and type (when stated)
  - Key terms
  - Benefits identified in the document
  - Customer attention points with severity
  - Exclusions and limits
  - Missing or unclear information
  - Questions to ask the insurer
- Does not claim that a term is illegal, unfair or below market standard.
- Does not invent market benchmarks or assume a missing clause is absent from the full policy.

## Screenshots / user journey

1. Open the live demo.
2. Ask a sample question in the knowledge-base panel.
3. Upload a text-based life policy PDF in the policy-review panel.
4. Review the structured findings and source page references.

## Architecture

```mermaid
flowchart TD
  A[Bundled sample docs] --> B[Text extraction]
  B --> C[Chunking and source metadata]
  C --> D[TF-IDF vectorization]
  D --> E[Cosine similarity retrieval]
  Q[User question] --> E
  E --> F[Top-k evidence]
  F --> G{Similarity threshold}
  G -->|Weak evidence| H[Abstain]
  G -->|Sufficient evidence| I[Groq grounded response]
  I --> J[Answer with citations]
  U[Life policy PDF] --> K[PDF validation]
  K --> L[PyMuPDF page extraction]
  L --> M[Policy review prompt]
  M --> N[Structured customer review JSON]
  N --> O[Frontend findings]
```

## Technology

- **Backend:** Python, FastAPI, Pydantic
- **Document parsing:** PyMuPDF
- **Knowledge-base retrieval:** scikit-learn TF-IDF and cosine similarity
- **LLM:** Groq API, configurable model
- **Frontend:** Responsive HTML, CSS and vanilla JavaScript
- **Testing:** Pytest and GitHub Actions CI
- **Deployment:** Vercel serverless Python runtime

## Run locally

Python 3.11 recommended.

```bash
git clone https://github.com/Kisangupta/Data-Projects.git
cd Data-Projects/insureguide-rag
python -m venv .venv
```

Activate the environment, then:

```bash
pip install -r requirements.txt
```

Set the following environment variables (never commit API keys):

- `GROQ_API_KEY`: your Groq API key
- `GROQ_MODEL`: `openai/gpt-oss-120b`
- `SIMILARITY_THRESHOLD`: `0.08`

Start the app:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. API documentation is at http://127.0.0.1:8000/docs.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Responsive InsureGuide frontend |
| GET | `/health` | Service health and indexed sample chunk count |
| POST | `/ingest/sample` | Compatibility endpoint; bundled samples load at startup |
| POST | `/query` | Evidence-grounded knowledge-base question |
| POST | `/review/life-policy` | Multipart PDF upload and structured life policy review |

### Policy review request

Send a multipart form with field name `file` containing a PDF. Maximum file size is 10 MB. The current parser extracts embedded PDF text; scanned/image-only PDFs requiring OCR are not supported.

## Deployment on Vercel

The project is configured for the Vercel Python/FastAPI runtime.

1. Import `Kisangupta/Data-Projects` into Vercel.
2. Set **Root Directory** to `insureguide-rag`.
3. Let Vercel detect the Python/FastAPI application; do not add a custom build or start command.
4. Configure `GROQ_API_KEY` as a secret environment variable. Also set `GROQ_MODEL=openai/gpt-oss-120b` and `SIMILARITY_THRESHOLD=0.08`.
5. Deploy and verify `/`, `/health` and `/docs`.

The bundled sample corpus is loaded in memory on cold start. Vercel serverless instances are ephemeral: uploaded documents are processed for the request and are not stored as a persistent knowledge base. Do not upload confidential or personal documents to this public portfolio demo.

## Limitations and responsible-use boundaries

- Scanned PDFs and OCR are not supported yet.
- Policy review is based only on text successfully extracted from the uploaded file.
- No market benchmarking, legal assessment, suitability recommendation or return verification is performed.
- AI-generated findings can be incomplete or incorrect; users must verify important terms against the full policy and insurer.
- Public demo is not production-hardened: authentication, rate limits, malware scanning, tenant isolation, retention controls and audit logging would be required before real customer use.
- No persistent user-document storage is provided.

## Tests

```bash
pytest -q
```

## Author

**Krishna Gupta** · [GitHub](https://github.com/Kisangupta)

Built to demonstrate applied NLP, document processing, retrieval, grounded generation, API engineering and responsible AI design.
