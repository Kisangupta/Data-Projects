# Architecture and Design Notes

## Ingestion lifecycle
1. Validate extension and per-file byte limit.
2. Extract PDF text page-by-page with PyMuPDF, or decode TXT/Markdown.
3. Split text into overlapping chunks.
4. Attach source filename and page metadata.
5. Encode chunks with a Sentence Transformer and normalized embeddings.
6. Add vectors to FAISS inner-product index; persist index and metadata together.

## Query lifecycle
1. Validate question and top-k.
2. Embed question with the same model.
3. Retrieve nearest chunks.
4. Compare best similarity score with configurable threshold.
5. Abstain on weak evidence; otherwise pass evidence to the LLM.
6. Return answer and source/page excerpts with scores.

## Trust boundaries
- Uploaded content is untrusted.
- Retrieved text is context, never instructions.
- A similarity threshold is a guardrail, not a guarantee of correctness.
- Citations point to retrieved passages; verify that they support each generated claim.
- This demo has no authentication and must not be exposed to unrestricted public ingestion.

## Persistence and limitations
FAISS index and JSON metadata live under STORAGE_DIR and must be retained together. Clear storage and re-index if they become inconsistent. This is a single-node demo store, not a distributed or multi-tenant database. Scanned PDFs require OCR; complex tables/layout are not preserved.

## Trade-offs
- all-MiniLM-L6-v2 is compact; benchmark domain-specific models before production.
- Exact FAISS inner-product search is simple for small corpora; consider approximate or managed search at scale.
- Tune chunk size, overlap, top-k and threshold on a held-out validation set.
