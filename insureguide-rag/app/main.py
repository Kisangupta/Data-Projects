from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from app.rag import RAGEngine
from app.schemas import QueryRequest
from app.life_review import review_life_policy

app = FastAPI(
    title="InsureGuide RAG API",
    description="Evidence-grounded question answering over synthetic insurance documents.",
    version="2.0.0",
)
engine = RAGEngine()
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def load_demo_knowledge_base():
    docs = []
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        docs.extend(engine.parse_file(path.name, path.read_bytes()))
    if docs:
        engine.add_documents(docs)


# Serverless instances are ephemeral: load the small, public demo corpus at cold start.
load_demo_knowledge_base()


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InsureGuide</title><style>
:root{color-scheme:light}body{font:16px system-ui;max-width:960px;margin:36px auto;padding:0 20px;background:#f4f7fb;color:#172033}.hero{padding:30px;border-radius:18px;background:#102c46;color:white}.hero p{color:#d7e5f3;line-height:1.6}.pill{display:inline-block;background:#d9f4e5;color:#14532d;border-radius:20px;padding:5px 10px;font-size:12px;font-weight:700}.card{background:white;padding:22px;border:1px solid #dfe7f1;border-radius:14px;margin:16px 0}h1{margin:10px 0;font-size:36px}h2{font-size:18px}textarea{width:100%;min-height:110px;padding:12px;box-sizing:border-box;border:1px solid #cbd5e1;border-radius:9px;font:inherit}button{background:#145b8f;color:white;border:0;border-radius:8px;padding:11px 16px;margin:8px 5px 0 0;cursor:pointer;font-weight:600}.muted{color:#64748b;font-size:13px}.answer{white-space:pre-wrap;line-height:1.7}.cite{background:#f3f7fc;border-left:3px solid #7da5ce;padding:10px;margin:9px 0;font-size:13px;white-space:pre-wrap}.notice{background:#fff7e6;padding:12px;border-radius:10px;color:#744b00;font-size:13px}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}@media(max-width:700px){body{margin:18px auto}.hero{padding:22px}h1{font-size:30px}}</style><script>window.si=window.si||function(){(window.siq=window.siq||[]).push(arguments);};</script><script defer src="/_vercel/speed-insights/script.js"></script></head><body>
<section class="hero"><span class="pill">LIVE PORTFOLIO DEMO</span><h1>InsureGuide</h1><p>Ask questions across sample policy and compliance documents. Answers are grounded in retrieved passages, include source citations and abstain when evidence is insufficient.</p><div class="row"><span class="pill">TF-IDF retrieval</span><span class="pill">Groq LLM</span><span class="pill">Source citations</span><span class="pill">Abstention</span></div></section>
<section class="card"><h2>Knowledge base</h2><p id="status" class="muted">Connecting…</p><p class="muted">This public demo uses a bundled synthetic knowledge base. Documents are reloaded when a serverless instance starts.</p></section>
<section class="card"><h2>Ask InsureGuide</h2><textarea id="q" maxlength="2000" placeholder="What should a customer review before purchasing a policy?"></textarea><button onclick="ask()">Ask InsureGuide</button><p class="muted">Try: “What should a customer check before buying a policy?”</p></section>
<section class="card"><h2>Answer</h2><div id="answer" class="answer muted">Your answer will appear here.</div><div id="citations"></div></section>
<p class="notice">Portfolio demonstration only. Sample documents are synthetic and do not represent any insurer's actual terms. Do not enter personal, customer or confidential information. Verify real policy and regulatory information against official publications.</p>
<script>
const el=id=>document.getElementById(id);async function call(url,options={}){const r=await fetch(url,options);const d=await r.json();if(!r.ok)throw new Error(d.detail||"Request failed");return d}
async function status(){try{const d=await call("/health");el("status").textContent="Service online · "+d.indexed_chunks+" sample chunks indexed"}catch(e){el("status").textContent="Service status unavailable: "+e.message}}
async function ask(){const question=el("q").value.trim();if(question.length<3){el("answer").textContent="Enter a question of at least 3 characters.";return}el("answer").textContent="Retrieving evidence and generating an answer…";el("citations").replaceChildren();try{const d=await call("/query",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question,top_k:4})});el("answer").textContent=d.answer;const h=document.createElement("h3");h.textContent="Retrieved evidence";el("citations").append(h);for(const c of d.citations){const div=document.createElement("div");div.className="cite";div.textContent=c.source+" · Page "+(c.page??"N/A")+" · Similarity "+c.score+"\\n"+c.excerpt;el("citations").append(div)}}catch(e){el("answer").textContent=e.message}}
status();</script></body></html>"""


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": engine.count}


@app.post("/ingest/sample")
def ingest_sample():
    # Retained for API compatibility; sample documents are loaded automatically.
    return {"status": "ready", "chunks_added": 0, "total_chunks": engine.count}


@app.post("/query")
def query(req: QueryRequest):
    if engine.count == 0:
        raise HTTPException(409, "The demo knowledge base could not be loaded")
    return engine.query(req.question, req.top_k)


@app.post("/review/life-policy")
async def review_life_policy_endpoint(file: UploadFile = File(...)):
    """Analyse a customer-provided life insurance policy PDF for review points."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF policy document")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "The uploaded file is empty")
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "PDF must be 10 MB or smaller")
    try:
        docs = engine.parse_file(filename, raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not docs:
        raise HTTPException(422, "No readable text was found in this PDF. Scanned PDFs are not supported yet.")
    # Index this document for follow-up questions in the current serverless instance.
    engine.add_documents(docs)
    try:
        return review_life_policy(docs, engine.cfg)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
