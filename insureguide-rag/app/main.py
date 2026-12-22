from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from app.rag import RAGEngine
from app.schemas import QueryRequest

app = FastAPI(title="InsureGuide RAG API", description="Evidence-grounded question answering over insurance documents.", version="1.1.0")
engine = RAGEngine()
MAX_FILE_BYTES = 15 * 1024 * 1024
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InsureGuide</title><style>
body{font:16px system-ui;max-width:960px;margin:36px auto;padding:0 20px;background:#f4f7fb;color:#172033}.hero{padding:28px;border-radius:18px;background:#102c46;color:white}.hero p{color:#d7e5f3}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:white;padding:22px;border:1px solid #dfe7f1;border-radius:14px;margin:16px 0}h1{margin:0;font-size:34px}h2{font-size:18px}textarea{width:100%;min-height:110px;padding:12px;box-sizing:border-box;border:1px solid #cbd5e1;border-radius:9px;font:inherit}button{background:#145b8f;color:white;border:0;border-radius:8px;padding:11px 16px;margin:8px 5px 0 0;cursor:pointer;font-weight:600}.muted{color:#64748b;font-size:13px}.answer{white-space:pre-wrap;line-height:1.6}.cite{background:#f3f7fc;border-left:3px solid #7da5ce;padding:10px;margin:9px 0;font-size:13px;white-space:pre-wrap}.notice{background:#fff7e6;padding:12px;border-radius:10px;color:#744b00;font-size:13px}@media(max-width:700px){.grid{grid-template-columns:1fr}}</style></head><body>
<section class="hero"><h1>InsureGuide</h1><p>Ask questions across policy and compliance documents. Answers are grounded in retrieved passages, with citations and an insufficient-evidence fallback.</p></section>
<div class="grid"><section class="card"><h2>1 · Build the knowledge base</h2><p class="muted">Index synthetic demo files or upload public PDF, TXT or Markdown documents. 15 MB per file.</p><button onclick="sample()">Index demo documents</button><p><input id="files" type="file" multiple accept=".pdf,.txt,.md"></p><button onclick="upload()">Upload documents</button><p id="status" class="muted" role="status">Loading service status…</p></section>
<section class="card"><h2>2 · Ask a question</h2><textarea id="q" maxlength="2000" placeholder="What should a customer review before purchasing a policy?"></textarea><button onclick="ask()">Ask InsureGuide</button></section></div>
<section class="card"><h2>Answer</h2><div id="answer" class="answer muted">Your answer will appear here.</div><div id="citations"></div></section><p class="notice">Demo only. Bundled content is synthetic. Never upload personal, customer or confidential employer data. Verify real policy and regulatory information against official publications.</p>
<script>
const el=id=>document.getElementById(id);async function call(url,options={}){const r=await fetch(url,options);const d=await r.json();if(!r.ok)throw new Error(d.detail||"Request failed");return d}
async function status(){try{const d=await call("/health");el("status").textContent="Service online · "+d.indexed_chunks+" indexed chunks"}catch(e){el("status").textContent=e.message}}
async function sample(){try{const d=await call("/ingest/sample",{method:"POST"});el("status").textContent="Indexed "+d.chunks_added+" chunks · "+d.total_chunks+" total"}catch(e){el("status").textContent=e.message}}
async function upload(){const fd=new FormData();for(const f of el("files").files)fd.append("files",f);try{const d=await call("/ingest/upload",{method:"POST",body:fd});el("status").textContent="Indexed "+d.chunks_added+" chunks · "+d.total_chunks+" total"}catch(e){el("status").textContent=e.message}}
async function ask(){const question=el("q").value.trim();if(question.length<3){el("answer").textContent="Enter a question of at least 3 characters.";return}el("answer").textContent="Retrieving evidence…";el("citations").replaceChildren();try{const d=await call("/query",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question,top_k:4})});el("answer").textContent=d.answer;const h=document.createElement("h3");h.textContent="Retrieved evidence";el("citations").append(h);for(const c of d.citations){const div=document.createElement("div");div.className="cite";div.textContent=c.source+" · Page "+(c.page??"N/A")+" · Similarity "+c.score+"\n"+c.excerpt;el("citations").append(div)}}catch(e){el("answer").textContent=e.message}}
status();</script></body></html>"""


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": engine.count}


@app.post("/ingest/sample")
def ingest_sample():
    docs = []
    for path in sorted(Path("data/sample_docs").glob("*.md")):
        docs.extend(engine.parse_file(path.name, path.read_bytes()))
    if not docs:
        raise HTTPException(500, "No sample documents are available")
    return {"status": "indexed", "chunks_added": engine.add_documents(docs), "total_chunks": engine.count}


@app.post("/ingest/upload")
async def ingest_upload(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Upload at least one file")
    docs = []
    for upload in files:
        name = Path(upload.filename or "upload").name
        if Path(name).suffix.lower() not in ALLOWED_SUFFIXES:
            raise HTTPException(400, f"Unsupported file type: {name}")
        raw = await upload.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(413, f"{name} exceeds the 15 MB limit")
        try:
            docs.extend(engine.parse_file(name, raw))
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, f"Could not parse {name}: {exc}") from exc
    if not docs:
        raise HTTPException(400, "No extractable text found")
    return {"status": "indexed", "chunks_added": engine.add_documents(docs), "total_chunks": engine.count}


@app.post("/query")
def query(req: QueryRequest):
    if engine.count == 0:
        raise HTTPException(409, "Index sample documents or upload files first")
    return engine.query(req.question, req.top_k)
