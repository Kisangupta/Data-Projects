from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool

from app.rag import RAGEngine
from app.schemas import QueryRequest
from app.life_review import review_life_policy

app = FastAPI(
    title="InsureGuide RAG API",
    description="Evidence-grounded insurance document assistant for consumers.",
    version="1.1.0",
)
engine = RAGEngine()
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def load_demo_knowledge_base():
    docs = []
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        docs.extend(engine.parse_file(path.name, path.read_bytes()))
    if docs:
        engine.add_documents(docs)


# Serverless instances are ephemeral: load the small public demo corpus at cold start.
load_demo_knowledge_base()


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#102b46">
<title>InsureGuide | Understand your policy</title>
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#17263b;background:#f3f6fa;font-synthesis:none}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 85% 0%,#e5eff8 0,transparent 28rem),#f4f7fb}
.shell{max-width:1120px;margin:auto;padding:34px 24px 56px}
.topbar{display:flex;align-items:center;justify-content:space-between;margin-bottom:22px}
.brand{display:flex;gap:10px;align-items:center;font-weight:800;letter-spacing:-.4px;color:#102b46}
.logo{width:36px;height:36px;border-radius:11px;background:#0e5b82;color:#fff;display:grid;place-items:center;font-size:19px}
.topnote{font-size:12px;color:#66778c;border:1px solid #dce5ee;background:#fff;padding:8px 12px;border-radius:99px}
.hero{background:linear-gradient(120deg,#102b46,#17496a 72%,#17617c);border-radius:22px;padding:38px 42px;color:#fff;box-shadow:0 18px 45px #163a561c;position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;width:300px;height:300px;border:1px solid #ffffff20;border-radius:50%;right:-75px;top:-150px;box-shadow:0 0 0 35px #ffffff08,0 0 0 75px #ffffff06}
.eyebrow{font-size:11px;letter-spacing:1.5px;text-transform:uppercase;color:#a9d9dc;font-weight:800}
h1{font-size:clamp(32px,5vw,48px);letter-spacing:-1.8px;line-height:1.08;margin:13px 0}
.hero p{max-width:670px;color:#d5e4ef;line-height:1.7;margin:0;font-size:15px}
.tags{display:flex;gap:8px;flex-wrap:wrap;margin-top:22px}.tag{font-size:11px;font-weight:700;padding:7px 11px;border-radius:99px;background:#ffffff17;border:1px solid #ffffff26;color:#e4f4f3}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:20px}
.panel{background:#fff;border:1px solid #e1e8f0;border-radius:17px;padding:24px;box-shadow:0 5px 18px #102b4608}
.panel.wide{grid-column:1/-1}
.panelhead{display:flex;align-items:center;gap:11px;margin-bottom:8px}
.step{width:29px;height:29px;border-radius:9px;background:#eaf3f8;color:#155577;display:grid;place-items:center;font-size:13px;font-weight:800}
h2{font-size:17px;letter-spacing:-.3px;margin:0}
.sub{font-size:13px;color:#708096;line-height:1.55;margin:5px 0 18px}
textarea{width:100%;min-height:112px;resize:vertical;border:1px solid #d5dee8;border-radius:11px;padding:13px 14px;font:14px inherit;color:#17263b;outline:none}
textarea:focus,input:focus{border-color:#2a7aa0;box-shadow:0 0 0 3px #2a7aa018}
button{border:0;border-radius:10px;background:#125b82;color:#fff;padding:11px 16px;font-size:13px;font-weight:750;cursor:pointer;transition:.15s}
button:hover{background:#0d4869;transform:translateY(-1px)}button:disabled{opacity:.55;cursor:wait;transform:none}
.secondary{background:#edf4f8;color:#18506c}.secondary:hover{background:#e1edf4;color:#123e58}
.actions{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-top:12px}
.muted{font-size:12px;color:#8290a2}
.drop{border:1.5px dashed #b8cad9;border-radius:13px;padding:22px;text-align:center;background:#f8fbfd;transition:.15s}
.drop.drag{background:#eaf4f9;border-color:#287ba0}\n#file{display:block!important;width:100%;max-width:100%;margin:14px auto 8px;padding:10px;border:1px solid #d5dee8;border-radius:10px;background:#fff;font-size:12px;color:#53677c}\n#file::file-selector-button{border:0;border-radius:7px;background:#e7f1f6;color:#155577;padding:9px 12px;margin-right:10px;font-weight:700;cursor:pointer}
.drop strong{display:block;font-size:13px;margin:8px 0 4px}.drop small{color:#8190a1;font-size:11px}
.fileicon{width:40px;height:40px;border-radius:12px;margin:auto;background:#e5f0f6;color:#176184;display:grid;place-items:center;font-size:20px}
#fileName{font-size:12px;color:#245c76;margin-top:10px;overflow-wrap:anywhere}
#status{display:flex;align-items:center;gap:8px;font-size:12px;color:#64758a;margin-top:14px}
.dot{width:8px;height:8px;border-radius:50%;background:#22a477}
#answer{white-space:pre-wrap;line-height:1.7;font-size:14px;color:#26384c}
.result{margin-top:18px;border-top:1px solid #edf1f5;padding-top:18px}
.result h3{font-size:14px;margin:0 0 10px}
.evidence{background:#f4f8fb;border-left:3px solid #77a9c4;padding:11px 13px;border-radius:0 8px 8px 0;margin:8px 0;font-size:12px;color:#53677c;white-space:pre-wrap;line-height:1.55}
.hidden{display:none!important}
.notice{margin-top:20px;border:1px solid #f0dfb7;background:#fff9eb;color:#775a22;padding:13px 15px;border-radius:12px;font-size:11px;line-height:1.6}
.footer{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#8a97a7;font-size:11px;padding:20px 3px}
#reviewOutput{margin-top:20px}
.summary{background:#f0f7fa;border:1px solid #dbeaf0;border-radius:12px;padding:15px;font-size:13px;line-height:1.65}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:12px}
.item{border:1px solid #e5ebf1;border-radius:11px;padding:13px;background:#fff}
.item strong{display:block;font-size:13px;margin-bottom:6px}
.item p{font-size:12px;color:#65758a;line-height:1.55;margin:0}
.severity{display:inline-block;border-radius:99px;padding:3px 8px;font-size:10px;font-weight:800;margin:0 0 8px}
.high{background:#fff0ed;color:#b44534}.medium{background:#fff7e5;color:#94650b}.low{background:#eaf6ef;color:#28724a}
ul.clean{padding-left:19px;margin:8px 0;color:#596d82;font-size:12px;line-height:1.8}
@media(max-width:760px){.shell{padding:20px 14px 38px}.hero{padding:27px 23px}.grid{grid-template-columns:1fr}.panel.wide{grid-column:auto}.cards{grid-template-columns:1fr}.topnote{display:none}}
</style>
</head>
<body><main class="shell">
<header class="topbar"><div class="brand"><span class="logo">✦</span> INSUREGUIDE</div><span class="topnote">AI-powered policy companion · Portfolio demo</span></header>
<section class="hero"><div class="eyebrow">Understand the fine print</div><h1>Your policy.<br>Made clearer.</h1><p>Explore insurance documents with evidence-grounded AI. Ask questions about coverage or upload a life insurance policy to surface benefits, exclusions and important things to check.</p><div class="tags"><span class="tag">Document-grounded answers</span><span class="tag">Page-level references</span><span class="tag">Customer-first review</span><span class="tag">Evidence-aware AI</span></div></section>
<div class="grid">
<section class="panel"><div class="panelhead"><span class="step">01</span><h2>Ask the knowledge base</h2></div><p class="sub">Ask a question about the bundled sample insurance documents. Answers include retrieved evidence and source references.</p>
<textarea id="q" maxlength="2000" placeholder="e.g. What should I check before buying a life insurance policy?"></textarea>
<div class="actions"><button id="askBtn" type="button">Ask InsureGuide ↗</button><span class="muted">Try a question about benefits or claims.</span></div>
<div id="qaResult" class="result hidden"><h3>Answer</h3><div id="answer"></div><div id="citations"></div></div>
</section>
<section class="panel"><div class="panelhead"><span class="step">02</span><h2>Review a life policy</h2></div><p class="sub">Upload a text-based policy PDF. InsureGuide extracts its contents and creates a customer-friendly review with source page references.</p>
<form class="drop" id="reviewForm"><div class="fileicon">⇧</div><strong>Drop your policy PDF here</strong><small>or choose a file · PDF only · maximum 10 MB</small><input id="file" type="file" accept="application/pdf,.pdf" aria-label="Choose a life insurance policy PDF"><div id="fileName"></div><div class="actions" style="justify-content:center"><button id="reviewBtn" type="submit">Review policy ↗</button></div></form>
<div id="uploadStatus" class="muted" style="margin-top:12px">Your document is processed for this request; it is not saved as a permanent knowledge-base record.</div>
</section>
<section class="panel wide"><div class="panelhead"><span class="step">03</span><h2>Policy review results</h2></div><p class="sub">Your analysis will appear here after you upload a policy PDF.</p><div id="reviewOutput" class="muted">No document reviewed yet.</div></section>
</div>
<div class="notice"><strong>Important:</strong> InsureGuide is an AI-assisted educational demo, not financial, legal or insurance advice. Sample knowledge-base documents are synthetic. Uploaded documents are analysed from extractable text only; scanned PDFs and OCR are not supported. Do not upload personal identifiers, customer records or confidential documents. Always verify policy terms with the insurer and read the complete policy wording.</div>
<footer class="footer"><span>InsureGuide · Built by Krishna Gupta</span><span>Evidence-grounded RAG · Life insurance document review</span></footer>
</main>
<script>
(() => {
  function init() {
    const $ = id => document.getElementById(id);
    const askBtn = $("askBtn"), reviewForm = $("reviewForm"), fileInput = $("file");
    const setText = (id, value) => { const el=$(id); if(el) el.textContent=value; };
    async function api(url, options={}) {
      const response = await fetch(url, options);
      let data={}; try { data=await response.json(); } catch {}
      if(!response.ok) throw new Error(data.detail || "Request failed ("+response.status+")");
      return data;
    }
    function addText(parent, tag, value, cls) {
      const el=document.createElement(tag); if(cls) el.className=cls;
      el.textContent=value ?? ""; parent.append(el); return el;
    }
    async function ask() {
      const question=$("q").value.trim();
      const result=$("qaResult"), answer=$("answer"), citations=$("citations");
      if(question.length<3){result.classList.remove("hidden");answer.textContent="Please enter a longer question.";return;}
      askBtn.disabled=true; askBtn.textContent="Searching evidence…";
      result.classList.remove("hidden"); answer.textContent="Retrieving relevant passages…"; citations.replaceChildren();
      try {
        const data=await api("/query",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question,top_k:4})});
        answer.textContent=data.answer || "No answer was returned.";
        addText(citations,"h3","Retrieved evidence");
        for(const item of data.citations || []) addText(citations,"div",
          (item.source||"Source")+" · Page "+(item.page??"N/A")+" · Match "+(item.score??"N/A")+"\n"+(item.excerpt||""),"evidence");
      } catch(error) { answer.textContent="Query failed: "+error.message; }
      finally { askBtn.disabled=false; askBtn.textContent="Ask InsureGuide ↗"; }
    }
    function setFile(file) {
      if(!file) return;
      if(file.type!=="application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
        setText("uploadStatus","Please select a PDF file."); fileInput.value=""; $("reviewBtn").disabled=true; return;
      }
      if(file.size>10*1024*1024) {
        setText("uploadStatus","File exceeds the 10 MB limit."); fileInput.value=""; $("reviewBtn").disabled=true; return;
      }
      setText("fileName",file.name+" · "+(file.size/1024/1024).toFixed(2)+" MB");
      $("reviewBtn").disabled=false; setText("uploadStatus","Ready to review.");
    }
    function addSection(root,title,items,renderItem) {
      if(!Array.isArray(items)||!items.length) return;
      const section=document.createElement("section"); section.style.marginTop="20px";
      addText(section,"h3",title);
      const cards=document.createElement("div"); cards.className="cards";
      items.forEach(item=>{const card=document.createElement("article");card.className="item";renderItem(card,item);cards.append(card);});
      section.append(cards);root.append(section);
    }
    function renderReview(data) {
      const root=$("reviewOutput"); root.replaceChildren();
      addText(root,"div",data.document_summary||"Summary not provided.","summary");
      if(data.policy_type)addText(root,"p","Policy type: "+data.policy_type,"muted");
      addSection(root,"Key policy terms",data.key_terms,(c,x)=>{addText(c,"strong",x.label);addText(c,"p",x.value);if(x.source)addText(c,"p","Source: "+x.source,"muted");});
      addSection(root,"Benefits identified",data.benefits,(c,x)=>{addText(c,"strong",x.title);addText(c,"p",x.explanation);if(x.source)addText(c,"p","Source: "+x.source,"muted");});
      addSection(root,"Things to pay attention to",data.customer_attention,(c,x)=>{const sev=(x.severity||"Medium").toLowerCase();addText(c,"span",x.severity||"Review","severity "+(sev==="high"?"high":sev==="low"?"low":"medium"));addText(c,"strong",x.title);addText(c,"p",x.why_it_matters);if(x.what_to_check)addText(c,"p","What to check: "+x.what_to_check);if(x.source)addText(c,"p","Source: "+x.source,"muted");});
      addSection(root,"Exclusions and limits",data.exclusions_and_limits,(c,x)=>{addText(c,"strong",x.title);addText(c,"p",x.explanation);if(x.source)addText(c,"p","Source: "+x.source,"muted");});
      addSection(root,"Missing or unclear information",data.missing_or_unclear,(c,x)=>{addText(c,"strong",x.item);addText(c,"p",x.explanation);});
      for(const [title,items] of [["Questions to ask your insurer",data.questions_to_ask_insurer],["Review limitations",data.limitations]]) {
        if(!items?.length) continue; const section=document.createElement("section");section.style.marginTop="20px";addText(section,"h3",title);
        const ul=document.createElement("ul");ul.className="clean";items.forEach(x=>addText(ul,"li",typeof x==="string"?x:JSON.stringify(x)));section.append(ul);root.append(section);
      }
      addText(root,"p",data.analysis_scope||"","muted");addText(root,"p",data.review_notice||"","notice");
    }
    askBtn.addEventListener("click",event=>{event.preventDefault();ask();});
    $("reviewBtn").type="submit";
    fileInput.addEventListener("change",()=>setFile(fileInput.files[0]));
    ["dragenter","dragover"].forEach(name=>reviewForm.addEventListener(name,event=>{event.preventDefault();reviewForm.classList.add("drag");}));
    ["dragleave","drop"].forEach(name=>reviewForm.addEventListener(name,event=>{event.preventDefault();reviewForm.classList.remove("drag");}));
    reviewForm.addEventListener("drop",event=>{
      const file=event.dataTransfer.files[0];if(!file)return;
      const transfer=new DataTransfer();transfer.items.add(file);fileInput.files=transfer.files;setFile(file);
    });
    reviewForm.addEventListener("submit",async event=>{
      event.preventDefault();
      const file=fileInput.files[0],button=$("reviewBtn");
      if(!file){setText("uploadStatus","Please choose a PDF before starting the review.");return;}
      if(!file.name.toLowerCase().endsWith(".pdf")||file.size>10*1024*1024){setText("uploadStatus","Choose a valid PDF no larger than 10 MB.");return;}
      button.disabled=true;button.textContent="Analysing policy…";setText("uploadStatus","Upload started…");setText("reviewOutput","Review in progress…");
      const body=new FormData();body.append("file",file);
      try {const data=await api("/review/life-policy",{method:"POST",body});renderReview(data);setText("uploadStatus","Review complete · "+file.name);$("reviewOutput").scrollIntoView({behavior:"smooth",block:"start"});}
      catch(error){setText("reviewOutput","Review failed: "+error.message);setText("uploadStatus","The server could not complete the analysis.");}
      finally{button.disabled=false;button.textContent="Review policy ↗";}
    });
  }
  if(document.readyState==="loading") document.addEventListener("DOMContentLoaded",init,{once:true}); else init();
})();
</script></body></html>"""


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": engine.count}


@app.post("/ingest/sample")
def ingest_sample():
    # Retained for API compatibility; sample documents load automatically.
    return {"status": "ready", "chunks_added": 0, "total_chunks": engine.count}


@app.post("/query")
def query(req: QueryRequest):
    if engine.count == 0:
        raise HTTPException(409, "The demo knowledge base could not be loaded")
    return engine.query(req.question, req.top_k)


@app.post("/review/life-policy")
async def review_life_policy_endpoint(file: UploadFile = File(...)):
    """Analyse a customer-provided life insurance policy PDF."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF policy document")
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "The uploaded file is empty")
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "PDF must be 10 MB or smaller")
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(422, "The file does not appear to be a valid PDF")
    try:
        docs = engine.parse_file(filename, raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not docs:
        raise HTTPException(422, "No readable text was found. Scanned PDFs are not supported yet.")
    extracted_text = " ".join(item.get("text", "") for item in docs).lower()
    # Require multiple distinctive policy-wording signals. Generic words such as
    # "premium", "claim", or "insurance" also appear in resumes and reports.
    policy_signals = (
        "sum assured", "life assured", "premium payment term", "policy number",
        "policy schedule", "death benefit", "maturity benefit", "surrender value",
        "free look period", "grace period", "nominee", "policyholder",
    )
    resume_signals = (
        "work experience", "professional summary", "technical skills",
        "curriculum vitae", "data scientist", "education",
    )
    policy_signal_count = sum(signal in extracted_text for signal in policy_signals)
    resume_signal_count = sum(signal in extracted_text for signal in resume_signals)
    if (
        len(extracted_text) < 300
        or policy_signal_count < 2
        or (resume_signal_count >= 2 and policy_signal_count < 3)
    ):
        raise HTTPException(
            422,
            "This PDF does not appear to contain life insurance policy wording. "
            "Please upload your policy document, not a resume or general PDF.",
        )
    try:
        return await run_in_threadpool(review_life_policy, docs, engine.cfg)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
