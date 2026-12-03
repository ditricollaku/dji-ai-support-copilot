import os, re, sys, json, html, subprocess

DATA_PATH = "dji_manuals_top100.jsonl"
VEC_PATH = "dji_vectors.npy"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------- Data and chunking (same as the notebook) ----------
def load_pages():
    with open(DATA_PATH, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def chunk_pages(pages, max_words=250, overlap=40):
    chunks, step = [], max_words - overlap
    for p in pages:
        words = p["text"].split()
        pieces = [words] if len(words) <= max_words else [
            words[i:i + max_words] for i in range(0, len(words), step)]
        for piece in pieces:
            body = " ".join(piece)
            chunks.append({"doc_id": p["doc_id"], "product": p["product"],
                           "page": p["page"], "raw_text": body,
                           "text": f"Product: {p['product']} | Page {p['page']}\n{body}"})
    return chunks


# ---------- Index build mode ----------
# Run as a separate process (`python app.py --build-index`) so that embedding the
# 7,732 chunks on CPU never happens inside the main ZeroGPU process. CPU torch work
# in the main process can break ZeroGPU's GPU worker ("No CUDA GPUs are available").
if "--build-index" in sys.argv:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    chunks = chunk_pages(load_pages())
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    vecs = model.encode([c["text"] for c in chunks], batch_size=128,
                        normalize_embeddings=True, show_progress_bar=True)
    np.save(VEC_PATH, np.asarray(vecs, dtype="float32"))
    print(f"Saved {len(chunks):,} chunk embeddings to {VEC_PATH}")
    sys.exit(0)


# ---------- Main app ----------
try:                      # ZeroGPU Spaces: `spaces` must be imported before torch
    import spaces
    gpu = spaces.GPU
except ImportError:       # CPU / local
    gpu = lambda f: f

import numpy as np
import faiss
import torch
import gradio as gr
from sentence_transformers import SentenceTransformer
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          AutoModelForSequenceClassification)

ON_ZEROGPU = os.getenv("ZEROGPU") == "1"
DEVICE = "cuda" if (ON_ZEROGPU or torch.cuda.is_available()) else "cpu"
CLF_REPO = os.getenv("CLF_REPO", "bhavika-chandru/dji-ticket-classifier")
LLM_NAME = os.getenv("LLM_NAME", "Qwen/Qwen2.5-3B-Instruct" if DEVICE == "cuda"
                     else "Qwen/Qwen2.5-0.5B-Instruct")
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.59"))   # chosen on the calibration set (notebook Part 2A)
TOP_K = 6
REFUSAL = "I don't have that information."

CHUNKS = chunk_pages(load_pages())
if not os.path.exists(VEC_PATH):
    subprocess.run([sys.executable, os.path.abspath(__file__), "--build-index"], check=True)
VECTORS = np.load(VEC_PATH)
assert VECTORS.shape[0] == len(CHUNKS), "Embeddings out of sync with the corpus: delete dji_vectors.npy"
INDEX = faiss.IndexFlatIP(VECTORS.shape[1])
INDEX.add(VECTORS)
DOC_TO_INDICES = {}
for i, c in enumerate(CHUNKS):
    DOC_TO_INDICES.setdefault(c["doc_id"], []).append(i)

# ---------- Product detection (same as the notebook) ----------
AMBIGUOUS_ALIASES = {"fpv", "flip", "neo", "focus", "mic", "spark", "terra"}

def expand_product_name(name):
    name = name.lower().strip()
    names = {name}
    m = re.match(r"^(.*?)\s*\((.*?)\)\s*$", name)
    if m:
        names |= {m.group(1).strip(), m.group(2).strip()}
    if " / " in name:
        first, *rest = [s.strip() for s in name.split(" / ")]
        toks = first.split()
        names.add(first)
        for r in rest:
            names.add(" ".join(toks[:len(toks) - len(r.split())] + r.split()))
        names.discard(name)
    return names

aliases = set()
for doc_id, prod in {c["doc_id"]: c["product"] for c in CHUNKS}.items():
    for full in expand_product_name(prod):
        short = re.sub(r"^dji\s+", "", full).strip()
        for a in {full, short}:
            if len(a) >= 3 and a not in AMBIGUOUS_ALIASES:
                aliases.add((a, doc_id))
        if short in AMBIGUOUS_ALIASES:
            aliases.add((f"dji {short}", doc_id))
PRODUCT_ALIASES = sorted(aliases, key=lambda x: len(x[0]), reverse=True)

def detect_products(question):
    q, matched = question.lower(), []
    for alias, doc_id in PRODUCT_ALIASES:
        pat = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9+])"
        if re.search(pat, q):
            if doc_id not in matched:
                matched.append(doc_id)
            q = re.sub(pat, " ", q)
    return matched

def retrieve(question, qv, k=TOP_K):
    docs = detect_products(question)
    ids = [i for d in docs for i in DOC_TO_INDICES.get(d, [])]
    if ids:
        scores = VECTORS[ids] @ qv[0]
        top = np.argsort(-scores)[:k]
        return [(float(scores[j]), CHUNKS[ids[j]]) for j in top], docs
    s, i = INDEX.search(qv, k)
    return [(float(a), CHUNKS[b]) for a, b in zip(s[0], i[0]) if b >= 0], docs

# ---------- Models: all placed on DEVICE at startup (ZeroGPU pattern) ----------
embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
embedder.to(DEVICE)

llm_tok = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(
    LLM_NAME, dtype=torch.float16 if DEVICE == "cuda" else torch.float32)
llm.to(DEVICE)
llm.eval()

clf_tok = AutoTokenizer.from_pretrained(CLF_REPO)
clf = AutoModelForSequenceClassification.from_pretrained(CLF_REPO)
clf.to(DEVICE)
clf.eval()

SYSTEM_RAG = """You are the DJI AI Technical Support Assistant.
Answer the customer's question using ONLY the provided DJI manual excerpts.
Extract all relevant numbers, steps, or rules directly from the excerpts. If a rule states that only one mode is supported, state clearly that other modes are not supported.
ONLY if the excerpts contain zero relevant information (or the question is about a non-DJI product), respond with nothing except: "I don't have that information."
Never add "I don't have that information." after giving an answer.
Keep answers concise (2 to 4 sentences) and cite the manual and page like [DJI D-RTK 3, p. 11]."""

def ask_llm(user_prompt, max_new_tokens=180):
    msgs = [{"role": "system", "content": SYSTEM_RAG},
            {"role": "user", "content": user_prompt}]
    text = llm_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = llm_tok(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=llm_tok.eos_token_id)
    return llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

# ---------- GPU function: every torch call happens inside it ----------
@gpu
def copilot_gpu(ticket):
    # 1. Ticket routing (fine-tuned DistilBERT)
    enc = clf_tok(ticket, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(clf(**enc).logits.float(), dim=-1)[0].cpu().tolist()
    queue_probs = {clf.config.id2label[i]: p for i, p in enumerate(probs)}

    # 2. Product-scoped retrieval + similarity gate
    qv = np.asarray(embedder.encode([ticket], normalize_embeddings=True,
                                    convert_to_numpy=True), dtype="float32")
    retrieved, docs = retrieve(ticket, qv)
    top = retrieved[0][0] if retrieved else 0.0
    gated = top < MIN_SCORE

    # 3. Grounded answer (only if the gate passes)
    if gated:
        answer = REFUSAL
    else:
        context = "\n\n".join(f"[{c['product']}, p. {c['page']}]\n{c['raw_text']}" for _, c in retrieved)
        answer = ask_llm(f"Manual Excerpts:\n{context}\n\nCustomer Question: {ticket}")
    return queue_probs, retrieved, docs, top, gated, answer


# ---------- Rendering ----------
DOC_TO_PRODUCT = {c["doc_id"]: c["product"] for c in CHUNKS}

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
#hero {padding: 8px 4px 4px;}
#hero h1 {font-size: 1.9rem; font-weight: 750; margin: 0 0 6px; letter-spacing: -0.02em;}
#hero p {margin: 0; color: var(--body-text-color-subdued); font-size: 0.98rem;}
.pills {display:flex; flex-wrap:wrap; gap:8px; margin-top:12px;}
.pill {font-size:12px; font-weight:600; padding:4px 10px; border-radius:999px;
       border:1px solid var(--border-color-primary); color: var(--body-text-color-subdued);}
#footer {font-size: 12px; color: var(--body-text-color-subdued); text-align:center; padding-top: 6px;}

.cp {color: var(--body-text-color); font-size: 14px;}
.cp-empty {border: 1.5px dashed var(--border-color-primary); border-radius: 14px; padding: 48px 24px;
           text-align: center; color: var(--body-text-color-subdued);}
.cp-empty b {display:block; font-size: 16px; color: var(--body-text-color); margin-bottom: 6px;}
.cp-head {display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom: 14px;}
.chip {display:inline-flex; align-items:center; gap:6px; font-size:12.5px; font-weight:650;
       padding:5px 11px; border-radius:999px;}
.chip.ok   {background: rgba(34,197,94,.14);  color:#16a34a;}
.chip.bad  {background: rgba(239,68,68,.14);  color:#dc2626;}
.chip.q    {background: rgba(59,130,246,.14); color:#2563eb;}
.chip.warn {background: rgba(245,158,11,.16); color:#d97706;}
.dark .chip.ok {color:#4ade80;} .dark .chip.bad {color:#f87171;}
.dark .chip.q {color:#60a5fa;} .dark .chip.warn {color:#fbbf24;}
.cp-answer {border-left: 4px solid #3b82f6; background: rgba(59,130,246,.07); border-radius: 10px;
            padding: 14px 16px; line-height: 1.6; font-size: 15px; white-space: pre-wrap;}
.cp-answer.refused {border-left-color: #ef4444; background: rgba(239,68,68,.07);}
.cp-label {font-size: 11.5px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
           color: var(--body-text-color-subdued); margin: 18px 0 8px;}
.tiles {display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:10px; margin-top: 14px;}
.tile {border:1px solid var(--border-color-primary); border-radius: 10px; padding: 10px 12px;}
.tile .k {font-size: 11.5px; color: var(--body-text-color-subdued); margin-bottom: 3px;}
.tile .v {font-size: 15px; font-weight: 700; overflow-wrap:anywhere;}
.bar-row {display:grid; grid-template-columns: 210px 1fr 56px; align-items:center; gap:10px; margin: 6px 0; font-size: 13px;}
.bar {height: 8px; border-radius: 999px; background: var(--border-color-primary); overflow: hidden;}
.bar > span {display:block; height:100%; border-radius:999px; background:#3b82f6;}
.bar-row.top {font-weight: 700;}
.bar-row .pct {text-align:right; font-variant-numeric: tabular-nums;}
.ex {border:1px solid var(--border-color-primary); border-radius: 10px; margin: 6px 0; overflow:hidden;}
.ex summary {cursor:pointer; padding: 9px 12px; display:flex; justify-content:space-between; gap:10px;
             font-size: 13px; font-weight: 600; list-style: none;}
.ex summary::-webkit-details-marker {display:none;}
.ex .score {font-family: var(--font-mono); font-size: 12px; color: var(--body-text-color-subdued); white-space:nowrap;}
.ex .body {padding: 0 12px 11px; font-size: 13px; line-height: 1.55; color: var(--body-text-color-subdued);}
@media (max-width: 700px) {.tiles {grid-template-columns: 1fr;} .bar-row {grid-template-columns: 1fr 1fr 48px;}}
"""

EMPTY_STATE = ("<div class='cp'><div class='cp-empty'><b>Results will appear here</b>"
               "Type a ticket or pick an example, then click <i>Analyze &amp; Answer Ticket</i>.</div></div>")


def render_card(queue_probs, retrieved, docs, top, gated, answer):
    out_of_scope = gated or (REFUSAL.lower().rstrip(".") in answer.lower())
    top_queue = max(queue_probs, key=queue_probs.get)
    conf = queue_probs[top_queue]

    if out_of_scope:
        chips = ("<span class='chip bad'>&#10005; Out of scope</span>"
                 "<span class='chip q'>Queue: Out_of_Scope</span>")
    else:
        chips = (f"<span class='chip ok'>&#10003; Answered from manuals</span>"
                 f"<span class='chip q'>Queue: {html.escape(top_queue)} &middot; {conf:.0%}</span>")
        if conf < 0.6:
            chips += "<span class='chip warn'>Low routing confidence: human review</span>"

    scope = ", ".join(DOC_TO_PRODUCT.get(d, d) for d in docs) if docs else "All 100 manuals"
    gate = (f"{top:.3f} &lt; {MIN_SCORE} &middot; refused" if gated
            else f"{top:.3f} &ge; {MIN_SCORE} &middot; passed")

    bars = ""
    for lbl, p in sorted(queue_probs.items(), key=lambda x: x[1], reverse=True):
        cls = "bar-row top" if lbl == top_queue else "bar-row"
        bars += (f"<div class='{cls}'><span>{html.escape(lbl)}</span>"
                 f"<div class='bar'><span style='width:{p*100:.1f}%'></span></div>"
                 f"<span class='pct'>{p*100:.1f}%</span></div>")

    excerpts = ""
    for rank, (score, c) in enumerate(retrieved, start=1):
        body = html.escape(c["raw_text"][:700].replace("\n", " "))
        if len(c["raw_text"]) > 700:
            body += "&hellip;"
        excerpts += (f"<details class='ex'{' open' if rank == 1 else ''}><summary>"
                     f"<span>{rank}. {html.escape(c['product'])}, p. {c['page']}</span>"
                     f"<span class='score'>cosine {score:.3f}</span></summary>"
                     f"<div class='body'>{body}</div></details>")

    return f"""
<div class='cp'>
  <div class='cp-head'>{chips}</div>
  <div class='cp-label' style='margin-top:0'>Answer</div>
  <div class='cp-answer{' refused' if out_of_scope else ''}'>{html.escape(answer)}</div>
  <div class='tiles'>
    <div class='tile'><div class='k'>Product detected</div><div class='v'>{html.escape(scope)}</div></div>
    <div class='tile'><div class='k'>Top similarity vs. gate</div><div class='v'>{gate}</div></div>
    <div class='tile'><div class='k'>DistilBERT prediction</div><div class='v'>{html.escape(top_queue)}</div></div>
  </div>
  <div class='cp-label'>Queue probabilities</div>
  {bars}
  <div class='cp-label'>Retrieved manual excerpts</div>
  {excerpts}
</div>"""


def run_copilot(ticket):
    if not ticket or not ticket.strip():
        return EMPTY_STATE
    return render_card(*copilot_gpu(ticket.strip()))


EXAMPLES = [
    ["How does the auto-discharging function work on the DJI Air 3 Intelligent Flight Battery when left idle?"],
    ["What battery level and temperature range should I use when storing my DJI D-RTK 3 for more than three months?"],
    ["What is the minimum braking distance in windless conditions for the DJI Air 3S in Sport mode?"],
    ["What distances correspond to yellow and red Collision Warnings in Vision Assist on the DJI Air 3?"],
    ["Does the medium tele camera on the DJI Air 3 support QuickShots Asteroid mode?"],
    ["How do I charge and activate the DJI Osmo Action 6 before using it for the first time?"],
    ["How much 4G data does Enhanced Transmission consume during a 30-minute DJI Air 3S flight, and which types of SIM cards should NOT be used?"],
    ["What are the flight height and range restrictions on the DJI Air 3S when not connected or logged into the DJI Fly app?"],
    ["What is the best SD card to buy for my GoPro Hero 12?"],
    ["What is the underwater waterproof depth rating of the Insta360 X4 without a dive case?"],
]

THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]).set(
    button_primary_background_fill="*primary_600", button_primary_background_fill_hover="*primary_700",
    button_primary_text_color="white", button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover_dark="*primary_500")


def build_demo(fn):
    with gr.Blocks(title="DJI AI Technical Support Copilot") as demo:
        gr.HTML(
            "<div id='hero'><h1>DJI AI Technical Support Copilot</h1>"
            "<p>One ticket in: it is routed to an engineering queue and answered only from public DJI user manuals, "
            "with page citations, or refused when the manuals don't cover it.</p>"
            "<div class='pills'><span class='pill'>100 manuals</span><span class='pill'>7,732 chunks</span>"
            "<span class='pill'>4 engineering queues</span><span class='pill'>Qwen2.5-3B + DistilBERT</span></div></div>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                ticket_in = gr.Textbox(label="Customer ticket", lines=5, max_lines=10,
                                       placeholder="e.g. My Air 3 battery drains while stored. How does auto-discharge work?")
                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary", scale=1)
                    btn = gr.Button("Analyze & Answer Ticket", variant="primary", scale=3)
                gr.Examples(EXAMPLES, ticket_in, label="Try an example", examples_per_page=10)
            with gr.Column(scale=7, min_width=360):
                result = gr.HTML(EMPTY_STATE)
        gr.HTML(f"<div id='footer'>Academic project (ESSEC / CentraleSupélec AIDAMS), not affiliated with DJI &middot; "
                f"all-MiniLM-L6-v2 + FAISS &middot; {html.escape(LLM_NAME)} &middot; "
                f"fine-tuned DistilBERT ({html.escape(CLF_REPO)}) &middot; refusal threshold {MIN_SCORE}</div>")
        btn.click(fn, ticket_in, result)
        ticket_in.submit(fn, ticket_in, result)
        clear_btn.click(lambda: ("", EMPTY_STATE), None, [ticket_in, result])
    return demo


demo = build_demo(run_copilot)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, ssr_mode=False)
