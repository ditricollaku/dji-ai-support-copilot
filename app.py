import os, re, json
import numpy as np
import faiss
import torch
import gradio as gr
from sentence_transformers import SentenceTransformer
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          AutoModelForSequenceClassification)

try:                      # ZeroGPU Spaces
    import spaces
    gpu = spaces.GPU
except ImportError:       # CPU / local
    gpu = lambda f: f

ON_ZEROGPU = os.getenv("ZEROGPU") == "1"
DEVICE = "cuda" if (ON_ZEROGPU or torch.cuda.is_available()) else "cpu"
DATA_PATH = "dji_manuals_top100.jsonl"
CLF_REPO = os.getenv("CLF_REPO", "bhavika-chandru/dji-ticket-classifier")
LLM_NAME = os.getenv("LLM_NAME", "Qwen/Qwen2.5-3B-Instruct" if DEVICE == "cuda"
                     else "Qwen/Qwen2.5-0.5B-Instruct")
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.59"))   # chosen on the calibration set (notebook Part 2A)
TOP_K = 6
REFUSAL = "I don't have that information."

# ---------- Data and index (same chunking as the notebook) ----------
with open(DATA_PATH, encoding="utf-8") as f:
    PAGES = [json.loads(l) for l in f if l.strip()]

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

CHUNKS = chunk_pages(PAGES)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
VECTORS = np.asarray(embedder.encode([c["text"] for c in CHUNKS], batch_size=128,
                                     normalize_embeddings=True), dtype="float32")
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

def retrieve(question, k=TOP_K):
    qv = np.asarray(embedder.encode([question], normalize_embeddings=True), dtype="float32")
    docs = detect_products(question)
    ids = [i for d in docs for i in DOC_TO_INDICES.get(d, [])]
    if ids:
        scores = VECTORS[ids] @ qv[0]
        top = np.argsort(-scores)[:k]
        return [(float(scores[j]), CHUNKS[ids[j]]) for j in top], docs
    s, i = INDEX.search(qv, k)
    return [(float(a), CHUNKS[b]) for a, b in zip(s[0], i[0]) if b >= 0], docs

# ---------- Models ----------
llm_tok = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(
    LLM_NAME, torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE)

clf_tok = AutoTokenizer.from_pretrained(CLF_REPO)
clf = AutoModelForSequenceClassification.from_pretrained(CLF_REPO).eval()

SYSTEM_RAG = """You are the DJI AI Technical Support Assistant.
Answer the customer's question using ONLY the provided DJI manual excerpts.
Extract all relevant numbers, steps, or rules directly from the excerpts. If a rule states that only one mode is supported, state clearly that other modes are not supported.
ONLY if the excerpts contain zero relevant information (or the question is about a non-DJI product), respond with nothing except: "I don't have that information."
Never add "I don't have that information." after giving an answer.
Keep answers concise (2 to 4 sentences) and cite the manual and page like [DJI D-RTK 3, p. 11]."""

@gpu
def ask_llm(user_prompt, max_new_tokens=180):
    msgs = [{"role": "system", "content": SYSTEM_RAG},
            {"role": "user", "content": user_prompt}]
    text = llm_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = llm_tok(text, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        out = llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=llm_tok.eos_token_id)
    return llm_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

# ---------- Gradio functions ----------
def answer_question(question):
    if not question or not question.strip():
        return "Please type a question about a DJI product.", ""
    retrieved, docs = retrieve(question)
    top = retrieved[0][0] if retrieved else 0.0
    sources = "**Retrieved manual pages:**\n" + "\n".join(
        f"- {c['product']}, p. {c['page']} (similarity {s:.2f})" for s, c in retrieved)
    if top < MIN_SCORE:
        return (f"{REFUSAL}\n\n_Refused by the similarity gate "
                f"(top score {top:.2f} < {MIN_SCORE})._"), sources
    context = "\n\n".join(f"[{c['product']}, p. {c['page']}]\n{c['raw_text']}" for _, c in retrieved)
    ans = ask_llm(f"Manual Excerpts:\n{context}\n\nCustomer Question: {question}")
    return ans, sources

def classify_ticket(ticket):
    if not ticket or not ticket.strip():
        return {}, ""
    enc = clf_tok(ticket, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(clf(**enc).logits, dim=-1)[0].tolist()
    scores = {clf.config.id2label[i]: p for i, p in enumerate(probs)}
    note = "Low confidence: send to a human for review." if max(scores.values()) < 0.6 else ""
    return scores, note

with gr.Blocks(title="DJI AI Support Copilot") as demo:
    gr.Markdown("# DJI AI Support Copilot\nAcademic project (ESSEC/CentraleSupélec AIDAMS). "
                "Not affiliated with DJI. Answers come only from 100 public DJI user manuals.")
    with gr.Tab("Ask a technical question (RAG)"):
        q = gr.Textbox(label="Question", lines=2)
        btn = gr.Button("Answer", variant="primary")
        a = gr.Markdown()
        src = gr.Markdown()
        btn.click(answer_question, q, [a, src])
        gr.Examples([
            "What battery level and temperature range should I use when storing my DJI D-RTK 3 for more than three months?",
            "What is the minimum braking distance in windless conditions for the DJI Air 3S in Sport mode?",
            "What is the best SD card to buy for my GoPro Hero 12?",
        ], q)
    with gr.Tab("Classify a support ticket (fine-tuned DistilBERT)"):
        t = gr.Textbox(label="Support ticket", lines=3)
        btn2 = gr.Button("Classify", variant="primary")
        lab = gr.Label(label="Queue", num_top_classes=4)
        warn = gr.Markdown()
        btn2.click(classify_ticket, t, [lab, warn])
        gr.Examples([
            "My Air 3 battery won't charge right after landing from a long summer flight.",
            "DJI Mimo won't pair with my Osmo Action 6 over Bluetooth.",
        ], t)
    gr.Markdown(f"Models: all-MiniLM-L6-v2 + FAISS retrieval, {LLM_NAME} for answers, "
                f"fine-tuned DistilBERT ({CLF_REPO}) for ticket routing. "
                f"Refusal threshold: {MIN_SCORE}.")

if __name__ == "__main__":
    demo.launch()
