# DJI AI Technical Support Copilot

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ditricollaku/dji-ai-support-copilot/blob/main/dji-ai-technical-support-copilot.ipynb)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/ditricollaku/dji-ai-support-copilot)

**Course:** Business Data Science · AIDAMS (Prof. Hassan Amraoui)  
**Group Members:** Margarita Yashina, Amélie Robert, Bhavika Chandru, Ditri Çollaku

> Academic project. Not affiliated with or endorsed by DJI. All product manuals remain the property of SZ DJI Technology Co., Ltd. and are used here for educational, non-commercial purposes only.

---

## Project Overview

DJI sells a wide range of consumer and enterprise hardware, each with a dense user manual, which drives a high technical support volume. This project builds an end-to-end support copilot that does two things with an incoming ticket:

1. **Routes it** to one of 4 engineering queues with a fine-tuned DistilBERT classifier (~1 ms per ticket).
2. **Answers it** with a product-scoped RAG assistant that cites the exact manual page, and refuses when the manuals don't contain the answer.

```
Customer ticket
      │
      ├──► Fine-tuned DistilBERT ──► Queue + confidence
      │
      └──► Product detection ──► FAISS retrieval (top-6) ──► Similarity gate (≥ 0.54)
                                                                 │            │
                                                              passes        fails
                                                                 ▼            ▼
                                                       Qwen2.5-3B answer   Refusal
                                                       with [Manual, p. X]    │
                                                                 │            ▼
                                                    LLM refuses? ─┴──► Queue overridden
                                                                        to Out_of_Scope
```

## Demo

<img width="1286" height="705" alt="Screenshot 2026-12-03 at 17 50 47" src="https://github.com/user-attachments/assets/5fdcdb27-7123-4250-abcc-a38d96bc7376" />


*Example ticket: "How does the auto-discharging function work on the DJI Air 3 Intelligent Flight Battery when left idle?"
The fine-tuned DistilBERT routes it to **Battery_and_Power** (90.4% confidence). The product scope is detected as `dji-air-3` and the similarity gate passes, so Qwen2.5-3B returns a grounded answer citing `[DJI Air 3, p. 67]`. The demo also shows the probabilities for all four queues and the top retrieved manual excerpts with their cosine scores.*

Try it yourself on the [Hugging Face Space](https://huggingface.co/spaces/ditricollaku/dji-ai-support-copilot), or run the last part of the notebook.

## Data

### Manual corpus
1. We downloaded DJI's public manual catalog (~290 PDFs, ~3.3 GB), which reduced to 221 unique English manuals after removing duplicates and French-only files.
2. We researched DJI's best-selling and highest-support-demand products and selected the **Top 100 English manuals** from that set.
3. PyMuPDF extracted page-level text; pages with fewer than 15 words were dropped. Result: **5,185 pages → 7,732 chunks** (250-word sliding window, 40-word overlap).

| Category | Manuals |
| :--- | :---: |
| Consumer & FPV drones | 25 |
| Enterprise, agriculture & payloads | 20 |
| Handheld cameras & smartphone gimbals | 17 |
| Controllers, goggles & FPV transmission | 16 |
| Pro gimbals & cinema | 10 |
| Wireless microphones | 5 |
| Portable power stations | 5 |
| STEM / education | 2 |

### Support tickets
| Split | Size | Source |
| :--- | :---: | :--- |
| Train | 320 | Synthetic: 10 products × 10 issue templates per queue, with random openers/closers |
| Validation | 80 | Same synthetic pool, stratified 80/20 split (seed 42) |
| Test | 60 | **Hand-written by the team**, 15 per queue, independent of the templates and including cross-category distractors (e.g., a battery issue on a drone) |

## Method

**RAG assistant**
- **Embeddings:** `all-MiniLM-L6-v2` (384-dim, normalized) in a FAISS `IndexFlatIP` index (exact cosine similarity). Each chunk is prefixed with `Product: … | Page …`.
- **Product-scoped retrieval:** product names in the question are matched against manual titles (with and without the "DJI" prefix). If a product is found, only that manual's chunks are searched; otherwise, all 100 manuals are searched. This prevents mix-ups between near-identical manuals (e.g., Air 3 vs. Air 3S).
- **Refusal gate:** if the top similarity score is below `0.54`, the system returns "I don't have that information." without calling the LLM.
- **Generator:** `Qwen2.5-3B-Instruct` (float16, greedy decoding), instructed to answer only from the excerpts and cite `[Manual, p. X]`. The notebook falls back to `Qwen2.5-0.5B-Instruct` on CPU.

**Ticket classifier**
- `distilbert-base-uncased`, 8 epochs, batch size 8 per device, lr 5e-5, 16 warmup steps, weight decay 0.01. The best checkpoint is selected by validation macro-F1.
- Queues: `Drone_Flight_and_Sensors`, `Handheld_Gimbal_and_Camera`, `Battery_and_Power`, `App_and_Connectivity`.
- In the combined copilot, any ticket the RAG step refuses is re-routed to `Out_of_Scope`.

## Results

### RAG pipeline (40 questions: 30 answerable + 10 unanswerable)

| Metric | Score |
| :--- | :--- |
| Overall pass rate | **90.0% (36/40)** |
| Grounded pass rate (answerable) | 86.7% (26/30) |
| Citation rate (answerable) | 93.3% (28/30) |
| Product Hit@6 (answerable) | 100.0% (30/30) |
| Refusal accuracy (unanswerable) | **100.0% (10/10)**: 7 caught by the gate, 3 refused by the LLM |
| Mean top cosine similarity | Answerable 0.718 · Unanswerable 0.441 |

**How each metric is scored (automatic):**
- *Hit@6:* the expected manual appears among the 6 retrieved chunks.
- *Citation:* the answer contains at least one `[…, p. N]` pattern.
- *Grounded pass:* correct manual retrieved, no refusal, and at least half of the expected answer keywords appear in the answer.
- *Refusal:* the answer contains "I don't have that information."

The answerable questions cover 7 products: D-RTK 3, Air 3S, Air 3, Avata 2, Mavic 4 Pro, Osmo Action 6 and Power 2000. The unanswerable ones are about competitor products, pricing, company finances, regulation and off-topic requests.

**Failures (4/40), all on answerable questions:**
| Q | Issue | Type |
| :---: | :--- | :--- |
| 2 | D-RTK 3 firmware update via DJI Pilot 2: refused, although the correct page (p. 15) was retrieved | False refusal |
| 11 | Air 3S LED4 blink codes: answered "overcurrent / short circuit" instead of "charging temperature too low / too high" | Wrong answer |
| 17 | Air 3S minimum battery levels for a firmware update | False refusal |
| 22 | DJI RC 2 specs listed in the Air 3 manual | False refusal |

### Ticket classifier (60 hand-written test tickets)

| Model | Accuracy | Macro F1 | Latency (ms/ticket) |
| :--- | :---: | :---: | :---: |
| Untrained DistilBERT (random-head baseline) | 25.0% | 0.100 | 1.4 |
| Zero-shot `Qwen2.5-3B-Instruct` | 88.3% (53/60) | 0.882 | 355.9 |
| **Fine-tuned DistilBERT** | **93.3% (56/60)** | **0.933** | **0.7** |

The untrained baseline scores exactly chance level for 4 balanced classes. Latency was measured on Kaggle (2× NVIDIA T4) and varies slightly between runs. DistilBERT runs in batches of 32; the LLM classifies one ticket at a time and generates up to 16 tokens.

The fine-tuned model made 4 errors, each a confusion between overlapping queues: drone LiDAR → camera, RS 3 Pro Follow/FPV modes → drone, RC-N3 re-pairing → drone, and QuickTransfer after a battery swap → battery.

## Limitations

- **Small benchmarks.** With 60 test tickets, the fine-tuned model's lead over the zero-shot LLM is 3 tickets. That's not a statistically meaningful accuracy gap. The clear advantage is speed: about 500× lower latency at comparable or better accuracy.
- **The threshold was chosen on the benchmark.** The `0.54` gate was set by looking at the score gap between answerable and unanswerable questions in this same 40-question set, so refusal accuracy is optimistic. The margins are also thin: one unanswerable question scored 0.541, and the lowest answerable one scored 0.576. A separate calibration set would give a fairer estimate.
- **Keyword scoring is lenient.** A pass needs only half the expected keywords, and short numeric keywords can match by accident (e.g., the "3" in "D-RTK 3"). Some passing answers are incomplete or partly wrong, such as Q3 (power-button durations) and Q5 (Rover mode file formats). The grounded pass rate should be read as an upper bound.
- **Hit@6 is close to guaranteed.** Every answerable question names its product, so product-scoped retrieval only searches the correct manual. The metric confirms product detection works; it doesn't test open retrieval.
- **Synthetic training data is easy.** Validation accuracy reached 100% by epoch 2 because train and validation come from the same templates. The hand-written test set is the meaningful measure.
- **Overlapping queues.** Issues like a gimbal problem on a drone fit more than one queue, and most classifier errors come from this overlap.
- **Citation formatting.** Some citations are malformed (`[ActiveTrack, p. 29]`, `[DJIAir 3, p. 55]`) but still count as cited.

## Repository Contents

| File | Description |
| :--- | :--- |
| `dji-ai-technical-support-copilot.ipynb` | Full pipeline (Parts 0–4) with saved outputs |
| `dji_manuals_top100.jsonl` | Page-level text for all 100 manuals (7.63 MB) |
| `rag_benchmark_results_v2.csv` | Per-question RAG results: scores, gate, citation, refusal, answer |
| `classifier_benchmark_results.csv` | Three-way classifier comparison |
| `assets/demo.png` | Screenshot of the interactive demo |
| `DJI_Top100_PDFs.zip` (~1.5 GB) | Raw PDFs, available from the [v1.0-data release](https://github.com/ditricollaku/dji-ai-support-copilot/releases/tag/v1.0-data) |

## How to Reproduce

**Google Colab (recommended)**
1. Click the **Open in Colab** badge at the top of this page.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**. Part 0 installs dependencies and downloads `dji_manuals_top100.jsonl` automatically. The run then builds the index, runs the RAG benchmark, fine-tunes the classifier and launches the interactive demo (roughly 5 minutes on a T4).

**Kaggle or local Jupyter:** the notebook detects its environment and finds the data automatically. On Kaggle, enable a GPU accelerator and internet access. Locally, place `dji_manuals_top100.jsonl` next to the notebook. A CUDA GPU is recommended; on CPU, the notebook uses the 0.5B generator and results will differ.

**Re-extract from the PDFs (optional):** download `DJI_Top100_PDFs.zip` from the [release](https://github.com/ditricollaku/dji-ai-support-copilot/releases/tag/v1.0-data), put it in the working directory, and delete any cached `dji_manuals_top100.jsonl` so Part 1 re-extracts.

**Notes on reproducibility:** seeds are fixed (42) and generation is greedy, but GPU nondeterminism means numbers may shift slightly. The reported run used Kaggle's 2× T4. On a single GPU, the same settings give twice as many optimizer steps per epoch (320 instead of 160), so classifier results may differ a little.

**Main dependencies:** `pymupdf`, `sentence-transformers`, `faiss-cpu`, `transformers`, `accelerate`, `datasets`, `scikit-learn`, `ipywidgets`.
