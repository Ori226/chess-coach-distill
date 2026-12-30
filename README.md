# Chess Coach Distill: Turn Your Chess Games Into a Local AI Coach

**A small language model learns to explain chess through external tools, supervised fine-tuning, and reinforcement learning with verifiable rewards.**

This project turns your **PGN game history** into a **local, conversational AI chess coach** using **Stockfish**, **python-chess**, **4-bit QLoRA + GRPO** on a single consumer GPU (**RTX 3060 12GB**), and a **3-layer evaluation pyramid** (Perplexity → Deterministic `python-chess` Checks → LLM-as-a-Judge).

![Offline AI Chess Coach Trainer](images/trainer-screen.png)

---

## 1. Architecture: Compute vs. Communicate

Small LLMs (`1.5B–2B`) cannot calculate chess tactics from a raw FEN string. Instead of asking a small model to *play* chess, we separate responsibilities:

```mermaid
flowchart LR
    PGN["Your PGN / Online Games"] --> SF["Stockfish + python-chess\n(chess-coach-analyze)"]
    SF --> PZL["Blunder Puzzles\n(puzzles.json)"]
    PZL --> UI["Interactive Trainer UI\n(chess-coach-build-trainer)"]
    PZL --> TOOLS["Live Board Tools\n(board_tools.py)"]
    TOOLS --> LLM["Fine-Tuned Qwen3.5-2B\n(QLoRA + GRPO)"]
    LLM --> UI
```

---

## 2. Experimental Results (Summary)

In our experiments on 50-position validation slices, grounding explanations in live `python-chess` board facts (`board_tools.py`) and applying KL-regularized GRPO (`chess_reward.py`) reduced judge-flagged factual errors compared to baseline SFT. However, `n = 50` validation slices are small (95% Wilson CIs overlap, and Val Set A differs from Val Set B), so these numbers should be read as **promising experimental observations** rather than universal guarantees.

| Experiment (`Qwen/Qwen3.5-2B`) | Val Set | Val PPL | Judge (`1–5`) | Factual Errors |
| :--- | :---: | :---: | :---: | :---: |
| **`SFT v4`** (526 train, `board_tools`) | Set A (`n=50`) | `1.76` | `4.24` | `28.0%` (`14/50`) |
| **`GRPO v3`** (on `SFT v4`, `beta=0.04`) | Set A (`n=50`) | `1.88` | `4.28` | `18.0%` (`9/50`) |
| **`SFT v6`** (2,375 train: personal + Lichess) | Set B (`n=50`) | **`1.66`** | **`4.38`** | `20.0%` (`10/50`) |
| **`GRPO v8`** (on `SFT v6`, `beta=0.08, lr=4e-6`) | Set B (`n=50`) | `1.67` | `4.36` | **`16.0%` (`8/50`)** |

*Note: **Perplexity** measures predictive fit to reference text—not fluency or factual truth. For example, our Full-PV SFT run achieved `1.95` PPL with `66.7%` factual errors, and our 126-pair DPO run collapsed to `98.0%` factual errors. See [`EXPERIMENTS.md`](EXPERIMENTS.md) for the complete history, failed DPO investigation, paired McNemar tests, and anonymized per-example results in [`evaluations/`](evaluations/).*

---

## 3. Complete Reproducible Workflow

### Prerequisites & Hardware
- **Python 3.10+** (`uv` or `pip`)
- **Stockfish** installed locally (e.g., `sudo apt install stockfish` on Linux or `brew install stockfish` on macOS)
- **For Training/GRPO (optional):** A ~12GB VRAM GPU (e.g., RTX 3060 12GB). Approximate runtimes on RTX 3060 12GB: SFT `~15–70 min` depending on dataset size; GRPO `100` steps `~26 min`.
- **Model availability:** Base `Qwen/Qwen3.5-2B` is downloaded automatically from Hugging Face. Users wishing to run the local fine-tuned coach either train their own adapter using steps 5–7 below or point `serve_trainer.py` to an existing Ollama / OpenRouter / Gemini model.

### Steps 1–4: Install, Analyze PGN, and Launch the Trainer (CPU-only)

```bash
git clone https://github.com/Ori226/chess-coach-distill.git
cd chess-coach-distill

# 1. Install base dependencies (or `pip install -e .`)
uv venv && source .venv/bin/activate
uv pip install -e .

# 2–3. Import your PGN file and extract Stockfish blunders -> puzzles.json
chess-coach-analyze --pgn path/to/your_games.pgn --limit 100 --max-move-num 15

# 4a. Build the standalone interactive trainer -> trainer.html
chess-coach-build-trainer

# 4b. Start the local server (open http://127.0.0.1:8765)
chess-coach-serve
```

### Steps 5–9: Distill, Train (SFT + GRPO), Evaluate, and Serve

```bash
# Install training & evaluation extras
uv pip install -e ".[train]"

# 5. Generate grounded teacher explanations (requires OPENROUTER_API_KEY in .env)
chess-coach-distill --provider openrouter --teacher deepseek/deepseek-v4-pro-0813 --limit 500 --out-dir dataset_en

# 6. Train the SFT model with 4-bit QLoRA
chess-coach-train --model Qwen/Qwen3.5-2B --dataset-dir dataset_en --output-dir chess_qwen35_2b_sft_lora --epochs 1 --lora-r 32

# 7. Run $0-API-cost GRPO from the SFT checkpoint using chess_reward.py
chess-coach-grpo --base Qwen/Qwen3.5-2B --init-lora chess_qwen35_2b_sft_lora --ref-lora chess_qwen35_2b_sft_lora --train-jsonl dataset_en/train.jsonl --puzzles puzzles.json --steps 100 --group-size 5 --beta 0.08 --lr 4e-6 --output-dir chess_qwen35_2b_grpo_lora

# 8. Evaluate with Perplexity + python-chess + LLM-as-a-Judge
chess-coach-eval --base Qwen/Qwen3.5-2B --lora chess_qwen35_2b_grpo_lora/policy --puzzles puzzles.json --val dataset_en/val.jsonl --limit 50 --save-json eval_grpo.json

# 9. Serve the trainer with your local adapter
chess-coach-serve
```

*(Note: `chess-coach-serve` auto-discovers adapters matching `LOCAL_LORA_CANDIDATES` in `src/chess_coach/serve_trainer.py` or falls back to Ollama / API providers configured in the UI.)*
