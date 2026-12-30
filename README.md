# ♟️ Your Games. Your Mistakes. Your AI Chess Coach.

[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)

Turn your past chess games into personalized lessons, practice your mistakes, and ask an AI coach to explain what went wrong.

Run your own chess coach locally, without requiring a cloud AI subscription for offline use.

Built with free chess tools (`Stockfish` + `python-chess`) and a small language model (`Qwen3.5-2B`) trained on a single consumer GPU.

> **Two ways to use it:** The **interactive blunder trainer** works immediately on any CPU—no GPU, API key, or model training required. The **conversational AI coach** is optional and connects to a local model (such as Ollama or a fine-tuned adapter) or an optional cloud API.

![Offline AI Chess Coach Trainer](images/trainer-screen.png)

### 💬 Example Conversation

Here is an unedited response from **`Qwen/Qwen3.5-2B` + `GRPO v8`** on a real tactical blunder (`8...Nxg3??` missing `8...Qxg3#`), taken verbatim from [`evaluations/eval_grpo_v8.json`](evaluations/eval_grpo_v8.json) (Example #6, independently verified against the board with `python-chess`):

> **You:** Explain simply why the move I played was bad, and what the idea behind Stockfish's best move is.
>
> **AI Coach (`Qwen/Qwen3.5-2B` + `GRPO v8`):** Your move, Nxg3, was bad because it only won a pawn while leaving your queen on h4 vulnerable to the immediate reply Nf3, which attacks it and forces it to retreat. Stockfish's best move, Qxg3#, is checkmate on the spot because the queen captures the pawn on g3 and attacks the king on e1, which has no escape squares.

---

## ✨ What Can It Do?

- **Learn from your own chess games:** Import any exported `.pgn` file (or fetch public games by username).
- **Automatically find your mistakes:** Stockfish scans your games and isolates the exact moves where you lost material or missed tactics.
- **Practice personalized puzzles:** Replay your real blunders on an interactive, mobile-friendly board until you find the winning idea.
- **Ask questions in plain English:** Chat with an AI coach about *why* a move failed and what Stockfish's best line achieves.
- **Stay local:** Run the trainer and a configured local AI model on your own machine without recurring cloud AI subscription fees.
- **Train your own coach (optional):** Distill, fine-tune, and verify your own 2B model using the included SFT and GRPO pipeline.

---

## 🚀 Quickstart

```mermaid
flowchart LR
    A["Your chess games"] --> B["Discover mistakes"]
    B --> C["Personalized puzzles"]
    C --> D["Learn with your AI coach"]
```

### Prerequisites
- **Python 3.10+** (`uv` or `pip`)
- **Stockfish** installed locally (`sudo apt install stockfish` on Linux, `brew install stockfish` on macOS)

### 1. I just want to practice my chess mistakes (CPU-only)

```bash
git clone https://github.com/Ori226/chess-coach-distill.git
cd chess-coach-distill

# Install core dependencies
uv venv && source .venv/bin/activate
uv pip install -e .
# Or: pip install -e .

# Option A: Try the built-in synthetic demo immediately (no PGN or Stockfish run needed)
chess-coach-build-trainer --puzzles examples/demo_puzzles.json
chess-coach-serve

# Option B: Analyze your own PGN file (or examples/demo.pgn) with Stockfish -> puzzles.json
chess-coach-analyze --pgn path/to/your_games.pgn --limit 100 --max-move-num 15
chess-coach-build-trainer
chess-coach-serve
```

*(By default `chess-coach-serve` binds to `127.0.0.1` for local-only security. Pass `--host 0.0.0.0` if you want to open it from a phone over your trusted LAN/Tailscale, keeping in mind that LAN mode has no authentication. You can also download public Chess.com games with `chess-coach-download YOUR_USERNAME`.)*

### 2. I want to chat with an AI coach

Once `chess-coach-serve` is running, open **AI Settings** in the web UI and pick a backend:
- **Local Ollama (no API key):** Install [Ollama](https://ollama.com/), pull a model (e.g., `ollama pull qwen3.5:9b`), and select **Local Ollama** in the UI.
- **Local fine-tuned adapter:** If you train your own adapter (next section), `chess-coach-serve` automatically detects it via `LOCAL_LORA_CANDIDATES` in `src/chess_coach/serve_trainer.py`. *(Note: pre-trained adapter weights are not bundled in this repository.)*
- **Optional cloud API:** Copy [`.env.example`](.env.example) to `.env` (`cp .env.example .env`) and add `OPENROUTER_API_KEY` or `GEMINI_API_KEY`, or paste a Gemini key in the UI settings.

### 3. I want to train my own AI coach (12GB GPU)

See [Train Your Own Model](#-train-your-own-model) below for the full fine-tuning and evaluation commands.

---

## 💬 Why I Built This

A while ago, I sat down to play chess with a young relative, expecting to mentor the next generation. Instead, he crushed me—a decisive, humiliating defeat.

Before asking for a rematch, I spent a few hours turning my own past games into a personal blunder trainer, drilled my recurring mistakes, and went back for round two. Out of two games, I actually won one! *(Full disclosure: that may have happened right after his mom gently scolded him—and I casually hinted that my gift on the next visit might be a bit less generous.)*

That quick weekend hack grew into a deeper engineering question: could I pair free chess tools with a compact `2B` language model that runs locally and explains my mistakes in plain English without hallucinating chess rules?

*(The full personal story is written up in the companion blog post `offline-ai-chess-coach.md` — a public link will be added here once the blog repository is published.)*

---

## ⚙️ How It Works

Small language models cannot reliably calculate chess tactics from a raw board string (`FEN`). Instead of asking the AI to *play* chess, this project separates **chess calculation** from **language explanation**:

1. **Stockfish + `python-chess`** find the blunder, verify legal moves, and compute exact tactical lines.
2. **Board Tools (`board_tools.py`)** translate those positions into explicit, verified facts (which pieces are undefended, what each move attacks or defends).
3. **The Language Model** focuses purely on turning those verified facts into clear, conversational coaching.

<details>
<summary><b>Under the Hood: Technical Architecture</b></summary>

```mermaid
flowchart LR
    PGN["PGN / Game History"] --> SF["Stockfish + python-chess\n(chess-coach-analyze)"]
    SF --> PZL["Blunder Puzzles\n(puzzles.json)"]
    PZL --> UI["Interactive Trainer UI\n(chess-coach-build-trainer)"]
    PZL --> TOOLS["Live Board Tools\n(board_tools.py)"]
    TOOLS --> LLM["Fine-Tuned Qwen3.5-2B\n(QLoRA + GRPO)"]
    LLM --> UI
```

</details>

---

## 📊 What I Learned from the AI Experiments

If you only measure **Perplexity** (how well a model predicts reference text), a fine-tuned 2B model looks great very quickly—even when it invents illegal moves or wrong piece colors.

In our experiments on 50-position validation slices, grounding the model in `board_tools.py` facts and refining it with KL-regularized **GRPO** (using `$0`-cost deterministic `python-chess` rewards in `chess_reward.py`) reduced factual errors compared to supervised fine-tuning (SFT) alone:

![Paired SFT to GRPO Factual Error Rates](images/grpo-results.png)

> **Main lesson:** *A model can become better at imitating its teacher without becoming more factually reliable. External tools and reinforcement learning with verifiable rewards offer a way to address this problem.*

**Methodological note:** These results are preliminary experimental observations, not universal guarantees. Validation Set A (`n=50`) and Validation Set B (`n=50`) use different positions, and single-step paired differences on `n=50` are not statistically significant at `p < 0.05`. We also include our failed experiments (such as a 126-pair DPO run that regressed to 98% factual errors). Full tables, paired McNemar tests, and failure analyses are in [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## 🛠️ Train Your Own Model

Training your own model is **completely optional**—the basic blunder trainer runs on any CPU with no GPU required. The fine-tuned models in this project were trained on a single **RTX 3060 (12GB VRAM)** using supervised fine-tuning (SFT) followed by reinforcement learning (GRPO). Note that generating teacher data and running external LLM-as-a-Judge evaluations may incur API costs, whereas the GRPO reward computation (`chess_reward.py`) runs locally at `$0` API cost.

<details>
<summary><b>Show the complete training and evaluation workflow</b></summary>

Approximate runtimes on an RTX 3060 (12GB VRAM): `~15–70 min` for SFT (depending on dataset size) and `~26 min` for 100 GRPO steps.

```bash
# Install training & evaluation dependencies
uv pip install -e ".[train]"

# 1. Generate grounded teacher explanations (requires OPENROUTER_API_KEY in .env)
chess-coach-distill --provider openrouter --teacher deepseek/deepseek-v4-pro-0813 --limit 500 --out-dir dataset_en

# 2. Supervised fine-tuning (4-bit NF4 QLoRA)
chess-coach-train --model Qwen/Qwen3.5-2B --dataset-dir dataset_en --output-dir chess_qwen35_2b_sft_lora --epochs 1 --lora-r 32

# 3. $0-API-cost GRPO refinement using deterministic python-chess rewards
chess-coach-grpo --base Qwen/Qwen3.5-2B --init-lora chess_qwen35_2b_sft_lora --ref-lora chess_qwen35_2b_sft_lora --train-jsonl dataset_en/train.jsonl --puzzles puzzles.json --steps 100 --group-size 5 --beta 0.08 --lr 4e-6 --output-dir chess_qwen35_2b_grpo_lora

# 4. Evaluate (Perplexity + python-chess checks + LLM-as-a-Judge)
chess-coach-eval --base Qwen/Qwen3.5-2B --lora chess_qwen35_2b_grpo_lora/policy --puzzles puzzles.json --val dataset_en/val.jsonl --limit 50 --save-json eval_grpo.json

# 5. Serve the trainer with your newly trained adapter
chess-coach-serve
```

</details>

---

## 🔬 Reproducibility & Documentation

- **[`EXPERIMENTS.md`](EXPERIMENTS.md):** Complete experimental history, checkpoint lineage, hyperparameters, DPO failure investigation, reward audit, and a held-out test-set proposal.
- **[`evaluations/`](evaluations/):** Anonymized per-example outputs and judge verdicts for `eval_v4.json`, `eval_grpo_v3.json`, `eval_v6_sft.json`, and `eval_grpo_v8.json`.
- **[`scripts/plot_results.py`](scripts/plot_results.py):** Reproduces `images/grpo-results.png` directly from `evaluations/`.
- **[`tests/test_chess_reward.py`](tests/test_chess_reward.py):** Deterministic unit tests for `chess_reward.py` (run with `PYTHONPATH=src pytest`).

---

## 🤝 Contributing & License

Issues and pull requests are welcome! If you experiment with larger models, new reward checks, or held-out benchmarks, feel free to share your findings.

- **Copyright:** `Copyright (c) 2026 Ori Tal`
- **Source Code License:** [`GPL-3.0-only`](LICENSE) (applies to the original software source code in this repository).
- **Third-Party Notices & Boundaries:** See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Pre-trained model weights (e.g., `Qwen/Qwen3.5-2B`), user/public training datasets, teacher-generated outputs, and external tools (`Stockfish`, `python-chess`) remain governed by their own respective licenses and terms.
