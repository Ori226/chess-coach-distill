# Chess Coach Distill: Turn Your Chess Games Into a Local AI Coach

An end-to-end engineering project that turns your **PGN game history** into a **local, conversational AI chess coach** using **Stockfish**, **python-chess**, **QLoRA + GRPO** on a single consumer GPU (**RTX 3060 12GB**), and a **3-layer evaluation pyramid** (Perplexity → Deterministic `python-chess` Checks → LLM-as-a-Judge).

![Offline AI Chess Coach Trainer](images/trainer-screen.png)

---

## 1. Architecture: Compute vs. Communicate

Small LLMs (`1.5B–2B`) cannot calculate chess tactics from a raw FEN string. Instead of asking a small model to *play* chess, we separate responsibilities:

```mermaid
flowchart LR
    PGN["Your PGN / Online Games"] --> SF["Stockfish + python-chess\n(chess-coach-analyze)"]
    SF --> PZL["Blunder Puzzles\n(puzzles.json)"]
    PZL --> UI["Interactive Trainer UI\n(chess-coach-build)"]
    PZL --> TOOLS["Live Board Tools\n(board_tools.py)"]
    TOOLS --> LLM["Fine-Tuned Qwen3.5-2B\n(QLoRA + GRPO)"]
    LLM --> UI
```

1. **`chess-coach-analyze` (`analyze_mistakes.py`):** Runs **Stockfish** locally on any exported `.pgn` file to extract blunders (`>= 200 cp` loss) along with `refutation_pv_san` (what the opponent plays after the blunder) and `best_pv_san` (Stockfish's best continuation).
2. **`chess-coach-build` + `chess-coach-serve` (`build_trainer.py` + `serve_trainer.py`):** Self-contained, mobile-friendly English HTML trainer (`trainer.html`) with an interactive board and follow-up AI chat over LAN/Tailscale.
3. **`chess-coach-distill` + `chess-coach-train` (`build_distill_dataset.py` + `train_qwen_qlora.py`):** Distills teacher explanations grounded in `board_tools.py` + Stockfish PVs into `Qwen/Qwen3.5-2B` using **4-bit NF4 QLoRA**, `gradient_checkpointing`, and **assistant-only loss masking** (`-100` on prompt tokens), followed by `$0`-API-cost **GRPO** with deterministic `python-chess` rewards (`chess_reward.py`).

---

## 2. Results & Key Lessons

If we had stopped at **Perplexity** and **Move Recall**, the project would look finished after epoch 1—but **LLM-as-a-Judge** caught factual hallucinations that Perplexity missed:

| Experiment (`Qwen/Qwen3.5-2B`) | Validation PPL | Clean Language | Mentions Both Moves | **LLM-as-a-Judge (`1–5`)** | **Factual Error Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B` (Baseline SFT, 49 val)** | `2.69` | `49/49` (100%) | `49/49` (100%) | `3.39 / 5` | `65.3%` (`32/49`) |
| **`Qwen3.5-2B` (SFT, 49 val)** | `2.47` | `49/49` (100%) | `49/49` (100%) | `3.55 / 5` | `55.1%` (`27/49`) |
| **`Qwen3.5-2B` + `board_tools` (SFT `v4`, 50 val)** | `1.76` | `50/50` (100%) | `50/50` (100%) | `4.24 / 5` | `28.0%` (`14/50`) |
| **`Qwen3.5-2B` + `board_tools` + GRPO `v3` (50 val)** | `1.88` | `50/50` (100%) | `50/50` (100%) | `4.28 / 5` | `18.0%` (`9/50`) |
| **`Qwen3.5-2B` + Public Lichess + Personal SFT `v6` (50 val)** | **`1.66`** | `50/50` (100%) | `50/50` (100%) | **`4.38 / 5`** | `20.0%` (`10/50`) |
| **`Qwen3.5-2B` + GRPO `v8` (KL-regularized, 50 val)** | `1.67` | `50/50` (100%) | `50/50` (100%) | `4.36 / 5` | **`16.0%` (`8/50`)** |

### Why the 3-Layer Evaluation Pyramid Matters
1. **Layer 1 (`Perplexity`):** Measures tone, structure, and fluency—not truth.
2. **Layer 2 (`python-chess` checks):** Catches illegal moves, wrong piece names, false defense/attack claims, and piece-identity confusion at `$0` cost.
3. **Layer 3 (`LLM-as-a-Judge`):** Verifies that the chess reasoning matches the actual board and Stockfish lines.

---

## 3. Quickstart (Reproducing on Your Machine)

### Prerequisites
- Python 3.10+ (`uv` or `pip`)
- **Stockfish** installed locally (e.g., `sudo apt install stockfish` on Linux or `brew install stockfish` on macOS)
- An exported `.pgn` file of your chess games (or use `chess-coach-download YOUR_USERNAME` for public Chess.com games)

### Install & Run the Blunder Trainer

```bash
git clone https://github.com/Ori226/chess-coach-distill.git
cd chess-coach-distill

# Install with uv (recommended) or pip
uv venv && source .venv/bin/activate
uv pip install -e .
# Or: pip install -e .

# 1. Extract blunders from your PGN file
chess-coach-analyze --pgn path/to/your_games.pgn --limit 100 --max-move-num 15

# 2. Build the standalone interactive HTML trainer
chess-coach-build

# 3. Start the local server (open http://127.0.0.1:8765 in your browser)
chess-coach-serve
```

### Optional: Distillation, QLoRA, GRPO & Evaluation

```bash
# Install training & evaluation extras
uv pip install -e ".[train]"

# Generate grounded teacher explanations (e.g., DeepSeek via OpenRouter)
chess-coach-distill --provider openrouter --teacher deepseek/deepseek-v4-pro-0813 --limit 500 --out-dir dataset_en

# Fine-tune Qwen3.5-2B with 4-bit QLoRA (12GB GPU)
chess-coach-train --model Qwen/Qwen3.5-2B --dataset-dir dataset_en --output-dir chess_qwen35_2b_lora --epochs 1 --lora-r 32

# Run 3-layer evaluation (Perplexity + python-chess + LLM-as-a-Judge)
chess-coach-eval --base Qwen/Qwen3.5-2B --lora chess_qwen35_2b_lora --val dataset_en/val.jsonl --limit 50
```
