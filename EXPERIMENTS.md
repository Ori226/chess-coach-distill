# Complete Experimental History & Audit (`EXPERIMENTS.md`)

This document records the full experimental trajectory of **Chess Coach Distill**, including failed approaches, checkpoint lineage, exact hyperparameters, paired statistical comparisons, and reward-function audit notes.

---

## 1. Checkpoint Lineage & Validation-Set Comparability

> **Important methodological note:** The 50-example evaluations were run on **two different validation slices** (both evaluated greedily with `do_sample=False` using `eval_llm_judge.py` and `deepseek/deepseek-v4.1-flash-1214`, with `50/50` judged and `0` failed judge requests):
> - **Val Set A (`dataset_en_tools_v4/val.jsonl`, first 50 of 93):** Used for `SFT v4` and `GRPO v2–v4`.
> - **Val Set B (`dataset_en_tools_v5/val.jsonl` / `dataset_en_public_v6/val.jsonl`, first 50 of 139):** Used for `SFT v5`, `GRPO v5–v6`, `SFT v6`, and `GRPO v7–v8`.
>
> Because Val Set A and Val Set B contain **different positions**, `GRPO v3` (`9/50` on Set A) and `GRPO v8` (`8/50` on Set B) are **not directly comparable** via a simple subtraction of error counts. Direct paired comparisons are valid **within** each validation slice.

```
Qwen/Qwen3.5-2B (Base)
 ├──► SFT v4 (526 train, Val Set A) ──► GRPO v2 / GRPO v3 / GRPO v4 (Val Set A)
 ├──► SFT v5 (1,316 train, Val Set B) ──► GRPO v5 / GRPO v6 (Val Set B)
 └──► SFT v6 (2,375 train = personal + Lichess, Val Set B) ──► GRPO v7 / GRPO v8 (Val Set B)
```

---

## 2. Early Experiments (Archived Summary)

The earliest iterations established the core design before `board_tools.py` and GRPO. Original evaluation JSONs for these early runs are **not** present in the repository after workspace recovery; numbers below are preserved from the original project log:

| Experiment | Val Size | Val PPL | Judge (`1–5`) | Factual Errors | Outcome / Lesson |
|---|---:|---:|---:|---:|---|
| `Qwen2.5-1.5B` Baseline SFT | 49 | `2.69` | `3.39` | `65.3%` (`32/49`) | Fluent style, frequent piece/move hallucinations. |
| `Qwen3.5-2B` Baseline SFT | 49 | `2.47` | `3.55` | `55.1%` (`27/49`) | Better base model, still >50% factual errors. |
| `Qwen3.5-2B` + Full PV Grounding | 48 | `1.95` | `3.31` | `66.7%` (`32/48`) | Lower PPL, **worse** truth: narrating long PVs invited hallucinations. |
| `Qwen3.5-2B` + `deepseek-v4-pro` Teacher | 49 | `2.31` | `3.59` | `51.0%` (`25/49`) | Stronger teacher helped slightly, not enough alone. |
| `Qwen3.5-2B` + **DPO (126 pairs)** | 49 | `3.53` | `2.47` | **`98.0%` (`48/49`)** | **Catastrophic regression** (see §3 below). |
| `Qwen3.5-2B` + `board_tools` (inference only) | 49 | `2.36` | `3.43` | `46.9%` (`23/49`) | Tools at inference alone helped marginally. |
| `Qwen3.5-2B` + `board_tools` (trained in SFT) | 49 | `2.30` | `3.80` | `30.6%` (`15/49`) | Training with tool facts cut errors from `51.0%` → `30.6%`. |

---

## 3. Investigation of the Failed DPO Experiment (98% Factual Errors)

The original DPO scripts—[`src/chess_coach/build_dpo_pairs.py`](src/chess_coach/build_dpo_pairs.py) and [`src/chess_coach/train_qwen_dpo.py`](src/chess_coach/train_qwen_dpo.py)—are preserved in this repository. The `dataset_en_dpo/pairs.jsonl` file and the `98%` evaluation JSON are **not** on disk, so we report only what is directly observable in the code:

1. **Unnormalized summed log-probabilities:** `sequence_logprob()` in `train_qwen_dpo.py` computes `(token_lp * mask).sum(dim=-1)` rather than mean token log-probability. Any systematic length difference between teacher (`chosen`) and student (`rejected`) responses scales the DPO margin linearly with token count.
2. **Aggressive update on a small sample (`126` pairs):** Training used `lr=2e-5`, `beta=0.1`, `epochs=2`, and `grad_accum=8` directly on the SFT LoRA adapter without a separate SFT NLL anchor, allowing the policy to drift sharply (`PPL 2.31 → 3.53`).
3. **Why we switched to GRPO:** Offline DPO only contrasted static mistakes, whereas on-policy GRPO (`train_qwen_grpo.py`) samples fresh rollouts from the current policy, scores them deterministically with `chess_reward.py`, and anchors to a frozen `ref` LoRA via Schulman's per-token KL penalty.

---

## 4. Verified SFT & GRPO Experiments (With Artifacts in `evaluations/`)

All runs below used `Qwen/Qwen3.5-2B` (`4-bit NF4 QLoRA`, `lora_r=32`, `lora_alpha=64`), `seed=42`, `grad_accum=4` (GRPO) / `8` (SFT), and sampling `do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=150` during GRPO rollouts.

| Experiment | Parent Checkpoint | Train Set / Steps | Val Set | Mean PPL | Judge (`1–5`) | Factual Errors (95% Wilson CI) |
|---|---|---|---|---:|---:|---|
| `SFT v3` (`eval_v3.json`) | Base `Qwen3.5-2B` | `dataset_en_tools_v3` | Earlier | `1.91` | `3.62` | `24/50` (`48.0%`) |
| **`SFT v4`** (`eval_v4.json`) | Base `Qwen3.5-2B` | `dataset_en_tools_v4` (`526`) | Set A | `1.76` | `4.24` | `14/50` (`28.0%`, `[17.5%, 41.7%]`) |
| `GRPO v2` | `SFT v4` | `dataset_en_tools_v4` | Set A | `1.81` | `4.18` | `10/50` (`20.0%`) |
| **`GRPO v3`** (`eval_grpo_v3.json`) | `SFT v4` | `dataset_en_tools_v4`, `beta=0.04` | Set A | `1.88` | `4.28` | **`9/50` (`18.0%`, `[9.8%, 30.8%]`)** |
| `GRPO v4` | `SFT v4` | `dataset_en_tools_v4` | Set A | `1.94` | `4.08` | `12/50` (`24.0%`) |
| `SFT v5` | Base `Qwen3.5-2B` | `dataset_en_tools_v5` (`1,316`) | Set B | `1.70` | `4.36` | `14/50` (`28.0%`) |
| `GRPO v5` | `SFT v5` | `dataset_en_tools_v5` | Set B | `1.76` | `4.44` | `13/50` (`26.0%`) |
| `GRPO v6` | `SFT v5` | `dataset_en_tools_v5` | Set B | `1.81` | **`4.48`** | `11/50` (`22.0%`) |
| **`SFT v6`** (`eval_v6_sft.json`) | Base `Qwen3.5-2B` | `dataset_en_public_v6` (`2,375`: `v5` + `1,059` Lichess) | Set B | **`1.66`** | `4.38` | `10/50` (`20.0%`, `[11.2%, 33.0%]`) |
| `GRPO v7` | `SFT v6` | `combined_puzzles`, `250` steps, `beta=0.04, lr=8e-6` | Set B | `1.73` | `4.30` | `14/50` (`28.0%`) |
| **`GRPO v8`** (`eval_grpo_v8.json`) | `SFT v6` | `combined_puzzles`, `100` steps, `G=5, beta=0.08, lr=4e-6` | Set B | `1.67` | `4.36` | **`8/50` (`16.0%`, `[8.3%, 28.5%]`)** |

Anonymized per-example outputs and judge verdicts for the four key checkpoints (`eval_v4.json`, `eval_grpo_v3.json`, `eval_v6_sft.json`, `eval_grpo_v8.json`) are published in [`evaluations/`](evaluations/).

---

## 5. Paired Statistical Comparisons (`n = 50`)

Because `n = 50` is small, individual step-to-step differences are **directional, not statistically significant at `p < 0.05`**:

| Paired Comparison | Val Set | Fixed (`Err → OK`) | Regressed (`OK → Err`) | Both Err | Both OK | Exact McNemar `p` | Avg Length (chars) |
|---|---|---:|---:|---:|---:|---:|---|
| `SFT v4` → `GRPO v3` | Set A | `7` (`#18, 24, 30, 31, 37, 38, 48`) | `2` (`#14, 21`) | `7` | `34` | `0.1797` | `260.0 → 234.9` |
| `SFT v5` → `GRPO v6` | Set B | `7` (`#7, 36, 43, 46, 48, 49, 50`) | `4` (`#15, 19, 35, 40`) | `7` | `32` | `0.5488` | `256.8 → 260.6` |
| `SFT v6` → `GRPO v8` | Set B | `3` (`#12, 33, 38`) | `1` (`#28`) | `7` | `39` | `0.6250` | `254.0 → 257.5` |

### Why `GRPO v7` Regressed (`20% → 28%`) While `GRPO v8` Improved (`20% → 16%`)
- In `GRPO v7` (`250` steps, `beta=0.04, lr=8e-6`), the policy drifted from `SFT v6` (`PPL 1.66 → 1.73`) and collapsed onto a generic template (`"moves that knight to safety"` on `#26, 32, 34, 35, 41` even when the knight moving was on `c6` rather than the hanging knight on `h6`).
- In `GRPO v8` (`100` steps, `beta=0.08, lr=4e-6`), doubling the KL penalty and halving the learning rate kept `PPL` at `1.67` while fixing 3 errors (`#12, 33, 38`) with 1 regression (`#28`: `"f7 is defended only by the king"` instead of attacked by the king).

### Known Evaluation Failure: False Negative in Factual Error Detection

During post-evaluation review, a concrete false negative was identified in `evaluations/eval_grpo_v8.json` (**Example #1**, FEN `r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3`, played `3...Nf6??`, refutation `4. Qxf7#`):

- **Verbatim model response (`GRPO v8`):** *"Your move Nf6 was bad because it left the f7-pawn completely undefended, allowing White to deliver immediate checkmate with Qxf7#. Stockfish's best move g6 attacks the queen on h5, forcing it to retreat and preventing the mate."*
- **Factual error:** The `f7` pawn is **not** undefended—it is defended by Black's king on `e8`. `4. Qxf7#` is checkmate because White's bishop on `c4` protects the queen on `f7`, preventing `Kxf7`.
- **Original evaluator verdicts:**
  - **LLM Judge (`deepseek/deepseek-v4.1-flash-1214`):** `score: 5`, `factual_error: False`.
  - **Deterministic reward (`chess_reward.py`):** `reward: 1.6`, `errors: []`.
- **Verified causes vs. hypotheses:**
  - *Verified in `chess_reward.py`:* The `falsely_claimed_undefended` regex only matches `"undefended <piece> on <sq>"` or `"on <sq> ... undefended"`, so `"f7-pawn completely undefended"` did not trigger the check even though `python-chess` confirms `e8` defends `f7`.
  - *Verified in `eval_grpo_v8.json`:* The teacher reference itself contained the loose phrasing `"left the f7-pawn undefended"`, and the LLM judge prompt shows that teacher reference alongside the student output—likely causing the judge to accept the same imprecise phrasing rather than checking `Ke8`'s defense from first principles.

> **Important qualification:** Reported factual error rates (`16%`–`28%`) reflect errors detected by our current evaluation protocol (`LLM-as-a-Judge` + `chess_reward.py`) and should **not** be interpreted as exhaustive ground-truth error rates.

---

## 6. Reward Function Audit (`src/chess_coach/chess_reward.py`)

`score_response(text, puzzle)` runs locally at **`$0` API cost** during GRPO training (API costs apply only to optional external teacher distillation and external LLM-as-a-Judge evaluation):

1. **Deterministically verified chess facts (`python-chess`):**
   - `illegal_move`: Flags any SAN move token not in legal moves or Stockfish PVs (`-0.8` each, capped at `-1.6`; `+0.3` if none).
   - `wrong_piece_on_sq`: Checks `<color?> <piece> on <square>` and `<square>-<piece>` against initial, after-played, and Stockfish PV boards (`-1.0` each, capped at `-2.0`).
   - `false_defense_claim` / `false_attack_claim`: Verifies `b_best.attacks(best_mv.to_square)` against claimed defended/attacked squares or piece types (`-0.7` to `-0.8`).
   - `false_fork_claim`: Verifies whether `best_mv` or `refutation[0]` actually attacks `>= 2` high-value targets/king (`-0.8`).
   - `capture_sq_mismatch` / `capture_piece_mismatch`: Cross-checks `"captures <piece> ... with <SAN>"` against the piece on the SAN destination square (`-0.9`).
   - `false_king_defense` / `wrong_color_your_pawn` / `falsely_claimed_undefended` / `confused_piece_identity`.
2. **Heuristic text & format checks:**
   - Language check (`cjk_char`: `-3.0`), length/punctuation (`60–550` chars ending in `.!?`: `-0.5`, sweet spot `90–450`: `+0.3`), explicit mention of `played_san` and `best_san` (`+0.3` each / `-0.5` missing), `"for nothing"` on a capture (`-1.0`), `"for a pawn"` on a non-capture (`-1.0`), `"wins material"` on an even trade (`-1.0`), `"mate"` mention when `#` is in PV (`+0.4` / `-0.6`).
3. **Stockfish-derived inputs:** Uses precomputed `played_san`, `best_san`, `refutation_pv_san`, `best_pv_san` from `puzzles.json` (no Stockfish subprocess is spawned inside `score_response`).
4. **LLM-based assessments:** None during GRPO (`$0` API cost).
5. **Known reward-hacking vectors:** A short template that merely echoes `played_san`, `best_san`, `"mate"`, and pads to 90 characters without making checkable square/piece claims can still score `+1.2` (`0.3 + 0.3 + 0.3 + 0.3`). Pairing GRPO with KL regularization (`beta=0.08`) against the SFT reference adapter is therefore essential to preserve explanatory usefulness.

---

## 7. Next Step: Held-Out Test Set Proposal (200–500 Independent Positions)

Because Val Set B was used repeatedly for model selection (`SFT v5 → GRPO v6 → SFT v6 → GRPO v7/v8`), a genuinely held-out evaluation is needed before making strong statistical claims:

- **Protocol:** Sample **300 independent positions** (e.g., 150 personal + 150 public Lichess games) deduplicated by both `game_id/url` and `FEN` against all `train.jsonl` and `val.jsonl` files.
- **Estimated runtime & cost (not executed yet — requires approval):**
  - Local `Qwen3.5-2B` generation + perplexity on 300 positions (RTX 3060 12GB): **~6–8 minutes** per checkpoint.
  - Teacher/Judge (`deepseek/deepseek-v4.1-flash-1214` via OpenRouter, ~600 input + 100 output tokens × 300): **~$0.05–$0.15 per evaluated checkpoint**.
