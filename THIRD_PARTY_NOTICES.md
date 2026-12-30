# Third-Party Notices and Licensing Boundaries

## 1. Original Software Source Code

The original source code in this repository is:

- **Copyright:** `Copyright (c) 2026 Ori Tal`
- **License:** GNU General Public License v3.0 only (`GPL-3.0-only`) — see [`LICENSE`](LICENSE).

---

## 2. Scope Distinction (Code vs. Weights, Data, and Outputs)

The `GPL-3.0-only` license applies **only** to the original software source code in this repository. It does **not** automatically relicense:

- **Pre-trained model weights** (e.g., `Qwen/Qwen3.5-2B`, which are downloaded separately from Hugging Face and remain governed by their own license, such as Apache-2.0).
- **Training datasets** (your personal exported `.pgn` files, or optional public game archives such as Lichess CC0 games).
- **Teacher-generated outputs** (distillation datasets or judge evaluations produced via external models/APIs, which remain subject to the respective model license and API provider terms of service).
- **Third-party software dependencies** (which remain governed by their respective upstream licenses and copyright notices).

---

## 3. Software Dependencies & External Tools

| Component | Role | Verified License | Redistribution / Attribution Notes |
| :--- | :--- | :--- | :--- |
| **`python-chess`** (`chess` v1.11.2) | Chess rules, FEN/PGN parsing, board validation | `GPL-3.0+` | Installed as a Python dependency; compatible with `GPL-3.0-only`. |
| **`Stockfish`** | Chess engine for blunder analysis | `GPL-3.0` | External binary installed separately by the user; not bundled in this repository. |
| **`PyTorch`** (`torch` v2.11.0) | Tensor & training runtime (`[train]`) | `BSD-3-Clause` | Optional training dependency; compatible with `GPL-3.0-only`. |
| **`Hugging Face Transformers`** (`transformers` v5.6.2) | Model loading & generation (`[train]`) | `Apache-2.0` | Optional training dependency; compatible with `GPL-3.0-only`. |
| **`PEFT`** (`peft` v0.21.3) | LoRA / QLoRA adapters (`[train]`) | `Apache-2.0` | Optional training dependency; compatible with `GPL-3.0-only`. |
| **`Accelerate`** (`accelerate` v1.13.0) | Device & training orchestration (`[train]`) | `Apache-2.0` | Optional training dependency; compatible with `GPL-3.0-only`. |
| **`bitsandbytes`** (`v0.51.0`) | 4-bit NF4 quantization (`[train]`) | `MIT` | Optional training dependency; compatible with `GPL-3.0-only`. |
| **`pytest`** (`v9.0.3`) | Unit testing (`[dev]`) | `MIT` | Development/test dependency only. |

---

## 4. Model Weights, Datasets, and API Providers

- **`Qwen/Qwen3.5-2B`:** Base model weights are **not** bundled in this repository. When downloaded from Hugging Face, they are governed by their upstream license (`Apache-2.0`) and any applicable model card notices.
- **Lichess Public Games (Optional):** Public game archives from Lichess (`database.lichess.org`) are dedicated under **CC0 1.0**.
- **Teacher & Judge APIs (Optional):**
  - Open-weight DeepSeek models (such as `deepseek/deepseek-chat-v3-0324`) carry open licenses (e.g., MIT) upstream, while hosted API access (e.g., OpenRouter) is also governed by the API provider's terms of service.
  - Proprietary APIs (such as Google Gemini) are **not** recommended for model distillation due to provider terms restricting competing model training.
- **Evaluations (`evaluations/*.json`):** Contains anonymized model outputs and judge verdicts generated during repository evaluation; no third-party personal game archives or credentials are included.
