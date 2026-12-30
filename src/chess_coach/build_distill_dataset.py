#!/usr/bin/env python3
"""Generate a grounded, quality-filtered Hebrew/English chess-explanation dataset."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import chess

from chess_coach.board_tools import build_live_tool_context

BASE_DIR = Path.cwd()
PUZZLES_JSON = BASE_DIR / "puzzles.json"
DATASET_DIR = BASE_DIR / "dataset"
ENV_FILE = Path.cwd() / ".env"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

PIECE_HE = {
    chess.PAWN: "רגלי",
    chess.KNIGHT: "פרש",
    chess.BISHOP: "רץ",
    chess.ROOK: "צריח",
    chess.QUEEN: "מלכה",
    chess.KING: "מלך",
}

PIECE_EN = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}


def annotate_move_en(board: chess.Board, move: chess.Move, san: str) -> str:
    """Return deterministic English description of a move (color, piece, capture target, check/mate)."""
    try:
        piece = board.piece_at(move.from_square)
        if not piece:
            return san
        color = "White" if piece.color == chess.WHITE else "Black"
        if board.is_castling(move):
            desc = f"{color} castles"
        else:
            p_name = PIECE_EN[piece.piece_type]
            dest = chess.square_name(move.to_square)
            cap = board.piece_at(move.to_square)
            if board.is_en_passant(move):
                opp = "Black" if piece.color == chess.WHITE else "White"
                desc = f"{color} {p_name} captures {opp} Pawn en passant on {dest}"
            elif cap:
                cap_color = "White" if cap.color == chess.WHITE else "Black"
                desc = f"{color} {p_name} captures {cap_color} {PIECE_EN[cap.piece_type]} on {dest}"
            else:
                desc = f"{color} {p_name} to {dest}"
        if "#" in san:
            desc += ", checkmate"
        elif "+" in san:
            desc += ", check"
        return f"{san} [{desc}]"
    except Exception:
        return san


def annotate_pv_en(board: chess.Board, pv_san_str: str, max_moves: int = 4) -> str:
    """Step through a SAN PV string on a board and annotate each move deterministically."""
    if not pv_san_str:
        return "N/A"
    b = board.copy()
    annotated = []
    tokens = [t for t in pv_san_str.split() if not t[0].isdigit()]
    for san in tokens[:max_moves]:
        try:
            move = b.parse_san(san)
        except ValueError:
            annotated.append(san)
            break
        annotated.append(annotate_move_en(b, move, san))
        b.push(move)
    return " -> ".join(annotated) if annotated else "N/A"


def annotate_move_he(board: chess.Board, uci: str, san: str) -> str:
    """Return deterministic Hebrew description of a move (piece type, capture target, check/mate)."""
    try:
        move = chess.Move.from_uci(uci)
        piece = board.piece_at(move.from_square)
        if not piece:
            return san
        if board.is_castling(move):
            desc = "הצרחה"
        else:
            p_name = PIECE_HE[piece.piece_type]
            dest = chess.square_name(move.to_square)
            cap = board.piece_at(move.to_square)
            if board.is_en_passant(move):
                desc = f"{p_name} מכה רגלי ב-{dest}"
            elif cap:
                desc = f"{p_name} מכה {PIECE_HE[cap.piece_type]} ב-{dest}"
            else:
                desc = f"{p_name} ל-{dest}"
        if "#" in san:
            desc += " (מט)"
        elif "+" in san:
            desc += " (שח)"
        return f"{san} [{desc}]"
    except Exception:
        return san


def load_env_key(names: list[str]) -> str:
    if not ENV_FILE.exists():
        return ""
    env: dict[str, str] = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    for name in names:
        if env.get(name):
            return env[name]
    return ""


def build_system_prompt(p: dict, lang: str = "he") -> str:
    if lang == "en":
        board = chess.Board(p["fen"])
        played_move = chess.Move.from_uci(p["played_uci"])
        best_move = chess.Move.from_uci(p["best_uci"])
        played_desc = annotate_move_en(board, played_move, p["played_san"])
        best_desc = annotate_move_en(board, best_move, p["best_san"])

        b_after_blunder = board.copy()
        b_after_blunder.push(played_move)
        ref_pv_desc = annotate_pv_en(b_after_blunder, p.get("refutation_pv_san") or "", max_moves=2)
        best_pv_desc = annotate_pv_en(board, p.get("best_pv_san") or p["best_san"], max_moves=2)
        w_castle = "can castle" if board.has_castling_rights(chess.WHITE) else "cannot castle"
        b_castle = "can castle" if board.has_castling_rights(chess.BLACK) else "cannot castle"

        base_prompt = "\n".join(
            [
                "You are a chess coach explaining clearly and concisely in English (2 crisp sentences).",
                "Strict rules:",
                "1. Rely ONLY on the exact Stockfish, move annotations, and LIVE BOARD TOOL OUTPUT below.",
                "2. Focus ONLY on the immediate tactical consequence (what is captured, threatened, or left undefended). Do NOT narrate 3-4 moves deep.",
                "3. Do NOT invent positional claims (such as 'prepares to castle', 'blocks a piece', or 'wins a piece') unless explicitly shown in the facts below.",
                f"- Side to move: {p['turn']} (move {p['move_number']}, phase: {p['phase']}; White {w_castle}, Black {b_castle})",
                f"- Position (FEN): {p['fen']}",
                f"- Played move (blunder): {played_desc} — lost {p['cp_loss']/100:.1f} pawns",
                f"- Immediate refutation: {ref_pv_desc}",
                f"- Stockfish best move: {best_desc}",
                f"- Best immediate line: {best_pv_desc}",
            ]
        )
        tool_ctx = build_live_tool_context(p["fen"], f"{p['played_san']} {p['best_san']}")
        return f"{base_prompt}\n\n{tool_ctx}" if tool_ctx else base_prompt

    board = chess.Board(p["fen"])
    played_desc = annotate_move_he(board, p["played_uci"], p["played_san"])
    best_desc = annotate_move_he(board, p["best_uci"], p["best_san"])

    return "\n".join(
        [
            "אתה מאמן שחמט שמסביר בעברית תקנית, ברורה ותמציתית (2–3 משפטים בלבד).",
            "כללים מחייבים:",
            "1. התבסס אך ורק על נתוני Stockfish והלוח הבאים — אל תמציא מהלכים ואל תטעה בשמות הכלים.",
            "2. ציין במפורש את המהלך ששוחק, מדוע הוא טעות, ואת המהלך המומלץ.",
            f"- צד משחק: {'לבן' if p['turn'] == 'white' else 'שחור'} (מהלך {p['move_number']}, שלב: {p['phase']})",
            f"- עמדה (FEN): {p['fen']}",
            f"- המהלך ששוחק (טעות): {played_desc} — איבד {p['cp_loss']/100:.1f} רגלים",
            f"- קו ההפרכה של Stockfish אחרי הטעות: {p.get('refutation_pv_san') or 'לא זמין'}",
            f"- המהלך הטוב ביותר של Stockfish: {best_desc}",
            f"- קו ההמשך המומלץ של Stockfish: {p.get('best_pv_san') or p['best_san']}",
        ]
    )


def call_teacher(provider: str, model: str, system_text: str, user_text: str, api_key: str) -> str:
    if provider == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.25,
            "max_tokens": 260,
            "reasoning": {"effort": "none"},
        }
        for attempt in range(5):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data.get("choices", [{}])[0].get("message", {}) or {}
                return (msg.get("content") or msg.get("reasoning") or "").strip()
            except urllib.error.HTTPError as err:
                if err.code in (429, 500, 502, 503) and attempt < 4:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        return ""

    if provider == "gemini":
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": 0.25, "maxOutputTokens": 220},
        }
        for attempt in range(4):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
            except urllib.error.HTTPError as err:
                if err.code in (429, 500, 503) and attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        return ""

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.25, "num_predict": 220},
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message", {}).get("content", "") or "").strip()


def is_valid_example(text: str, p: dict, lang: str = "he") -> bool:
    if len(text) < 30 or len(text) > 700:
        return False
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return False
    has_played = p["played_san"].rstrip("+#") in text
    has_best = p["best_san"].rstrip("+#") in text
    if not (has_played and has_best):
        return False
    if lang == "en":
        return any("a" <= ch.lower() <= "z" for ch in text)
    return any("\u0590" <= ch <= "\u05ff" for ch in text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build grounded distillation dataset from puzzles.json")
    parser.add_argument("--provider", choices=["gemini", "ollama", "openrouter"], default="openrouter")
    parser.add_argument("--teacher", default="deepseek/deepseek-chat-v3-0324")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--val-count", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--lang", choices=["he", "en"], default="he")
    parser.add_argument("--match-val", type=Path, default=None, help="Optional val.jsonl to match exact validation FENs")
    parser.add_argument("--filter-judge", default="", help="Optional judge model to drop factually flawed teacher examples")
    args = parser.parse_args()

    if args.provider == "gemini":
        api_key = load_env_key(["GEMINI_API_KEY"])
        if not api_key:
            raise RuntimeError(f"GEMINI_API_KEY not found in {ENV_FILE}")
    elif args.provider == "openrouter":
        api_key = load_env_key(["OPEN_ROUTER_CHESS", "OPENROUTER_API_KEY"])
        if not api_key:
            raise RuntimeError(f"OPEN_ROUTER_CHESS / OPENROUTER_API_KEY not found in {ENV_FILE}")
    else:
        api_key = ""

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_puzzles = json.loads(PUZZLES_JSON.read_text(encoding="utf-8"))["puzzles"]
    val_fens: set[str] = set()
    if args.match_val and args.match_val.exists():
        for line in args.match_val.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sys_txt = json.loads(line)["messages"][0]["content"]
            for sline in sys_txt.splitlines():
                if sline.startswith("- Position (FEN):"):
                    val_fens.add(sline.split(":", 1)[1].strip())

    val_puzzles = [p for p in all_puzzles if p["fen"] in val_fens]
    train_candidates = [p for p in all_puzzles if p["fen"] not in val_fens][: max(0, args.limit - len(val_puzzles))]
    puzzles = val_puzzles + train_candidates if val_fens else all_puzzles[: args.limit]
    user_q = (
        "Explain simply why the move I played was bad, and what the idea behind Stockfish's best move is."
        if args.lang == "en"
        else "הסבר לי בפשטות למה המהלך ששיחקתי לא טוב, ומה הרעיון מאחורי המהלך של Stockfish."
    )

    def process_one(p: dict) -> dict | None:
        sys_prompt = build_system_prompt(p, args.lang)
        for _ in range(2):
            try:
                reply = call_teacher(args.provider, args.teacher, sys_prompt, user_q, api_key)
            except Exception as err:
                print(f"[puzzle {p['id']}] Error: {err}")
                return None
            if is_valid_example(reply, p, args.lang):
                if args.filter_judge:
                    from chess_coach.eval_llm_judge import judge_one

                    j = judge_one(api_key, args.filter_judge, sys_prompt, reply, reply)
                    if j.get("factual_error") or j.get("score", 0) < 4:
                        continue
                return {
                    "puzzle_id": p["id"],
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_q},
                        {"role": "assistant", "content": reply},
                    ],
                }
        return None

    examples: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, res in enumerate(pool.map(process_one, puzzles), start=1):
            if res is not None:
                examples.append(res)
            if idx % 50 == 0 or idx == len(puzzles):
                print(f"[{idx}/{len(puzzles)}] Valid examples collected: {len(examples)}")

    if val_fens:
        val_data = [x for x in examples if any(f in x["messages"][0]["content"] for f in val_fens)]
        val_ids = {x["puzzle_id"] for x in val_data}
        train_data = [x for x in examples if x["puzzle_id"] not in val_ids]
        random.seed(42)
        random.shuffle(train_data)
    else:
        random.seed(42)
        random.shuffle(examples)
        val_count = min(args.val_count, max(1, len(examples) // 10))
        val_data = examples[:val_count]
        train_data = examples[val_count:]

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_data) + ("\n" if train_data else ""),
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_data) + ("\n" if val_data else ""),
        encoding="utf-8",
    )
    print(f"Saved {len(train_data)} train examples to {train_path}")
    print(f"Saved {len(val_data)} val examples to {val_path}")


if __name__ == "__main__":
    main()
