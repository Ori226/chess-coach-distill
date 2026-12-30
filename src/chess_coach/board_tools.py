#!/usr/bin/env python3
"""Deterministic chess board tools (python-chess + Stockfish 19) for grounding LLM chat."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import chess
import chess.engine

BASE_DIR = Path.cwd()


def _find_default_stockfish() -> Path:
    local = BASE_DIR / "bin/stockfish/stockfish-linux-x86-64-universal"
    if local.exists():
        return local
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    for cand in ("/usr/games/stockfish", "/usr/local/bin/stockfish", "/opt/homebrew/bin/stockfish"):
        if Path(cand).exists():
            return Path(cand)
    return local


DEFAULT_SF = _find_default_stockfish()

SQUARE_RE = re.compile(r"\b([a-h][1-8])\b")
MOVE_RE = re.compile(r"\b(O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)\b")

PIECE_NAMES = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}


def inspect_square(board: chess.Board, square_name: str) -> str:
    """Return exact piece & color on a square, plus attackers/defenders."""
    sq = chess.parse_square(square_name)
    piece = board.piece_at(sq)
    if not piece:
        w_att = len(board.attackers(chess.WHITE, sq))
        b_att = len(board.attackers(chess.BLACK, sq))
        return f"{square_name}: empty (attacked by {w_att} White, {b_att} Black)"
    color = "White" if piece.color == chess.WHITE else "Black"
    w_att = len(board.attackers(chess.WHITE, sq))
    b_att = len(board.attackers(chess.BLACK, sq))
    return f"{square_name}: {color} {PIECE_NAMES[piece.piece_type]} (White attackers/defenders={w_att}, Black={b_att})"


def board_facts(board: chess.Board) -> str:
    """Return castling status, check status, and undefended non-pawn pieces."""
    w_castle = "can castle" if board.has_castling_rights(chess.WHITE) else "cannot castle"
    b_castle = "can castle" if board.has_castling_rights(chess.BLACK) else "cannot castle"
    undefended = []
    for sq, piece in board.piece_map().items():
        if piece.piece_type in (chess.PAWN, chess.KING):
            continue
        defenders = board.attackers(piece.color, sq)
        attackers = board.attackers(not piece.color, sq)
        if attackers and not defenders:
            color = "White" if piece.color == chess.WHITE else "Black"
            undefended.append(f"{color} {PIECE_NAMES[piece.piece_type]} on {chess.square_name(sq)}")
    undef_str = ", ".join(undefended) if undefended else "none"
    return (
        f"Turn: {'White' if board.turn == chess.WHITE else 'Black'} | "
        f"In check: {board.is_check()} | White {w_castle}, Black {b_castle} | "
        f"Undefended attacked pieces: {undef_str}"
    )


def _describe_single_move(board: chess.Board, move: chess.Move, san: str) -> str:
    """Return explicit deterministic description of a single legal move."""
    piece = board.piece_at(move.from_square)
    if not piece:
        return san
    color = "White" if piece.color == chess.WHITE else "Black"
    src = chess.square_name(move.from_square)
    dst = chess.square_name(move.to_square)
    if board.is_castling(move):
        desc = f"{color} castles ({san})"
    else:
        p_name = PIECE_NAMES[piece.piece_type]
        cap = board.piece_at(move.to_square)
        if board.is_en_passant(move):
            opp = "Black" if piece.color == chess.WHITE else "White"
            desc = f"{color} {p_name} {src}->{dst} captures {opp} Pawn en passant"
        elif cap:
            cap_color = "White" if cap.color == chess.WHITE else "Black"
            desc = f"{color} {p_name} {src}->{dst} captures {cap_color} {PIECE_NAMES[cap.piece_type]}"
        else:
            desc = f"{color} {p_name} {src}->{dst}"
    if "#" in san:
        desc += ", CHECKMATE"
    elif "+" in san:
        desc += ", check"
    return f"{san} ({desc})"


def _describe_pv(board_after: chess.Board, pv_moves: list[chess.Move], max_moves: int = 4) -> str:
    """Translate a PV move list into explicit deterministic move descriptions."""
    b = board_after.copy()
    parts = []
    for mv in pv_moves[:max_moves]:
        try:
            san = b.san(mv)
        except Exception:
            break
        parts.append(_describe_single_move(b, mv, san))
        b.push(mv)
    return " -> ".join(parts) if parts else "none"


def check_move(board: chess.Board, san: str, sf_path: Path = DEFAULT_SF, depth: int = 10) -> str:
    """Check if `san` is legal and run Stockfish 19 to get exact eval, piece safety, and PV breakdown."""
    try:
        move = board.parse_san(san)
    except ValueError:
        return f"Move '{san}': ILLEGAL in current position."

    move_desc = _describe_single_move(board, move, san)
    b2 = board.copy()
    b2.push(move)

    mover_color = board.turn
    opp_color = not mover_color
    dst_att = len(b2.attackers(opp_color, move.to_square))
    dst_def = len(b2.attackers(mover_color, move.to_square))
    safety_txt = f"destination {chess.square_name(move.to_square)} attacked={dst_att}, defended={dst_def}"

    # What enemy pieces does the moved piece attack from its new square?
    atk_targets = []
    for sq in b2.attacks(move.to_square):
        p_t = b2.piece_at(sq)
        if p_t and p_t.color == opp_color:
            atk_targets.append(f"{PIECE_NAMES[p_t.piece_type]} on {chess.square_name(sq)}")
    atk_txt = f", now attacks [{', '.join(atk_targets[:4])}]" if atk_targets else ""

    # What friendly pieces does the moved piece defend from its new square?
    def_targets = []
    for sq in b2.attacks(move.to_square):
        p_t = b2.piece_at(sq)
        if p_t and p_t.color == mover_color and p_t.piece_type != chess.KING:
            def_targets.append(f"{PIECE_NAMES[p_t.piece_type]} on {chess.square_name(sq)}")
    def_txt = f", now defends [{', '.join(def_targets[:4])}]" if def_targets else ""

    if b2.is_checkmate():
        return f"Move {move_desc}: LEGAL, {safety_txt}{atk_txt}{def_txt} | delivers CHECKMATE!"

    if not sf_path.exists():
        return f"Move {move_desc}: LEGAL, {safety_txt}{atk_txt}{def_txt}, check={b2.is_check()}."

    with chess.engine.SimpleEngine.popen_uci(str(sf_path)) as engine:
        info = engine.analyse(b2, chess.engine.Limit(depth=depth))
    pov = info["score"].pov(board.turn)
    score_str = f"Mate({pov.mate()})" if pov.is_mate() else f"{(pov.score() or 0)/100:+.2f} pawns"
    pv_moves = info.get("pv", [])
    pv_desc = _describe_pv(b2, pv_moves, max_moves=2)
    return f"Move {move_desc}: LEGAL, {safety_txt}{atk_txt}{def_txt} | eval={score_str} | immediate reply: {pv_desc}"


def build_live_tool_context(fen: str, user_text: str) -> str:
    """Inspect squares and moves mentioned in `user_text` against `fen`."""
    if not fen:
        return ""
    try:
        board = chess.Board(fen)
    except ValueError:
        return ""

    lines = ["[LIVE BOARD TOOL OUTPUT — VERIFIED FACTS]", board_facts(board)]

    checked_moves = set()
    for m_tok in MOVE_RE.findall(user_text)[:4]:
        if m_tok in checked_moves:
            continue
        checked_moves.add(m_tok)
        res = check_move(board, m_tok)
        if "ILLEGAL" in res and SQUARE_RE.fullmatch(m_tok):
            continue
        lines.append(res)

    checked_sqs = set()
    for sq_tok in SQUARE_RE.findall(user_text)[:4]:
        if sq_tok in checked_sqs:
            continue
        checked_sqs.add(sq_tok)
        lines.append(inspect_square(board, sq_tok))

    return "\n".join(lines)


if __name__ == "__main__":
    test_fen = "r1bqk1nr/pppp1ppp/2n5/2b1p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 4 4"
    print(build_live_tool_context(test_fen, "What happens if I play Nf6 or g6? Also check h5 and f7."))
