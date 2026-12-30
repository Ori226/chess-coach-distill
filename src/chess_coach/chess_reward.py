#!/usr/bin/env python3
"""Deterministic, $0-cost chess factuality reward for GRPO and offline evaluation."""

from __future__ import annotations

import re
import chess

SAN_TOKEN_RE = re.compile(r"\b(?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?)\b")
SQ_PIECE_RE = re.compile(
    r"\b(?:(White|Black)(?:'s|’s)?\s+)?(pawn|knight|bishop|rook|queen|king)\s+on\s+([a-h][1-8])\b",
    re.IGNORECASE,
)
SQ_DASH_PIECE_RE = re.compile(
    r"\b([a-h][1-8])[-\s]+(pawn|knight|bishop|rook|queen|king)\b",
    re.IGNORECASE,
)

PIECE_MAP = {
    "pawn": chess.PAWN,
    "knight": chess.KNIGHT,
    "bishop": chess.BISHOP,
    "rook": chess.ROOK,
    "queen": chess.QUEEN,
    "king": chess.KING,
}
PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}


def _collect_boards_and_moves(p: dict) -> tuple[list[chess.Board], set[str], bool]:
    """Return [initial, after_played, after_best] boards, allowed SANs, and whether best_move is an equal/losing trade."""
    b0 = chess.Board(p["fen"])
    allowed = {p["played_san"].rstrip("+#"), p["best_san"].rstrip("+#")}
    for m in b0.legal_moves:
        allowed.add(b0.san(m).rstrip("+#"))

    boards = [b0]
    played_mv = chess.Move.from_uci(p["played_uci"])
    b_played = b0.copy()
    b_played.push(played_mv)
    boards.append(b_played)
    for tok in (p.get("refutation_pv_san") or "").split():
        if tok[0].isdigit():
            continue
        try:
            mv = b_played.parse_san(tok)
            allowed.add(tok.rstrip("+#"))
            b_played = b_played.copy()
            b_played.push(mv)
            boards.append(b_played)
        except ValueError:
            break

    best_mv = chess.Move.from_uci(p["best_uci"])
    b_best = b0.copy()
    b_best.push(best_mv)
    boards.append(b_best)
    best_pv_moves = [best_mv]
    for tok in (p.get("best_pv_san") or "").split():
        if tok[0].isdigit():
            continue
        try:
            mv = b_best.parse_san(tok)
            allowed.add(tok.rstrip("+#"))
            if mv != best_mv:
                best_pv_moves.append(mv)
                b_best = b_best.copy()
                b_best.push(mv)
                boards.append(b_best)
        except ValueError:
            break

    is_even_trade = False
    if b0.is_capture(best_mv) and len(best_pv_moves) >= 2:
        recap = best_pv_moves[1]
        if recap.to_square == best_mv.to_square:
            cap_p = b0.piece_at(best_mv.to_square)
            att_p = b0.piece_at(best_mv.from_square)
            if cap_p and att_p and PIECE_VAL[cap_p.piece_type] <= PIECE_VAL[att_p.piece_type]:
                is_even_trade = True

    return boards, allowed, is_even_trade


def score_response(text: str, p: dict) -> dict:
    """Compute deterministic chess factuality reward and error tags for a candidate response."""
    reward = 0.0
    errors: list[str] = []
    txt = text.strip()

    if any("\u4e00" <= c <= "\u9fff" for c in txt):
        return {"reward": -3.0, "errors": ["cjk_char"]}

    if len(txt) < 60 or len(txt) > 550 or txt[-1] not in ".!?":
        reward -= 0.5
        errors.append("bad_length_or_truncated")
    elif 90 <= len(txt) <= 450:
        reward += 0.3

    played_clean = p["played_san"].rstrip("+#")
    best_clean = p["best_san"].rstrip("+#")
    if played_clean in txt:
        reward += 0.3
    else:
        reward -= 0.5
        errors.append("missing_played")
    if best_clean in txt:
        reward += 0.3
    else:
        reward -= 0.5
        errors.append("missing_best")

    boards, allowed, is_even_trade = _collect_boards_and_moves(p)
    b0 = boards[0]

    # 1. Check for illegal/hallucinated SAN tokens
    illegal_hits = 0
    for tok in SAN_TOKEN_RE.findall(txt):
        if tok.rstrip("+#") not in allowed:
            illegal_hits += 1
            errors.append(f"illegal_move:{tok}")
    if illegal_hits:
        reward -= min(1.6, 0.8 * illegal_hits)
    else:
        reward += 0.3

    # 2. Check explicit "<color?> <piece> on <square>" and "<square>-<piece>" claims against board states
    verified_sq = 0
    wrong_sq = 0
    sq_claims = list(SQ_PIECE_RE.findall(txt)) + [("", pc, sq) for sq, pc in SQ_DASH_PIECE_RE.findall(txt)]
    for color_str, piece_str, sq_str in sq_claims:
        sq = chess.parse_square(sq_str.lower())
        want_type = PIECE_MAP[piece_str.lower()]
        want_color = None
        if color_str:
            want_color = chess.WHITE if color_str.lower() == "white" else chess.BLACK

        matched = False
        for b in boards:
            pc = b.piece_at(sq)
            if pc and pc.piece_type == want_type and (want_color is None or pc.color == want_color):
                matched = True
                break
        if matched:
            verified_sq += 1
        else:
            wrong_sq += 1
            errors.append(f"wrong_piece_on_sq:{color_str}_{piece_str}_on_{sq_str}")

    reward -= min(2.0, 1.0 * wrong_sq)

    # 3. Capture blunder called "for nothing" / "for free", or non-capture called "for a pawn"
    played_mv = chess.Move.from_uci(p["played_uci"])
    low = txt.lower()
    if b0.is_capture(played_mv) and ("for nothing" in low or "for free" in low):
        reward -= 1.0
        errors.append("capture_called_for_nothing")
    if (not b0.is_capture(played_mv)) and re.search(r"\bfor (?:only )?a pawn\b", low):
        reward -= 1.0
        errors.append("non_capture_called_for_a_pawn")

    # 4. Even trade or quiet move called "wins a <piece>" / "wins material" / "for free"
    if is_even_trade and re.search(r"\b(?:wins|winning) (?:material|(?:a |the )?(?:knight|bishop|rook|queen|piece))\b|\bfor free\b", low):
        reward -= 1.0
        errors.append("trade_called_win")

    # 4b. Check "protects/defends/guards <sq>" claims after best_move
    best_mv = chess.Move.from_uci(p["best_uci"])
    b_best = b0.copy()
    b_best.push(best_mv)
    for def_m in re.finditer(r"\b(?:protects|defends|guards|keeps)\s+(?:your\s+|the\s+)?([a-h][1-8])(?:[-\s]*pawn)?\b", low):
        sq = chess.parse_square(def_m.group(1))
        if sq not in b_best.attacks(best_mv.to_square):
            reward -= 0.8
            errors.append(f"false_defense_claim:{def_m.group(1)}")

    # 4b-2. Check false "attacks <piece>" claims after best_move
    best_attacks = b_best.attacks(best_mv.to_square)
    opp_color = not b0.turn
    for att_m in re.finditer(
        r"\battacks\s+(?:white's|white’s|black's|black’s|the|your|opponent's)?\s*(pawn|knight|bishop|rook|queen|king)(?:\s+on\s+([a-h][1-8]))?\b",
        low,
    ):
        want_pt = PIECE_MAP[att_m.group(1)]
        sq_opt = att_m.group(2)
        if sq_opt:
            sq = chess.parse_square(sq_opt)
            pc = b_best.piece_at(sq)
            if sq not in best_attacks or not pc or pc.piece_type != want_pt:
                reward -= 0.8
                errors.append(f"false_attack_claim:{att_m.group(1)}_on_{sq_opt}")
        else:
            hit = any(
                (pc := b_best.piece_at(sq)) is not None and pc.color == opp_color and pc.piece_type == want_pt
                for sq in best_attacks
            )
            if not hit:
                reward -= 0.7
                errors.append(f"false_attack_claim:{att_m.group(1)}")

    # 4b-3. Check false "fork" claim when neither best_move nor refutation[0] forks 2+ valuable targets
    if re.search(r"\b(?:knight |bishop |queen |pawn )?fork\b", low):
        def _is_fork(board_after: chess.Board, mv: chess.Move, att_color: bool) -> bool:
            tgt_color = not att_color
            hits = 0
            for sq in board_after.attacks(mv.to_square):
                pc = board_after.piece_at(sq)
                if pc and pc.color == tgt_color and (pc.piece_type == chess.KING or PIECE_VAL[pc.piece_type] >= 3):
                    hits += 1
            return hits >= 2

        b_played = boards[1] if len(boards) > 1 else b0
        ref0_mv = None
        for tok in (p.get("refutation_pv_san") or "").split():
            clean_tok = re.sub(r"^\d+\.+", "", tok)
            if not clean_tok:
                continue
            try:
                ref0_mv = b_played.parse_san(clean_tok)
            except ValueError:
                ref0_mv = None
            break
        fork_ok = _is_fork(b_best, best_mv, b0.turn)
        if not fork_ok and ref0_mv is not None:
            b_ref = b_played.copy()
            b_ref.push(ref0_mv)
            fork_ok = _is_fork(b_ref, ref0_mv, b_played.turn)
        if not fork_ok:
            reward -= 0.8
            errors.append("false_fork_claim")

    # 4b-4. Check capture target mismatch: "capture(s) ... <piece> (on <sq>)? with <SAN>"
    for cap_m in re.finditer(
        r"\bcaptur(?:e|es|ing)\s+(?:your\s+|the\s+|white's\s+|black's\s+)?(pawn|knight|bishop|rook|queen)(?:\s+on\s+([a-h][1-8]))?[^.]{0,45}?\bwith\s+([KQRBN]?[a-h]?[1-8]?x[a-h][1-8](?:=[QRBN])?[+#]?)",
        text,
        re.IGNORECASE,
    ):
        want_pt = PIECE_MAP[cap_m.group(1).lower()]
        sq_named = cap_m.group(2).lower() if cap_m.group(2) else None
        san_tok = cap_m.group(3)
        sq_m = re.search(r"x([a-h][1-8])", san_tok)
        if sq_m:
            cap_sq_str = sq_m.group(1).lower()
            if sq_named and sq_named != cap_sq_str:
                reward -= 0.9
                errors.append(f"capture_sq_mismatch:{sq_named}_vs_{cap_sq_str}")
            else:
                cap_sq = chess.parse_square(cap_sq_str)
                matched_cap = any(
                    (pc := b.piece_at(cap_sq)) is not None and pc.piece_type == want_pt
                    for b in boards[:3]
                )
                if not matched_cap:
                    reward -= 0.9
                    errors.append(f"capture_piece_mismatch:{cap_m.group(1)}_on_{cap_sq_str}")

    # 4b-5. Check "defended (only)? by the king" when opponent's king actually attacks it
    for kd_m in re.finditer(r"\b([a-h][1-8])\s+is\s+defended\s+(?:only\s+)?by\s+(?:the\s+|white's\s+|black's\s+)?king\b", low):
        sq = chess.parse_square(kd_m.group(1))
        own_king_sq = b0.king(b0.turn)
        if own_king_sq is None or own_king_sq not in b0.attackers(b0.turn, sq):
            reward -= 0.8
            errors.append(f"false_king_defense:{kd_m.group(1)}")

    # 4b-6. Check "attacks your <sq>-pawn" when <sq> holds an opponent pawn
    for yp_m in re.finditer(r"\battacks\s+your\s+([a-h][1-8])[-\s]*pawn\b", low):
        sq = chess.parse_square(yp_m.group(1))
        pc = b0.piece_at(sq)
        if pc and pc.color != b0.turn:
            reward -= 0.8
            errors.append(f"wrong_color_your_pawn:{yp_m.group(1)}")

    for ret_m in re.finditer(r"\bretreat square on ([a-h][1-8])\b", low):
        sq = chess.parse_square(ret_m.group(1))
        pc = b_best.piece_at(sq)
        if pc and pc.color == b0.turn:
            reward -= 0.8
            errors.append(f"false_retreat_occupied:{ret_m.group(1)}")

    # 4c. Catch confusing a different piece of the same type with best_move's moving piece
    best_piece = b0.piece_at(best_mv.from_square)
    if best_piece:
        best_pname = next((k for k, v in PIECE_MAP.items() if v == best_piece.piece_type), "")
        best_from_sq = chess.square_name(best_mv.from_square)
        other_same_sq = [
            sq_s.lower()
            for _, p_s, sq_s in sq_claims
            if p_s.lower() == best_pname and sq_s.lower() != best_from_sq
        ]
        if other_same_sq and re.search(
            rf"\b(?:moves that {best_pname}|saves that {best_pname} by moving it|retreats (?:the|that) {best_pname})\b",
            low,
        ):
            reward -= 1.2
            errors.append(f"confused_piece_identity:{best_pname}_from_{best_from_sq}")

    # 5. Check "undefended <piece> on <sq>" or "<piece> on <sq> (is|was|remains) undefended"
    for sq_m in re.finditer(r"(?:undefended\s+(?:\w+\s+)?on\s+([a-h][1-8])|on\s+([a-h][1-8])\s+(?:is|was|remains|left)\s+undefended)", low):
        sq_str = sq_m.group(1) or sq_m.group(2)
        sq = chess.parse_square(sq_str)
        is_undef = False
        for b in boards[:2]:
            pc = b.piece_at(sq)
            if pc and len(b.attackers(pc.color, sq)) == 0:
                is_undef = True
                break
        if not is_undef:
            reward -= 0.8
            errors.append(f"falsely_claimed_undefended:{sq_str}")

    # 5. Checkmate recognition
    has_mate = "#" in (p.get("refutation_pv_san") or "") or "#" in p["best_san"]
    if has_mate:
        if "mate" in low:
            reward += 0.4
        else:
            reward -= 0.6
            errors.append("missed_checkmate")

    return {"reward": round(reward, 4), "errors": errors}
