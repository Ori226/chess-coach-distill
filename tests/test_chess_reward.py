"""Unit tests for deterministic chess factuality rewards in chess_reward.py."""

from __future__ import annotations

import chess
import pytest

from chess_coach.chess_reward import score_response


def _sample_puzzle() -> dict:
    """Position after 1. e4 e5 2. Qh5 Nc6 3. Bc4 — Black plays 3...Nf6?? allowing 4. Qxf7#; best is 3...g6."""
    return {
        "id": 1,
        "fen": "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
        "turn": "black",
        "move_number": 3,
        "phase": "opening",
        "played_uci": "g8f6",
        "played_san": "Nf6",
        "best_uci": "g7g6",
        "best_san": "g6",
        "refutation_pv_san": "4. Qxf7#",
        "best_pv_san": "3...g6 4. Qf3 Nf6",
    }


def _two_knights_puzzle() -> dict:
    """Position where Black has knights on a5 and e7, plays d4?? allowing Qxa5, best is Nec6 (moving e7 knight, not a5)."""
    # White: Qa4, Kd1; Black: Ka8, Na5, Ne7, Pd5, Pe5
    fen = "k7/4n3/8/n2pp3/Q7/8/3P4/3K4 b - - 0 1"
    return {
        "id": 2,
        "fen": fen,
        "turn": "black",
        "move_number": 15,
        "phase": "middlegame",
        "played_uci": "d5d4",
        "played_san": "d4",
        "best_uci": "e7c6",
        "best_san": "Nec6",
        "refutation_pv_san": "16. Qxa5+",
        "best_pv_san": "15...Nec6",
    }


def test_correct_answer_scores_positive() -> None:
    p = _sample_puzzle()
    resp = (
        "Your move Nf6 was a blunder because it left the f7-pawn undefended, allowing White to deliver immediate checkmate with Qxf7#. "
        "Stockfish's best move g6 attacks the queen on h5 and blocks the mate threat."
    )
    res = score_response(resp, p)
    assert res["errors"] == []
    assert res["reward"] > 1.0


def test_paraphrased_correct_answer_scores_positive() -> None:
    p = _sample_puzzle()
    resp = (
        "Playing Nf6 ignores the threat on f7 and walks into checkmate after Qxf7#. "
        "Instead, pushing g6 forces White's queen back and keeps your king safe from mate."
    )
    res = score_response(resp, p)
    assert res["errors"] == []
    assert res["reward"] > 1.0


def test_incorrect_piece_identity_on_square() -> None:
    p = _sample_puzzle()
    resp = (
        "Your move Nf6 was bad because it left the bishop on f7 undefended, allowing checkmate with Qxf7#. "
        "Stockfish's best move g6 attacks the rook on h5 and stops the mate."
    )
    res = score_response(resp, p)
    assert any(e.startswith("wrong_piece_on_sq:") for e in res["errors"])
    assert res["reward"] < 0.0


def test_incorrect_piece_color() -> None:
    p = _sample_puzzle()
    resp = (
        "Your move Nf6 was bad because White's pawn on f7 is undefended, allowing checkmate with Qxf7#. "
        "Stockfish's best move g6 attacks the queen on h5."
    )
    res = score_response(resp, p)
    assert "wrong_piece_on_sq:White_pawn_on_f7" in res["errors"]


def test_illegal_move_penalized() -> None:
    p = _sample_puzzle()
    resp = (
        "Your move Nf6 was bad because White plays Qxd8# for immediate checkmate. "
        "Stockfish's best move g6 stops the mate threat on f7."
    )
    res = score_response(resp, p)
    assert "illegal_move:Qxd8" in res["errors"]


def test_capture_and_checkmate_claims() -> None:
    p = _sample_puzzle()
    # Missing checkmate mention when refutation has '#'
    resp_no_mate = (
        "Your move Nf6 was bad because it left the f7-pawn undefended, allowing Qxf7. "
        "Stockfish's best move g6 attacks the queen on h5 and defends f7."
    )
    res = score_response(resp_no_mate, p)
    assert "missed_checkmate" in res["errors"]

    # Non-capture blunder called "for only a pawn"
    resp_bad_cap = (
        "Your move Nf6 loses a knight for only a pawn after checkmate with Qxf7#. "
        "Stockfish's best move g6 prevents the mate."
    )
    res2 = score_response(resp_bad_cap, p)
    assert "non_capture_called_for_a_pawn" in res2["errors"]


def test_false_attack_and_defense_claims() -> None:
    p = _sample_puzzle()
    # g6 attacks queen on h5, does NOT defend d4 or attack Black's rook
    resp = (
        "Your move Nf6 allows immediate checkmate with Qxf7#. "
        "Stockfish's best move g6 defends your d4-pawn and attacks White's rook on a1."
    )
    res = score_response(resp, p)
    assert "false_defense_claim:d4" in res["errors"]
    assert "false_attack_claim:rook_on_a1" in res["errors"]


def test_wrong_board_state_and_confused_piece_identity() -> None:
    p = _two_knights_puzzle()
    # Claims Nec6 moves the a5 knight to safety (it actually moves the e7 knight)
    resp = (
        "Your move d4 left the knight on a5 undefended, allowing White to capture it with Qxa5+. "
        "Stockfish's best move Nec6 moves that knight to safety while keeping your pawns protected."
    )
    res = score_response(resp, p)
    assert "confused_piece_identity:knight_from_e7" in res["errors"]


def test_empty_and_excessively_short_answers() -> None:
    p = _sample_puzzle()
    assert "bad_length_or_truncated" in score_response("", p)["errors"]
    assert "bad_length_or_truncated" in score_response("Nf6 bad, g6 good.", p)["errors"]
    assert score_response("Nf6 bad, g6 good.", p)["reward"] < 0


def test_tool_echo_or_minimal_move_repetition_penalized() -> None:
    p = _sample_puzzle()
    # Merely repeating the moves without a real explanation
    echo = "Played move: Nf6. Best move: g6."
    res = score_response(echo, p)
    assert "bad_length_or_truncated" in res["errors"]
    assert res["reward"] <= 0.1


def test_contradictory_or_wrong_perspective_claims() -> None:
    p = _sample_puzzle()
    # Black's turn: claiming "attacks your e4-pawn" when e4 is White's pawn
    resp = (
        "Your move Nf6 allows checkmate with Qxf7#. "
        "Stockfish's best move g6 attacks your e4-pawn and forces the queen away."
    )
    res = score_response(resp, p)
    assert "wrong_color_your_pawn:e4" in res["errors"]
