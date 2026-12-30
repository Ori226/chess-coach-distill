"""Deterministic tests for core CPU pipeline, board tools, trainer UI, server security, and known limitations."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import chess
import pytest

from chess_coach.analyze_mistakes import analyze_games, game_phase, load_recent_games, score_to_cp
from chess_coach.board_tools import board_facts, build_live_tool_context, check_move, inspect_square
from chess_coach.build_trainer import HTML_TEMPLATE
from chess_coach.chess_reward import score_response
from chess_coach.serve_trainer import TrainerHandler

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_stockfish() -> Path | None:
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    for cand in ("/usr/games/stockfish", "/usr/local/bin/stockfish", "/opt/homebrew/bin/stockfish"):
        if Path(cand).exists():
            return Path(cand)
    return None


def test_pgn_parsing_and_demo_puzzles_valid() -> None:
    demo_pgn = REPO_ROOT / "examples" / "demo.pgn"
    games = load_recent_games(demo_pgn, limit=10)
    assert len(games) == 3

    demo_puzzles = json.loads((REPO_ROOT / "examples" / "demo_puzzles.json").read_text(encoding="utf-8"))
    puzzles = demo_puzzles["puzzles"]
    assert len(puzzles) >= 1
    for p in puzzles:
        b = chess.Board(p["fen"])
        assert chess.Move.from_uci(p["played_uci"]) in b.legal_moves
        assert chess.Move.from_uci(p["best_uci"]) in b.legal_moves


def test_missing_pgn_and_missing_stockfish_raise_clean_errors(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="PGN file not found"):
        analyze_games("player", tmp_path / "missing.pgn", Path("/usr/games/stockfish"), tmp_path, 5, 6, 5)

    demo_pgn = REPO_ROOT / "examples" / "demo.pgn"
    with pytest.raises(SystemExit, match="Stockfish binary not found"):
        analyze_games("player", demo_pgn, tmp_path / "missing_sf", tmp_path, 5, 6, 5)


def test_board_tools_facts_and_move_check() -> None:
    # 1. e4 e5 2. Qh5 Nc6 3. Bc4
    fen = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
    board = chess.Board(fen)
    sq_info = inspect_square(board, "f7")
    assert "black pawn" in sq_info.lower()
    assert "Black=1" in sq_info  # Black king on e8 defends f7

    facts = board_facts(board)
    assert "Turn: Black" in facts
    assert "Undefended attacked pieces: none" in facts

    chk = check_move(board, "g6")
    assert "LEGAL" in chk and "g6" in chk

    illegal = check_move(board, "Qxd8")
    assert "ILLEGAL" in illegal

    ctx = build_live_tool_context(fen, "What happens if Nf6? Or g6?")
    assert "VERIFIED FACTS" in ctx


def test_build_trainer_missing_puzzles_and_html_escaping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_coach import build_trainer

    monkeypatch.setattr("sys.argv", ["chess-coach-build-trainer", "--puzzles", str(tmp_path / "missing.json")])
    with pytest.raises(SystemExit, match="Puzzle file not found"):
        build_trainer.main()

    out_html = tmp_path / "trainer.html"
    puzzles_file = tmp_path / "puzzles.json"
    puzzles_file.write_text(json.dumps({"puzzles": []}), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["chess-coach-build-trainer", "--puzzles", str(puzzles_file), "--out", str(out_html)],
    )
    build_trainer.main()
    rendered = out_html.read_text(encoding="utf-8")
    assert "No blunder puzzles found" in rendered
    assert "escapeHtml(p.opponent" in HTML_TEMPLATE


def test_server_blocks_dotfiles_and_serves_status(tmp_path: Path) -> None:
    import http.server
    from functools import partial

    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=secret-test-key\n", encoding="utf-8")
    (tmp_path / "trainer.html").write_text("<html><body>Demo Trainer</body></html>", encoding="utf-8")

    class _TestHandler(TrainerHandler):
        def __init__(self, *args, **kwargs):
            http.server.SimpleHTTPRequestHandler.__init__(self, *args, directory=str(tmp_path), **kwargs)

        def log_message(self, format, *args):  # noqa: A002
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            assert r.status == 200
            assert "Demo Trainer" in r.read().decode("utf-8")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/local/status", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert "available" in st

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/.env", timeout=5)
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(_find_stockfish() is None, reason="Stockfish binary not installed")
def test_stockfish_integration_on_demo_pgn(tmp_path: Path) -> None:
    sf = _find_stockfish()
    assert sf is not None
    demo_pgn = REPO_ROOT / "examples" / "demo.pgn"
    analyze_games("player", demo_pgn, sf, tmp_path, limit=3, depth=6, max_puzzles=5)
    out = json.loads((tmp_path / "puzzles.json").read_text(encoding="utf-8"))
    assert out["games_analyzed"] == 3
    assert len(out["puzzles"]) >= 1


@pytest.mark.xfail(
    reason="Known limitation preserved for experimental baseline: hyphenated 'f7-pawn completely undefended' "
    "is not matched by chess_reward.falsely_claimed_undefended regex.",
    strict=True,
)
def test_known_limitation_f7_pawn_undefended_regression() -> None:
    p = {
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
        "best_pv_san": "3...g6",
    }
    resp = (
        "Your move Nf6 was bad because it left the f7-pawn completely undefended, allowing White to deliver immediate checkmate with Qxf7#. "
        "Stockfish's best move g6 attacks the queen on h5, forcing it to retreat and preventing the mate."
    )
    res = score_response(resp, p)
    assert any(e.startswith("falsely_claimed_undefended") for e in res["errors"])
