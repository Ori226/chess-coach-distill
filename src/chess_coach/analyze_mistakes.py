#!/usr/bin/env python3
"""Analyze recent games with Stockfish 19 and extract blunder puzzles."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import chess
import chess.engine
import chess.pgn


def _find_default_stockfish() -> Path:
    local = Path.cwd() / "bin/stockfish/stockfish-linux-x86-64-universal"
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
DEFAULT_PGN = Path.cwd() / "all_games.pgn"


def score_to_cp(score: chess.engine.PovScore, color: chess.Color) -> int:
    """Convert a PovScore to centipawns from `color`'s perspective (mates capped at +-10000)."""
    pov = score.pov(color)
    if pov.is_mate():
        mate_moves = pov.mate()
        if mate_moves is not None and mate_moves >= 0:
            return 10000 - abs(mate_moves) * 10
        return -10000 + abs(mate_moves or 0) * 10
    return pov.score() or 0


def game_phase(move_number: int) -> str:
    if move_number <= 10:
        return "opening"
    if move_number <= 28:
        return "middlegame"
    return "endgame"


def load_recent_games(pgn_path: Path, limit: int) -> list[chess.pgn.Game]:
    """Read all games and return the last `limit` games."""
    games: list[chess.pgn.Game] = []
    with pgn_path.open(encoding="utf-8") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            games.append(game)
    return games[-limit:]


def analyze_games(
    username: str,
    pgn_path: Path,
    sf_path: Path,
    out_dir: Path,
    limit: int,
    depth: int,
    max_puzzles: int,
    max_move_num: int = 0,
    per_game: int = 0,
) -> None:
    if not pgn_path.exists():
        raise SystemExit(
            f"Error: PGN file not found: {pgn_path}\n"
            "Pass --pgn path/to/your_games.pgn or download games first with chess-coach-download."
        )
    if not sf_path.exists():
        raise SystemExit(
            f"Error: Stockfish binary not found at: {sf_path}\n"
            "Install Stockfish (e.g., `sudo apt install stockfish` or `brew install stockfish`) "
            "or pass --stockfish /path/to/stockfish."
        )

    username_lower = username.lower()
    games = load_recent_games(pgn_path, limit)
    if not games:
        raise SystemExit(f"Error: No valid chess games found in PGN file: {pgn_path}")
    print(f"Loaded {len(games)} recent games for analysis (depth={depth})...")

    phase_stats = {
        "opening": {"moves": 0, "total_cpl": 0, "mistakes": 0, "blunders": 0},
        "middlegame": {"moves": 0, "total_cpl": 0, "mistakes": 0, "blunders": 0},
        "endgame": {"moves": 0, "total_cpl": 0, "mistakes": 0, "blunders": 0},
    }
    color_stats = {
        "white": {"moves": 0, "total_cpl": 0, "blunders": 0},
        "black": {"moves": 0, "total_cpl": 0, "blunders": 0},
    }

    puzzles: list[dict] = []

    with chess.engine.SimpleEngine.popen_uci(str(sf_path)) as engine:
        engine.configure({"Threads": 2, "Hash": 64})
        search_limit = chess.engine.Limit(depth=depth)

        for g_idx, game in enumerate(games, start=1):
            white_name = game.headers.get("White", "").lower()
            black_name = game.headers.get("Black", "").lower()
            if white_name == username_lower:
                target_colors = {chess.WHITE}
            elif black_name == username_lower:
                target_colors = {chess.BLACK}
            elif username_lower == "player":
                # Generic PGN without --username specified: analyze both sides
                target_colors = {chess.WHITE, chess.BLACK}
            else:
                continue

            primary_color = next(iter(target_colors))
            color_key = "white" if primary_color == chess.WHITE else "black"
            raw_result = game.headers.get("Result", "")
            if len(target_colors) == 2:
                user_game_result = "unknown"
            elif raw_result == "1-0":
                user_game_result = "win" if primary_color == chess.WHITE else "loss"
            elif raw_result == "0-1":
                user_game_result = "loss" if primary_color == chess.WHITE else "win"
            elif raw_result == "1/2-1/2":
                user_game_result = "draw"
            else:
                user_game_result = "unknown"

            opponent = game.headers.get("Black" if primary_color == chess.WHITE else "White", "?")
            date_str = game.headers.get("Date", "?")
            eco = game.headers.get("ECO", "?")
            url = game.headers.get("Link", "")

            board = game.board()
            prev_info = engine.analyse(board, search_limit)
            game_puzzles: list[dict] = []

            for move in game.mainline_moves():
                turn = board.turn
                move_num = board.fullmove_number
                if max_move_num > 0 and move_num > max_move_num:
                    break
                fen_before = board.fen()

                if turn in target_colors:
                    turn_color_key = "white" if turn == chess.WHITE else "black"
                    best_move = prev_info.get("pv", [None])[0]
                    eval_before = score_to_cp(prev_info["score"], turn)
                    played_san = board.san(move)

                    board.push(move)
                    if board.is_checkmate():
                        eval_after = 10000
                        after_info = prev_info
                    elif board.is_game_over():
                        eval_after = 0
                        after_info = prev_info
                    else:
                        after_info = engine.analyse(board, search_limit)
                        eval_after = score_to_cp(after_info["score"], turn)

                    cpl = max(0, eval_before - eval_after)
                    phase = game_phase(move_num)

                    phase_stats[phase]["moves"] += 1
                    phase_stats[phase]["total_cpl"] += cpl
                    color_stats[turn_color_key]["moves"] += 1
                    color_stats[turn_color_key]["total_cpl"] += cpl

                    if 100 <= cpl < 200:
                        phase_stats[phase]["mistakes"] += 1
                    elif cpl >= 200:
                        phase_stats[phase]["blunders"] += 1
                        color_stats[turn_color_key]["blunders"] += 1

                    # Keep instructive puzzles: position wasn't already hopeless before blunder
                    if (
                        cpl >= 200
                        and eval_before >= -250
                        and best_move is not None
                        and best_move != move
                    ):
                        temp_board = chess.Board(fen_before)
                        best_san = temp_board.san(best_move)
                        best_pv_moves = prev_info.get("pv", [])[:6]
                        best_pv_san = temp_board.variation_san(best_pv_moves) if best_pv_moves else best_san

                        refutation_pv_moves = after_info.get("pv", [])[:6] if not board.is_game_over() else []
                        refutation_pv_san = (
                            board.variation_san(refutation_pv_moves) if refutation_pv_moves else ""
                        )

                        game_puzzles.append(
                            {
                                "id": len(puzzles) + len(game_puzzles) + 1,
                                "fen": fen_before,
                                "turn": color_key,
                                "move_number": move_num,
                                "phase": phase,
                                "played_uci": move.uci(),
                                "played_san": played_san,
                                "best_uci": best_move.uci(),
                                "best_san": best_san,
                                "best_pv_san": best_pv_san,
                                "refutation_pv_san": refutation_pv_san,
                                "eval_before_cp": eval_before,
                                "eval_after_cp": eval_after,
                                "cp_loss": cpl,
                                "date": date_str,
                                "opponent": opponent,
                                "eco": eco,
                                "game_result": user_game_result,
                                "url": url,
                            }
                        )

                    prev_info = after_info
                else:
                    board.push(move)
                    if not board.is_game_over():
                        prev_info = engine.analyse(board, search_limit)

            if per_game > 0 and game_puzzles:
                game_puzzles.sort(key=lambda p: p["cp_loss"], reverse=True)
                puzzles.extend(game_puzzles[:per_game])
            else:
                puzzles.extend(game_puzzles)

            if g_idx % 10 == 0 or g_idx == len(games):
                print(f"Analyzed {g_idx}/{len(games)} games | Puzzles found so far: {len(puzzles)}")

    # Sort puzzles by cp_loss descending and keep top `max_puzzles`
    puzzles.sort(key=lambda p: p["cp_loss"], reverse=True)
    top_puzzles = puzzles[:max_puzzles]
    for idx, p in enumerate(top_puzzles, start=1):
        p["id"] = idx

    report = {
        "games_analyzed": len(games),
        "depth": depth,
        "phase_stats": phase_stats,
        "color_stats": color_stats,
        "total_puzzles_found": len(puzzles),
        "puzzles": top_puzzles,
    }

    report_path = out_dir / "puzzles.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export PGN of blunder positions for external tools (Lichess/En Croissant/SCID)
    pgn_out = out_dir / "my_blunders.pgn"
    pgn_entries = []
    for p in top_puzzles:
        g = chess.pgn.Game()
        g.headers["Event"] = f"Blunder Practice #{p['id']} ({p['phase']})"
        g.headers["Date"] = p["date"]
        g.headers["White"] = username if p["turn"] == "white" else p["opponent"]
        g.headers["Black"] = p["opponent"] if p["turn"] == "white" else username
        g.headers["FEN"] = p["fen"]
        g.headers["SetUp"] = "1"
        g.headers["ECO"] = p["eco"]
        node = g.add_variation(chess.Move.from_uci(p["best_uci"]))
        node.comment = (
            f"Best: {p['best_san']}. In game you played {p['played_san']} "
            f"(lost {p['cp_loss']/100:.1f} pawns)."
        )
        pgn_entries.append(str(g))
    pgn_out.write_text("\n\n".join(pgn_entries) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    for phase, st in phase_stats.items():
        avg = st["total_cpl"] / st["moves"] if st["moves"] else 0
        print(
            f"{phase:11s}: {st['moves']:4d} moves | ACPL: {avg:5.1f} | "
            f"Mistakes: {st['mistakes']:3d} | Blunders: {st['blunders']:3d}"
        )
    for col, st in color_stats.items():
        avg = st["total_cpl"] / st["moves"] if st["moves"] else 0
        print(f"{col:11s}: {st['moves']:4d} moves | ACPL: {avg:5.1f} | Blunders: {st['blunders']:3d}")
    print(f"Saved {len(top_puzzles)} puzzles to {report_path} and {pgn_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Chess.com games with Stockfish.")
    parser.add_argument("--username", default="player")
    parser.add_argument("--pgn", type=Path, default=DEFAULT_PGN)
    parser.add_argument("--stockfish", type=Path, default=DEFAULT_SF)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    parser.add_argument("--limit", type=int, default=40, help="Number of recent games to analyze")
    parser.add_argument("--depth", type=int, default=10, help="Stockfish search depth per move")
    parser.add_argument("--max-puzzles", type=int, default=30, help="Max blunder puzzles to export")
    parser.add_argument("--max-move-num", type=int, default=0, help="Only analyze up to this fullmove number (0 = all)")
    parser.add_argument("--per-game", type=int, default=0, help="Max puzzles to keep per game (0 = unlimited)")
    args = parser.parse_args()
    analyze_games(
        args.username,
        args.pgn,
        args.stockfish,
        args.out,
        args.limit,
        args.depth,
        args.max_puzzles,
        args.max_move_num,
        args.per_game,
    )


if __name__ == "__main__":
    main()
