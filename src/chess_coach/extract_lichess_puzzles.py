#!/usr/bin/env python3
"""Extract diverse opening/middlegame blunder puzzles from public Lichess PGNs (both sides)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from chess_coach.analyze_mistakes import game_phase, score_to_cp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3500)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--max-move-num", type=int, default=14)
    parser.add_argument("--max-puzzles", type=int, default=2000)
    parser.add_argument("--start-id", type=int, default=100001)
    args = parser.parse_args()

    puzzles: list[dict] = []
    seen_fens: set[str] = set()
    games_read = 0

    with chess.engine.SimpleEngine.popen_uci(str(args.stockfish)) as engine, args.pgn.open(encoding="utf-8", errors="replace") as f:
        engine.configure({"Threads": 4, "Hash": 128})
        search_limit = chess.engine.Limit(depth=args.depth)

        while games_read < args.limit and len(puzzles) < args.max_puzzles:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            games_read += 1
            try:
                w_elo = int(game.headers.get("WhiteElo", "0"))
                b_elo = int(game.headers.get("BlackElo", "0"))
            except ValueError:
                continue
            if not (1100 <= w_elo <= 1800 and 1100 <= b_elo <= 1800):
                continue

            board = game.board()
            prev_info = engine.analyse(board, search_limit)
            best_for_game: dict | None = None

            for move in game.mainline_moves():
                if board.fullmove_number > args.max_move_num:
                    break
                turn = board.turn
                move_num = board.fullmove_number
                fen_before = board.fen()

                if prev_info.get("pv"):
                    best_move = prev_info["pv"][0]
                    best_pv_san = board.variation_san(prev_info["pv"][:5])
                else:
                    best_move = move
                    best_pv_san = board.san(move)

                eval_before = score_to_cp(prev_info["score"], turn)
                played_san = board.san(move)
                best_san = board.san(best_move)

                board.push(move)
                if board.is_checkmate():
                    break
                if board.is_game_over():
                    break

                after_info = engine.analyse(board, search_limit)
                eval_after = score_to_cp(after_info["score"], turn)
                cpl = max(0, eval_before - eval_after)

                if cpl >= 250 and move != best_move and fen_before not in seen_fens:
                    ref_pv = board.variation_san(after_info["pv"][:5]) if after_info.get("pv") else ""
                    cand = {
                        "id": 0,
                        "fen": fen_before,
                        "turn": "white" if turn == chess.WHITE else "black",
                        "move_number": move_num,
                        "phase": game_phase(move_num),
                        "played_san": played_san,
                        "played_uci": move.uci(),
                        "best_san": best_san,
                        "best_uci": best_move.uci(),
                        "best_pv_san": best_pv_san,
                        "refutation_pv_san": ref_pv,
                        "eval_before_cp": eval_before,
                        "eval_after_cp": eval_after,
                        "cp_loss": cpl,
                        "date": game.headers.get("UTCDate", "?"),
                        "opponent": "Opponent",
                        "eco": game.headers.get("ECO", "?"),
                        "game_result": "unknown",
                        "url": "",
                    }
                    if best_for_game is None or cand["cp_loss"] > best_for_game["cp_loss"]:
                        best_for_game = cand
                prev_info = after_info

            if best_for_game is not None:
                seen_fens.add(best_for_game["fen"])
                puzzles.append(best_for_game)
            if games_read % 100 == 0:
                print(f"Lichess scanned {games_read} games | puzzles={len(puzzles)}")

    for i, p in enumerate(puzzles, start=args.start_id):
        p["id"] = i
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"puzzles": puzzles}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(puzzles)} Lichess puzzles to {args.out}")


if __name__ == "__main__":
    main()
