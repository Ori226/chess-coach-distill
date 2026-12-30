#!/usr/bin/env python3
"""Download all Chess.com game history for a user into JSON, PGN, and CSV."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "chess-history-downloader/1.0 (local analysis)"
API_BASE = "https://api.chess.com/pub/player"

WIN_RESULTS = {"win"}
DRAW_RESULTS = {
    "agreed",
    "repetition",
    "stalemate",
    "insufficient",
    "50move",
    "timevsinsufficient",
}


def fetch_json(url: str, retries: int = 4) -> dict:
    """Fetch JSON from Chess.com PubAPI with retry/backoff for rate limits."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = 2 ** (attempt + 1)
                time.sleep(wait)
                continue
            raise
        except urllib.error.URLError:
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def classify_result(raw_result: str) -> str:
    """Normalize Chess.com player result into win / draw / loss."""
    if raw_result in WIN_RESULTS:
        return "win"
    if raw_result in DRAW_RESULTS:
        return "draw"
    return "loss"


def extract_game_row(game: dict, username_lower: str) -> dict:
    """Extract a flat summary row for CSV export."""
    white = game.get("white", {})
    black = game.get("black", {})
    is_white = white.get("username", "").lower() == username_lower
    user_side = white if is_white else black
    opp_side = black if is_white else white

    end_ts = game.get("end_time")
    end_dt = (
        dt.datetime.fromtimestamp(end_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        if end_ts
        else ""
    )
    raw_res = user_side.get("result", "")

    return {
        "end_time_utc": end_dt,
        "url": game.get("url", ""),
        "time_class": game.get("time_class", ""),
        "time_control": game.get("time_control", ""),
        "rated": game.get("rated", ""),
        "rules": game.get("rules", ""),
        "user_color": "white" if is_white else "black",
        "user_rating": user_side.get("rating", ""),
        "opponent": opp_side.get("username", ""),
        "opponent_rating": opp_side.get("rating", ""),
        "outcome": classify_result(raw_res),
        "result_detail": raw_res,
        "eco": game.get("eco", ""),
    }


def download_history(username: str, out_dir: Path) -> None:
    """Download all monthly archives and export combined PGN and CSV."""
    username_lower = username.lower()
    json_dir = out_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)

    archives_url = f"{API_BASE}/{username_lower}/games/archives"
    archives = fetch_json(archives_url).get("archives", [])
    print(f"Found {len(archives)} monthly archives for '{username}'.")

    all_games: list[dict] = []
    for idx, url in enumerate(archives, start=1):
        parts = url.rstrip("/").split("/")
        year, month = parts[-2], parts[-1]
        month_file = json_dir / f"{year}-{month}.json"

        # Always refresh the latest month; reuse cached files for older months.
        if month_file.exists() and idx < len(archives):
            data = json.loads(month_file.read_text(encoding="utf-8"))
        else:
            data = fetch_json(url)
            month_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            time.sleep(0.1)

        games = data.get("games", [])
        all_games.extend(games)
        print(f"[{idx}/{len(archives)}] {year}-{month}: {len(games)} games")

    all_games.sort(key=lambda g: g.get("end_time", 0))

    pgn_path = out_dir / "all_games.pgn"
    pgn_chunks = [g["pgn"].strip() for g in all_games if g.get("pgn")]
    pgn_path.write_text("\n\n".join(pgn_chunks) + ("\n" if pgn_chunks else ""), encoding="utf-8")

    csv_path = out_dir / "games_summary.csv"
    fieldnames = [
        "end_time_utc",
        "url",
        "time_class",
        "time_control",
        "rated",
        "rules",
        "user_color",
        "user_rating",
        "opponent",
        "opponent_rating",
        "outcome",
        "result_detail",
        "eco",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for game in all_games:
            writer.writerow(extract_game_row(game, username_lower))

    print(f"\nDone! Total games: {len(all_games)}")
    print(f"PGN saved to: {pgn_path}")
    print(f"CSV saved to: {csv_path}")
    print(f"Monthly JSONs saved in: {json_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Chess.com game history.")
    parser.add_argument("username", nargs="?", default="player", help="Chess.com username")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory (defaults to script directory)",
    )
    args = parser.parse_args()
    download_history(args.username, args.out)


if __name__ == "__main__":
    main()
