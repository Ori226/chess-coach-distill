"""HTTP security regression tests for serve_trainer.py and XSS/URL sanitization in build_trainer.py."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from chess_coach import serve_trainer
from chess_coach.build_trainer import HTML_TEMPLATE


def _start_test_server(root: Path):
    class _IsolatedHandler(serve_trainer.TrainerHandler):
        base_dir = root

        def log_message(self, format, *args):  # noqa: A002
            pass

    server = serve_trainer.http.server.ThreadingHTTPServer(("127.0.0.1", 0), _IsolatedHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, server.server_address[1]


def _raw_request(port: int, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def test_get_and_head_block_sensitive_encoded_and_traversal_paths(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=synthetic-secret\n", encoding="utf-8")
    (tmp_path / "secret.pgn").write_text("1. e4 e5 *\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (tmp_path / "trainer.html").write_text("<html><body>Trainer OK</body></html>", encoding="utf-8")

    server, port = _start_test_server(tmp_path)
    try:
        # Allowed endpoints work for both GET and HEAD
        for path in ["/", "/index.html", "/trainer.html", "/api/local/status", "/api/dataset/stats"]:
            g_st, _, _ = _raw_request(port, "GET", path)
            h_st, _, h_body = _raw_request(port, "HEAD", path)
            assert g_st == 200 and h_st == 200
            assert h_body == b""

        # Dotfiles, URL-encoded dotfiles, traversal, and backslashes blocked identically on GET & HEAD
        blocked_paths = [
            ("/.env", 403),
            ("/%2eenv", 403),
            ("/%2e%2e/.env", 403),
            ("/../../etc/passwd", 403),
            ("/trainer.html%00.txt", 400),
            ("/foo\\bar", 400),
            ("/secret.pgn", 404),
            ("/pyproject.toml", 404),
        ]
        for path, expected_status in blocked_paths:
            g_st, _, g_body = _raw_request(port, "GET", path)
            h_st, _, _ = _raw_request(port, "HEAD", path)
            assert g_st == expected_status, f"GET {path} returned {g_st}, expected {expected_status}"
            assert h_st == expected_status, f"HEAD {path} returned {h_st}, expected {expected_status}"
            assert b"synthetic-secret" not in g_body
    finally:
        server.shutdown()
        server.server_close()


def test_symlink_escape_is_blocked(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "outside_secret.txt"
    secret.write_text("OUTSIDE_SECRET", encoding="utf-8")

    serve_root = tmp_path / "serve_root"
    serve_root.mkdir()
    (serve_root / "trainer.html").symlink_to(secret)

    server, port = _start_test_server(serve_root)
    try:
        g_st, _, g_body = _raw_request(port, "GET", "/trainer.html")
        h_st, _, _ = _raw_request(port, "HEAD", "/trainer.html")
        assert g_st == 403 and h_st == 403
        assert b"OUTSIDE_SECRET" not in g_body
    finally:
        server.shutdown()
        server.server_close()


def test_post_validation_oversized_and_cross_origin_blocked(tmp_path: Path) -> None:
    (tmp_path / "trainer.html").write_text("<html></html>", encoding="utf-8")
    server, port = _start_test_server(tmp_path)
    try:
        # Cross-origin POST blocked before touching any backend
        st, _, data = _raw_request(
            port,
            "POST",
            "/api/openrouter/chat",
            body=b'{"messages":[{"role":"user","content":"hi"}]}',
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": "https://evil.example",
                "Content-Type": "application/json",
            },
        )
        assert st == 403
        assert b"Cross-origin" in data

        # Malformed JSON -> 400
        st, _, _ = _raw_request(
            port,
            "POST",
            "/api/local/chat",
            body=b"{not-json",
            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
        )
        assert st == 400

        # Non-object JSON -> 400
        st, _, _ = _raw_request(
            port,
            "POST",
            "/api/local/chat",
            body=b"[1, 2, 3]",
            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
        )
        assert st == 400

        # Oversized Content-Length -> 413
        st, _, _ = _raw_request(
            port,
            "POST",
            "/api/local/chat",
            body=b"{}",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Content-Length": "2000000",
            },
        )
        assert st == 413
    finally:
        server.shutdown()
        server.server_close()


def test_mocked_openrouter_backend_works_and_does_not_leak_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "trainer.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(serve_trainer, "DATASET_FILE", tmp_path / "dataset" / "collected.jsonl")
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-openrouter-key-12345")

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "Mocked coach advice."}}]}).encode("utf-8")

    server, port = _start_test_server(tmp_path)
    try:
        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            st, _, data = _raw_request(
                port,
                "POST",
                "/api/openrouter/chat",
                body=json.dumps(
                    {
                        "model": "deepseek/deepseek-v4.1-flash-1214",
                        "system": "Coach",
                        "messages": [{"role": "user", "content": "Why was Nf6 bad?"}],
                        "puzzle_meta": {},
                    }
                ).encode("utf-8"),
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
            )
        assert st == 200
        payload = json.loads(data.decode("utf-8"))
        assert payload["reply"] == "Mocked coach advice."
        assert b"synthetic-openrouter-key-12345" not in data
    finally:
        server.shutdown()
        server.server_close()


def test_trainer_html_escapes_untrusted_pgn_and_blocks_javascript_urls() -> None:
    assert "escapeHtml(p.opponent" in HTML_TEMPLATE
    assert "escapeHtml(p.best_san)" in HTML_TEMPLATE
    assert "escapeHtml(p.played_san)" in HTML_TEMPLATE
    assert "/^https?:\\/\\//i.test(p.url)" in HTML_TEMPLATE
