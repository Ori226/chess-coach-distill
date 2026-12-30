#!/usr/bin/env python3
"""Serve trainer.html, proxy Ollama/Gemini, and log Q&A examples to dataset/collected_examples.jsonl."""

from __future__ import annotations

import datetime as dt
import http.server
import json
import os
import socket
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from chess_coach.board_tools import build_live_tool_context

BASE_DIR = Path.cwd()
ENV_FILE = Path.cwd() / ".env"
DATASET_FILE = BASE_DIR / "dataset" / "collected_examples.jsonl"
OLLAMA_BASE = "http://127.0.0.1:11434"
PORT = 8765
ALLOWED_STATIC_FILES = {
    "/": "trainer.html",
    "/index.html": "trainer.html",
    "/trainer.html": "trainer.html",
}
ALLOWED_GEMINI_MODEL_RE = __import__("re").compile(r"^[A-Za-z0-9._:-]+$")
LOCAL_BASE_MODEL = "Qwen/Qwen3.5-2B"
LOCAL_LORA_CANDIDATES = [
    BASE_DIR / "chess_qwen35_2b_en_tools_v2_lora",
    BASE_DIR / "chess_qwen35_2b_en_tools_lora",
]
_LOCAL_LOCK = threading.Lock()
_LOCAL_STATE: dict = {"model": None, "tokenizer": None, "lora_path": None}


def _find_local_lora() -> Path | None:
    for cand in LOCAL_LORA_CANDIDATES:
        if cand.exists() and (cand / "adapter_config.json").exists():
            return cand
    return None


def _get_local_model():
    with _LOCAL_LOCK:
        if _LOCAL_STATE["model"] is not None:
            return _LOCAL_STATE["model"], _LOCAL_STATE["tokenizer"], _LOCAL_STATE["lora_path"]
        lora_dir = _find_local_lora()
        if lora_dir is None:
            raise FileNotFoundError("No local LoRA adapter found yet.")
        import torch
        from peft import PeftModel
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Qwen3_5ForConditionalGeneration,
        )

        tok = AutoTokenizer.from_pretrained(LOCAL_BASE_MODEL)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        cfg = AutoConfig.from_pretrained(LOCAL_BASE_MODEL)
        arch = (getattr(cfg, "architectures", None) or [""])[0]
        cls = Qwen3_5ForConditionalGeneration if "Qwen3_5" in arch else AutoModelForCausalLM
        model = cls.from_pretrained(LOCAL_BASE_MODEL, quantization_config=bnb_cfg, device_map="auto")
        model = PeftModel.from_pretrained(model, str(lora_dir))
        model.eval()
        _LOCAL_STATE["model"] = model
        _LOCAL_STATE["tokenizer"] = tok
        _LOCAL_STATE["lora_path"] = str(lora_dir.name)
        return model, tok, _LOCAL_STATE["lora_path"]


def load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


ENV_VARS = load_env_file(ENV_FILE)


def get_gemini_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or ENV_VARS.get("GEMINI_API_KEY", "")


def get_openrouter_key() -> str:
    return (
        os.environ.get("OPEN_ROUTER_CHESS")
        or os.environ.get("OPENROUTER_API_KEY")
        or ENV_VARS.get("OPEN_ROUTER_CHESS")
        or ENV_VARS.get("OPENROUTER_API_KEY", "")
    )


def log_example(record: dict) -> None:
    DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
    record["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    with DATASET_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class TrainerHandler(http.server.BaseHTTPRequestHandler):
    base_dir: Path = BASE_DIR

    def _send_json(self, status: int, payload: dict | bytes) -> None:
        raw = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def _is_same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        parsed_origin = urllib.parse.urlsplit(origin)
        origin_host = (parsed_origin.hostname or "").lower()
        host_header = (self.headers.get("Host") or "").split(":", 1)[0].lower()
        if not origin_host:
            return False
        local_aliases = {"127.0.0.1", "localhost", "::1"}
        if origin_host in local_aliases and host_header in local_aliases:
            return True
        return origin_host == host_header

    def _handle_read(self, send_body: bool) -> None:
        raw_path = urllib.parse.urlsplit(self.path).path
        decoded_path = urllib.parse.unquote(raw_path)

        # Reject NUL bytes, backslashes, traversal, or dotfiles anywhere in path
        if "\x00" in decoded_path or "\\" in decoded_path:
            self.send_error(400, "Bad Request")
            return
        parts = [p for p in decoded_path.split("/") if p]
        if any(p.startswith(".") or p == ".." for p in parts):
            self.send_error(403, "Forbidden")
            return

        if decoded_path == "/api/dataset/stats":
            count = 0
            if DATASET_FILE.exists():
                count = sum(1 for _ in DATASET_FILE.open(encoding="utf-8"))
            raw = json.dumps({"collected_examples": count}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if send_body:
                self.wfile.write(raw)
            return

        if decoded_path == "/api/local/status":
            lora_dir = _find_local_lora()
            raw = json.dumps(
                {
                    "available": lora_dir is not None,
                    "loaded": _LOCAL_STATE["model"] is not None,
                    "adapter": lora_dir.name if lora_dir else None,
                    "base_model": LOCAL_BASE_MODEL,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if send_body:
                self.wfile.write(raw)
            return

        rel_target = ALLOWED_STATIC_FILES.get(decoded_path)
        if not rel_target:
            self.send_error(404, "Not Found")
            return

        root_resolved = self.base_dir.resolve()
        candidate = self.base_dir / rel_target
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root_resolved):
            self.send_error(403, "Forbidden")
            return
        if not resolved.is_file():
            self.send_error(404, "Not Found")
            return

        data = resolved.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if send_body:
            self.wfile.write(data)

    def do_GET(self):
        self._handle_read(send_body=True)

    def do_HEAD(self):
        self._handle_read(send_body=False)

    def do_POST(self):
        if not self._is_same_origin():
            self._send_json(403, {"error": "Cross-origin POST requests are forbidden"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return
        if length < 0 or length > 1_048_576:
            self._send_json(413, {"error": "Request body too large"})
            return
        body = self.rfile.read(length)
        try:
            parsed_body = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON payload"})
            return
        if not isinstance(parsed_body, dict):
            self._send_json(400, {"error": "JSON payload must be an object"})
            return

        if self.path == "/api/local/chat":
            try:
                import torch

                payload = json.loads(body.decode("utf-8"))
                system_text = payload.get("system", "")
                messages = payload.get("messages", [])
                puzzle_meta = payload.get("puzzle_meta", {})
                last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                seed_text = " ".join(
                    x for x in [puzzle_meta.get("played_san", ""), puzzle_meta.get("best_san", ""), last_user] if x
                )
                tool_ctx = build_live_tool_context(puzzle_meta.get("fen", ""), seed_text)
                if tool_ctx:
                    system_text = f"{system_text}\n\n{tool_ctx}"

                model, tok, adapter_name = _get_local_model()
                chat_msgs = [{"role": "system", "content": system_text}, *messages]
                try:
                    prompt = tok.apply_chat_template(
                        chat_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    prompt = tok.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)
                inputs = tok(prompt, return_tensors="pt").to(model.device)
                with _LOCAL_LOCK, torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=200,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                gen_ids = out[0][inputs["input_ids"].shape[1] :]
                reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
                self._send_json(200, {"reply": reply, "adapter": adapter_name, "tools_used": bool(tool_ctx)})
            except Exception:
                self._send_json(502, {"error": "Upstream Gemini request failed"})
            return

        if self.path == "/api/ollama/chat":
            try:
                payload = json.loads(body.decode("utf-8"))
                msgs = payload.get("messages", [])
                fen = ""
                for m in msgs:
                    if m.get("role") == "system":
                        for line in m.get("content", "").splitlines():
                            if "FEN" in line and ":" in line:
                                fen = line.split(":", 1)[1].strip()
                                break
                last_user = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
                tool_ctx = build_live_tool_context(fen, last_user)
                if tool_ctx and msgs and msgs[0].get("role") == "system":
                    msgs[0]["content"] = f"{msgs[0]['content']}\n\n{tool_ctx}"
                body = json.dumps(payload).encode("utf-8")
            except Exception:
                pass
            req = urllib.request.Request(
                f"{OLLAMA_BASE}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    self._send_json(resp.status, resp.read())
            except Exception:
                self._send_json(502, {"error": "Upstream Gemini request failed"})
            return

        if self.path == "/api/openrouter/chat":
            api_key = get_openrouter_key()
            if not api_key:
                self._send_json(500, {"error": "OPEN_ROUTER_CHESS not found in .env"})
                return
            try:
                payload = json.loads(body.decode("utf-8"))
                model = payload.get("model", "deepseek/deepseek-v4.1-flash-1214")
                system_text = payload.get("system", "")
                messages = payload.get("messages", [])
                puzzle_meta = payload.get("puzzle_meta", {})
                last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                tool_ctx = build_live_tool_context(puzzle_meta.get("fen", ""), last_user)
                if tool_ctx:
                    system_text = f"{system_text}\n\n{tool_ctx}"

                or_body = json.dumps(
                    {
                        "model": model,
                        "messages": [{"role": "system", "content": system_text}, *messages],
                        "temperature": 0.3,
                        "max_tokens": 500,
                        "reasoning": {"effort": "none"},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=or_body,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                msg = resp_data.get("choices", [{}])[0].get("message", {}) or {}
                reply = (msg.get("content") or msg.get("reasoning") or "").strip()
                if reply:
                    log_example(
                        {
                            "teacher_model": model,
                            "puzzle_meta": puzzle_meta,
                            "system": system_text,
                            "messages": messages,
                            "assistant_reply": reply,
                        }
                    )
                self._send_json(200, {"reply": reply})
            except urllib.error.HTTPError as err:
                err_body = err.read().decode("utf-8", errors="replace")
                self._send_json(err.code, {"error": err_body})
            except Exception:
                self._send_json(502, {"error": "Upstream Gemini request failed"})
            return

        if self.path == "/api/gemini/chat":
            api_key = get_gemini_key()
            if not api_key:
                self._send_json(500, {"error": "GEMINI_API_KEY not found in .env"})
                return
            try:
                payload = parsed_body
                model = payload.get("model", "gemini-3.5-flash-lite")
                if not isinstance(model, str) or not ALLOWED_GEMINI_MODEL_RE.match(model):
                    self._send_json(400, {"error": "Invalid model identifier"})
                    return
                system_text = payload.get("system", "")
                contents = payload.get("contents", [])
                puzzle_meta = payload.get("puzzle_meta", {})
                last_user = ""
                for c in reversed(contents):
                    if c.get("role") == "user":
                        last_user = (c.get("parts") or [{}])[0].get("text", "")
                        break
                tool_ctx = build_live_tool_context(puzzle_meta.get("fen", ""), last_user)
                if tool_ctx:
                    system_text = f"{system_text}\n\n{tool_ctx}"

                gemini_req_body = json.dumps(
                    {
                        "systemInstruction": {"parts": [{"text": system_text}]},
                        "contents": contents,
                    }
                ).encode("utf-8")

                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
                )
                req = urllib.request.Request(
                    url,
                    data=gemini_req_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))

                reply = (
                    resp_data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
                if reply:
                    log_example(
                        {
                            "teacher_model": model,
                            "puzzle_meta": puzzle_meta,
                            "system": system_text,
                            "messages": contents,
                            "assistant_reply": reply,
                        }
                    )
                self._send_json(200, {"reply": reply})
            except urllib.error.HTTPError as err:
                err_body = err.read().decode("utf-8", errors="replace")
                self._send_json(err.code, {"error": err_body})
            except Exception:
                self._send_json(502, {"error": "Upstream Gemini request failed"})
            return

        self.send_error(404)


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def get_tailscale_ip() -> str | None:
    try:
        out = subprocess.check_output(["tailscale", "ip", "-4"], text=True, timeout=3).strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Serve trainer.html with local/cloud AI coach endpoints.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; pass 0.0.0.0 for LAN/mobile)")
    parser.add_argument("--port", type=int, default=PORT, help=f"HTTP port (default: {PORT})")
    args = parser.parse_args()

    server = http.server.ThreadingHTTPServer((args.host, args.port), TrainerHandler)
    has_key = bool(get_gemini_key())
    print(f"Serving trainer on {args.host}:{args.port} (GEMINI_API_KEY loaded: {has_key}):")
    print(f"  Local:     http://127.0.0.1:{args.port}/")
    if args.host == "0.0.0.0":
        lan_ip = get_lan_ip()
        ts_ip = get_tailscale_ip()
        print(f"  LAN:       http://{lan_ip}:{args.port}/")
        if ts_ip:
            print(f"  Tailscale: http://{ts_ip}:{args.port}/")
        print("  Warning:   LAN binding exposes the server without authentication on your local network.")
    print(f"  Dataset:   {DATASET_FILE}")
    server.serve_forever()


if __name__ == "__main__":
    main()
