#!/usr/bin/env python3
"""Host-side helpers for local-agent-vm: private Unix-socket LLM proxy and chat-history sanitizer.

Subcommands:
  proxy --socket PATH --upstream URL [--max-body-bytes N] [--max-req-per-min N]
  sanitize-history --out PATH [--max-bytes N]
"""
import argparse
import collections
import http.client
import http.server
import json
import os
import re
import signal
import socketserver
import ssl
import sys
import threading
import time
import urllib.parse

# ---------- 1. Private Unix-socket LLM proxy ----------
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "authorization",
    "content-length",
}


class _RateLimiter:
    def __init__(self, max_per_min: int):
        self.max_per_min = max(1, int(max_per_min))
        self._hits: collections.deque[float] = collections.deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            while self._hits and self._hits[0] < cutoff:
                self._hits.popleft()
            if len(self._hits) >= self.max_per_min:
                return False
            self._hits.append(now)
            return True


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def build_proxy_handler(
    upstream_url: str,
    api_key: str,
    max_body_bytes: int = 4 * 1024 * 1024,
    max_req_per_min: int = 60,
    timeout_s: float = 300.0,
):
    parsed = urllib.parse.urlparse(upstream_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid upstream URL: {upstream_url}")
    scheme = parsed.scheme
    host = parsed.hostname
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = (parsed.path or "/v1").rstrip("/")
    if not base_path.startswith("/"):
        base_path = "/" + base_path
    root_prefix = base_path[:-3] if base_path.endswith("/v1") else base_path
    allowed = {
        ("POST", f"{base_path}/chat/completions"): f"{base_path}/chat/completions",
        ("GET", f"{base_path}/models"): f"{base_path}/models",
        ("GET", f"{root_prefix}/props"): f"{root_prefix}/props",
        ("GET", "/props"): f"{root_prefix}/props",
        ("POST", "/v1/chat/completions"): f"{base_path}/chat/completions",
        ("GET", "/v1/models"): f"{base_path}/models",
    }
    limiter = _RateLimiter(max_req_per_min)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, fmt: str, *args) -> None:
            pass

        def _send_simple(self, code: int, msg: str) -> None:
            body = (msg + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _handle(self) -> None:
            if not limiter.allow():
                self._send_simple(429, "Rate limit exceeded")
                return
            req_path = urllib.parse.urlsplit(self.path).path
            target_path = allowed.get((self.command, req_path))
            if not target_path:
                self._send_simple(403, f"Blocked by local-agent proxy: {self.command} {req_path}")
                return

            body = b""
            if self.command == "POST":
                raw_len = self.headers.get("Content-Length")
                if raw_len is None:
                    self._send_simple(411, "Content-Length required")
                    return
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_simple(400, "Invalid Content-Length")
                    return
                if length < 0 or length > max_body_bytes:
                    self._send_simple(413, f"Request body exceeds limit ({max_body_bytes} bytes)")
                    return
                body = self.rfile.read(length) if length > 0 else b""

            fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
            fwd_headers["Host"] = f"{host}:{port}" if port not in (80, 443) else host
            fwd_headers["Connection"] = "close"
            if api_key:
                fwd_headers["Authorization"] = f"Bearer {api_key}"
            if self.command == "POST":
                fwd_headers["Content-Length"] = str(len(body))

            conn = None
            try:
                if scheme == "https":
                    conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=ssl.create_default_context())
                else:
                    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
                conn.request(self.command, target_path, body=body if self.command == "POST" else None, headers=fwd_headers)
                resp = conn.getresponse()

                self.send_response(resp.status, resp.reason)
                for hk, hv in resp.getheaders():
                    if hk.lower() in _HOP_BY_HOP or hk.lower() == "location":
                        continue
                    self.send_header(hk, hv)
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (ssl.SSLError, OSError, http.client.HTTPException) as e:
                try:
                    self._send_simple(502, f"Upstream error: {e}")
                except OSError:
                    pass
            finally:
                self.close_connection = True
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def do_PUT(self) -> None:
            self._send_simple(403, "Method not allowed")

        def do_DELETE(self) -> None:
            self._send_simple(403, "Method not allowed")

        def do_HEAD(self) -> None:
            self._send_simple(403, "Method not allowed")

    return Handler


def _run_proxy(args: argparse.Namespace) -> None:
    api_key = os.environ.get("LOCAL_AGENT_API_KEY", "")
    sock_path = args.socket
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    handler = build_proxy_handler(
        args.upstream,
        api_key=api_key,
        max_body_bytes=args.max_body_bytes,
        max_req_per_min=args.max_req_per_min,
    )
    server = _UnixHTTPServer(sock_path, handler)
    os.chmod(sock_path, 0o600)

    def _shutdown(signum, frame) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass


# ---------- 2. Untrusted VM chat-history sanitizer ----------
_CTRL_RX = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])"
    r"|\x9d[^\x07\x9c]*(?:\x07|\x9c|\x1b\\)"
    r"|\x9b[0-?]*[ -/]*[@-~]"
    r"|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
_ALLOWED_ROLES = {"user", "assistant", "tool"}


def _clean_str(value, limit: int = 32_000) -> str:
    return _CTRL_RX.sub("", str(value))[:limit]


def _sanitize_tool_calls(raw_tcs, max_calls: int = 16) -> list[dict]:
    if not isinstance(raw_tcs, list):
        return []
    out: list[dict] = []
    for tc in raw_tcs[:max_calls]:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        name = _clean_str(fn.get("name") or "", 128).strip()
        if not name:
            continue
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args or {}, ensure_ascii=False)
        out.append({
            "id": _clean_str(tc.get("id") or "", 128),
            "type": "function",
            "function": {"name": name, "arguments": _clean_str(args, 16_000)},
        })
    return out


def sanitize_session_bytes(raw: bytes, max_bytes: int = 2 * 1024 * 1024, max_messages: int = 500) -> list[dict]:
    """Validate and rebuild a VM session JSONL strictly as untrusted data records."""
    if len(raw) > max_bytes:
        raw = raw[:max_bytes]
    records: list[dict] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if len(records) >= max_messages:
            break
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        msg = rec.get("message")
        if not isinstance(msg, dict) or msg.get("role") not in _ALLOWED_ROLES:
            continue
        role = msg["role"]
        content = msg.get("content")
        clean_msg: dict = {"role": role, "content": None if content is None else _clean_str(content)}
        if role == "assistant" and msg.get("tool_calls"):
            tcs = _sanitize_tool_calls(msg["tool_calls"])
            if tcs:
                clean_msg["tool_calls"] = tcs
        if role == "tool":
            cid = msg.get("tool_call_id")
            if not cid:
                continue
            clean_msg["tool_call_id"] = _clean_str(cid, 128)
        out_rec: dict = {"message": clean_msg, "meta": {"source": "vm_untrusted"}}
        ts = _clean_str(rec.get("ts") or "", 64)
        if ts:
            out_rec["ts"] = ts
        records.append(out_rec)
    return records


def save_sanitized_history(raw: bytes, out_path: str, max_bytes: int = 2 * 1024 * 1024) -> int:
    records = sanitize_session_bytes(raw, max_bytes=max_bytes)
    if not records:
        return 0
    parent = os.path.dirname(out_path) or "."
    os.makedirs(parent, exist_ok=True)
    os.chmod(parent, 0o700)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, out_path)
    return len(records)


def _run_sanitize(args: argparse.Namespace) -> None:
    raw = sys.stdin.buffer.read(args.max_bytes + 1)
    if len(raw) > args.max_bytes:
        print(f"Error: session log exceeds max size ({args.max_bytes} bytes).", file=sys.stderr)
        sys.exit(2)
    print(save_sanitized_history(raw, args.out, max_bytes=args.max_bytes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Host-side helpers for local-agent-vm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_px = sub.add_parser("proxy", help="Run private Unix-socket HTTP(S) LLM proxy")
    p_px.add_argument("--socket", required=True)
    p_px.add_argument("--upstream", required=True)
    p_px.add_argument("--max-body-bytes", type=int, default=4 * 1024 * 1024)
    p_px.add_argument("--max-req-per-min", type=int, default=60)

    p_sh = sub.add_parser("sanitize-history", help="Sanitize VM session JSONL from stdin")
    p_sh.add_argument("--out", required=True)
    p_sh.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)

    args = parser.parse_args()
    if args.cmd == "proxy":
        _run_proxy(args)
    else:
        _run_sanitize(args)


if __name__ == "__main__":
    main()
