"""emokit 앱의 로컬 서버. 이 PC(127.0.0.1)에서만, 앱 창이 받은 토큰을 가진 요청만 받는다."""

from __future__ import annotations

import json
import secrets
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..review.server import ApiError, drop_body, index_page
from .core import MAX_UPLOAD, AppCore

MAX_JSON = 16 * 1024 * 1024


def _app_html(token: str) -> str:
    return resources.files("emokit.app").joinpath("index.html").read_text(encoding="utf-8").replace("__EMOKIT_TOKEN__", token)


class _Body:
    """요청 본문. 아직 읽지 않은 양을 기억한다."""

    def __init__(self, stream: Any, length: int):
        self.stream, self.left = stream, length

    def read(self, size: int) -> bytes:
        chunk = self.stream.read(size)
        self.left -= len(chunk)
        return chunk


def _icon() -> bytes:
    return resources.files("emokit.app").joinpath("emokit.ico").read_bytes()


def make_handler(core: AppCore, token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "emokit-app"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        # ── 응답 ──
        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Any) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").lower()
            port = self.server.server_address[1]
            return host in (f"127.0.0.1:{port}", f"localhost:{port}")

        def _token_ok(self, query: dict[str, list[str]], allow_query: bool = True) -> bool:
            given = self.headers.get("X-Emokit-Token") or ((query.get("t") or [""])[0] if allow_query else "")
            return secrets.compare_digest(given, token)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0 or length > MAX_JSON:
                self.close_connection = True
                raise ApiError(413, "요청이 너무 큽니다.")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ApiError(400, "요청 형식이 올바르지 않습니다.") from None
            if not isinstance(body, dict):
                raise ApiError(400, "요청 형식이 올바르지 않습니다.")
            return body

        def _fail(self, exc: Exception) -> None:
            if isinstance(exc, ApiError):
                self._json(exc.status, {"error": exc.message})
            else:
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        # ── GET ──
        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            path = url.path
            if not self._host_ok():
                return self._json(403, {"error": "허용되지 않은 접근입니다."})
            if path == "/favicon.ico":
                return self._send(200, _icon(), "image/x-icon", cache=True)
            if not self._token_ok(query):
                return self._json(403, {"error": "주소가 올바르지 않습니다. 바탕화면의 emokit 으로 다시 열어 주세요."})
            q = lambda key, default="": (query.get(key) or [default])[0]  # noqa: E731
            try:
                if path == "/":
                    return self._send(200, _app_html(token).encode("utf-8"), "text/html; charset=utf-8")
                if path in ("/review", "/review/"):
                    if path == "/review":
                        self.send_response(302)
                        self.send_header("Location", f"/review/?t={token}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return None
                    return self._send(200, index_page(token, app_mode=True).encode("utf-8"), "text/html; charset=utf-8")
                if path.startswith("/review/"):
                    session = core.ready()
                    review = session.review
                    assert review is not None
                    rest = path[len("/review"):]
                    if rest == "/api/state":
                        return self._json(200, review.snapshot())
                    if rest.startswith("/thumb/"):
                        p = review.thumb_path(rest[len("/thumb/"):], face=q("face") == "1")
                        return self._send(200, p.read_bytes(), "image/webp", cache=True)
                    if rest.startswith("/full/"):
                        p, ctype = review.full_path(rest[len("/full/"):])
                        return self._send(200, p.read_bytes(), ctype, cache=True)
                    raise ApiError(404, "없는 주소입니다.")
                if path.startswith("/api/preview-image/"):
                    p = core.preview_image(path.rsplit("/", 1)[-1])
                    return self._send(200, p.read_bytes(), "image/jpeg")
                routes = {
                    "/api/ping": lambda: core.ping(q("c")),
                    "/api/home": core.home,
                    "/api/status": core.status,
                    "/api/plan": lambda: core.plan(include_auto=q("include_auto") == "1"),
                    "/api/outputs": core.outputs,
                    "/api/labels": core.labels,
                    "/api/codes": core.codes,
                    "/api/settings": core.settings,
                    "/api/inbox": core.inbox_folders,
                    "/api/peropix": lambda: core.peropix(q("folder")),
                    "/api/job": lambda: core.job_view(int(q("since", "0") or 0)),
                }
                fn = routes.get(path)
                if fn is None:
                    raise ApiError(404, "없는 주소입니다.")
                return self._json(200, fn())
            except Exception as exc:
                self._fail(exc)

        # ── POST ──
        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            path = url.path
            # 창을 닫을 때 보내는 신호(sendBeacon)는 머리글을 붙일 수 없어 주소의 토큰을 받는다
            allow_query = path == "/api/bye"
            if not self._host_ok() or not self._token_ok(query, allow_query=allow_query):
                drop_body(self)
                return self._json(403, {"error": "허용되지 않은 접근입니다."})
            q = lambda key, default="": (query.get(key) or [default])[0]  # noqa: E731
            try:
                if path == "/api/inbox/upload":
                    length = int(self.headers.get("Content-Length") or 0)
                    upload = _Body(self.rfile, length)
                    try:
                        result = core.upload(q("name"), q("dir"), upload, length)
                    except ApiError:
                        drop_body(self, upload.left, limit=MAX_UPLOAD)
                        raise
                    return self._json(200, result)
                if path == "/api/labels/import":
                    length = int(self.headers.get("Content-Length") or 0)
                    if length <= 0 or length > MAX_JSON:
                        self.close_connection = True
                        raise ApiError(413, "파일이 비었거나 너무 큽니다.")
                    raw = self.rfile.read(length)
                    try:
                        text = raw.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        text = raw.decode("cp949", errors="replace")   # 엑셀이 ANSI 로 저장한 CSV
                    return self._json(200, core.import_labels_text(text))
                body = self._read_json()
                if path.startswith("/review/api/"):
                    return self._json(200, core.review_post(path[len("/review"):], body))
                if path == "/api/quit":
                    core.quit_requested.set()
                    return self._json(200, {"ok": True})
                routes = {
                    "/api/bye": lambda: core.bye(q("c")),
                    "/api/project/open": lambda: core.open_project(body.get("path", "")),
                    "/api/project/create": lambda: core.create_project(body.get("parent", ""), body.get("folder", ""), body.get("name", "")),
                    "/api/project/close": core.close_project,
                    "/api/project/forget": lambda: core.forget(body.get("path", "")),
                    "/api/pick_folder": lambda: core.pick_folder(body.get("initial")),
                    "/api/open": lambda: core.open_target(str(body.get("which", ""))),
                    "/api/job": lambda: core.start_job(body),
                    "/api/job/stop": core.stop_job,
                    "/api/peropix/open": lambda: core.open_peropix(body.get("path", ""), body.get("folder", "")),
                    "/api/peropix/slot_set": core.make_slot_set,
                    "/api/labels/rule": lambda: core.save_rule(body),
                    "/api/labels/remove_rule": lambda: core.remove_rule(body),
                    "/api/labels/meta": lambda: core.set_label_meta(body),
                    "/api/labels/order": lambda: core.set_label_order(body),
                    "/api/labels/hide_unused": core.hide_unused,
                    "/api/settings": lambda: core.save_settings(body),
                    "/api/settings/raw": lambda: core.save_raw_settings(body),
                    "/api/shortcuts": core.make_shortcuts,
                }
                fn = routes.get(path)
                if fn is None:
                    raise ApiError(404, "없는 주소입니다.")
                return self._json(200, fn())
            except Exception as exc:
                self._fail(exc)

    return Handler


class AppServer:
    def __init__(self, core: AppCore | None = None, port: int = 0):
        self.core = core or AppCore()
        self.token = secrets.token_urlsafe(18)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(self.core, self.token))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="emokit-app-http", daemon=True)

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?t={self.token}"

    def start(self) -> None:
        self.thread.start()

    def watch(self, idle_shutdown: bool = True, tick: float = 2.0) -> None:
        """창이 모두 닫히거나(작업이 없을 때) '끝내기'를 누를 때까지 기다린다."""
        last = time.monotonic()
        while True:
            time.sleep(tick)
            now = time.monotonic()
            if now - last > 30:          # PC 가 잠들었다 깨어남
                self.core.wake()
            last = now
            if self.core.quit_requested.is_set() and not self.core.jobs.busy:
                return
            if idle_shutdown and self.core.should_exit(now):
                return

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
