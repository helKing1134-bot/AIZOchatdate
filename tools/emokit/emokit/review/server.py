"""검수 화면용 로컬 서버. 이 PC(127.0.0.1)에서만 접속할 수 있다."""

from __future__ import annotations

import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from PIL import Image

from ..classify import PromptContext, all_labels, needs_review, relabel, visible_labels
from ..config import Config
from ..naming import normalize_label, sanitize_component
from ..scan import source_path
from ..state import (
    STATUS_AUTO, STATUS_CONFIRMED, STATUS_EXCLUDED, STATUS_NEW, Item, State,
)
from ..tagger import face_crop_box, open_first_frame

THUMB_SIDE = 360
FACE_THUMB_SCALE = 1.9   # 얼굴 썸네일은 판별 때(1.5배)보다 조금 넓게 잘라 맥락을 보여 준다
MAX_BODY = 4 * 1024 * 1024
CONTENT_TYPES = {
    "png": "image/png", "jpg": "image/jpeg", "webp": "image/webp",
    "gif": "image/gif", "bmp": "image/bmp",
}


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class ReviewApp:
    """HTTP 와 무관한 검수 동작. 테스트에서는 이 클래스를 직접 부른다."""

    def __init__(self, cfg: Config, state: State):
        self.cfg = cfg
        self.state = state
        self.lock = threading.RLock()
        self.thumb_lock = threading.Lock()
        self.finished = threading.Event()

    def replace(self, cfg: Config, state: State) -> None:
        """앱에서: 다른 작업이 파일을 바꾼 뒤 새로 읽은 설정과 상태로 바꿔 끼운다."""
        with self.lock:
            self.cfg = cfg
            self.state = state

    # ── 조회 ──
    def item_json(self, item: Item, ctx: PromptContext | None = None) -> dict[str, Any]:
        name = Path(item.sources[0]).name if item.sources else (Path(item.library_rel).name if item.library_rel else item.id)
        tags = sorted(item.tags.items(), key=lambda kv: -kv[1])[:16]
        return {
            "id": item.id, "name": name, "sources": item.sources,
            "character": item.character, "set_name": item.set_name,
            "status": item.status, "label": item.label,
            "auto_label": item.auto_label, "auto_score": item.auto_score,
            "auto_margin": item.auto_margin, "alts": item.alts,
            "needs_review": needs_review(self.cfg, item),
            "tags": [[t, p] for t, p in tags],
            "width": item.width, "height": item.height,
            "animated": item.animated, "ext": item.ext, "tagged": item.tagged,
            "axes_manual": item.axes_manual, "has_face": bool(item.face),
            "prompt": [[t, round(w, 2)] for t, w in ctx.distinct(item)] if ctx and item.prompt_tags else [],
            "meta": item.meta,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            items = sorted(self.state.live(), key=lambda i: (i.character, i.set_name, i.sources[0] if i.sources else i.library_rel or "", i.id))
            ctx = PromptContext(self.state)
            return {
                "project": self.cfg.name,
                **self.label_lists(),
                "items": [self.item_json(i, ctx) for i in items],
            }

    def label_lists(self) -> dict[str, Any]:
        """labels = 모든 표정(묶음 순서·거르기용), dock = 표정 자판에 놓을 표정(숨긴 것 뺌, 숫자 키 순서),
        label_info = 표정마다 종류(감정/장면)와 설명."""
        names = all_labels(self.cfg, self.state)
        return {
            "labels": names,
            "dock": visible_labels(self.cfg, self.state),
            "label_info": {n: {"kind": self.cfg.label_kind(n), "description": self.cfg.label_description(n)} for n in names},
        }

    def _changed(self, items: list[Item]) -> dict[str, Any]:
        self.state.save()
        ctx = PromptContext(self.state) if any(i.prompt_tags for i in items) else None
        return {"items": [self.item_json(i, ctx) for i in items], **self.label_lists()}

    def _pick(self, body: dict[str, Any]) -> list[Item]:
        ids = body.get("ids")
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ApiError(400, "ids 는 문자열 목록이어야 합니다.")
        return [i for i in self.state.get_many(ids) if not i.missing]

    # ── 동작 ──
    def set_label(self, body: dict[str, Any]) -> dict[str, Any]:
        label = normalize_label(str(body.get("label", "")))
        if not label:
            raise ApiError(400, "표정 이름이 비어 있습니다.")
        with self.lock:
            items = self._pick(body)
            if label not in all_labels(self.cfg, self.state):
                self.state.custom_labels.append(label)
            for item in items:
                item.label = label
                item.status = STATUS_CONFIRMED
            return self._changed(items)

    def accept(self, body: dict[str, Any]) -> dict[str, Any]:
        """추천된 표정 그대로 확정."""
        with self.lock:
            items = [i for i in self._pick(body) if i.status in (STATUS_NEW, STATUS_AUTO) and i.auto_label]
            for item in items:
                item.label = item.auto_label
                item.status = STATUS_CONFIRMED
            return self._changed(items)

    def accept_confident(self, body: dict[str, Any]) -> dict[str, Any]:
        """검수 필요 표시가 없는 추천을 모두 확정."""
        with self.lock:
            items = [
                i for i in self.state.live()
                if i.status == STATUS_AUTO and i.auto_label and not needs_review(self.cfg, i)
            ]
            for item in items:
                item.label = item.auto_label
                item.status = STATUS_CONFIRMED
            return self._changed(items)

    def exclude(self, body: dict[str, Any]) -> dict[str, Any]:
        value = bool(body.get("value", True))
        with self.lock:
            items = self._pick(body)
            for item in items:
                if value:
                    item.status = STATUS_EXCLUDED
                elif item.status == STATUS_EXCLUDED:
                    item.status = STATUS_CONFIRMED if item.label else (STATUS_AUTO if item.auto_label else STATUS_NEW)
            return self._changed(items)

    def reset(self, body: dict[str, Any]) -> dict[str, Any]:
        """확정이나 제외를 풀고 추천 상태로 되돌린다."""
        with self.lock:
            items = self._pick(body)
            for item in items:
                item.label = None
                item.status = STATUS_AUTO if item.auto_label else STATUS_NEW
            return self._changed(items)

    def set_axes(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            items = self._pick(body)
            character = body.get("character")
            set_name = body.get("set_name")
            for item in items:
                if isinstance(character, str) and character.strip():
                    item.character = sanitize_component(character)
                    item.axes_manual = True
                if isinstance(set_name, str) and set_name.strip():
                    item.set_name = sanitize_component(set_name)
                    item.axes_manual = True
            return self._changed(items)

    def restore(self, body: dict[str, Any]) -> dict[str, Any]:
        """되돌리기: 화면이 기억해 둔 이전 값을 다시 쓴다."""
        records = body.get("items")
        if not isinstance(records, list):
            raise ApiError(400, "items 가 필요합니다.")
        allowed = {STATUS_NEW, STATUS_AUTO, STATUS_CONFIRMED, STATUS_EXCLUDED}
        with self.lock:
            changed = []
            for rec in records:
                item = self.state.items.get(str(rec.get("id")))
                if item is None or rec.get("status") not in allowed:
                    continue
                item.status = rec["status"]
                label = rec.get("label")
                item.label = normalize_label(label) if isinstance(label, str) and label else None
                if isinstance(rec.get("character"), str) and isinstance(rec.get("set_name"), str):
                    item.character = sanitize_component(rec["character"])
                    item.set_name = sanitize_component(rec["set_name"])
                    item.axes_manual = bool(rec.get("axes_manual", item.axes_manual))
                changed.append(item)
            return self._changed(changed)

    def add_label(self, body: dict[str, Any]) -> dict[str, Any]:
        label = normalize_label(str(body.get("name", "")))
        if not label:
            raise ApiError(400, "표정 이름이 비어 있습니다.")
        with self.lock:
            if label not in all_labels(self.cfg, self.state):
                self.state.custom_labels.append(label)
            return self._changed([])

    def resuggest(self, body: dict[str, Any]) -> dict[str, Any]:
        """지금까지 확정한 것을 본보기로 나머지 추천을 다시 계산."""
        with self.lock:
            stats = relabel(self.cfg, self.state)
            self.state.save()
            snap = self.snapshot()
            snap["stats"] = stats
            return snap

    def finish(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.state.save()
        self.finished.set()
        return {"ok": True}

    ACTIONS: dict[str, str] = {
        "/api/label": "set_label", "/api/accept": "accept", "/api/accept_confident": "accept_confident",
        "/api/exclude": "exclude", "/api/reset": "reset", "/api/axes": "set_axes",
        "/api/restore": "restore", "/api/add_label": "add_label",
        "/api/resuggest": "resuggest", "/api/finish": "finish",
    }

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        name = self.ACTIONS.get(path)
        if name is None:
            raise ApiError(404, "없는 주소입니다.")
        handler: Callable[[dict[str, Any]], dict[str, Any]] = getattr(self, name)
        return handler(body)

    # ── 이미지 ──
    def thumb_path(self, item_id: str, face: bool = False) -> Path:
        """썸네일 파일 경로. face=True 이고 얼굴 위치를 알면 얼굴 주변만 잘라 만든다."""
        item = self.state.items.get(item_id)
        if item is None:
            raise ApiError(404, "없는 이미지입니다.")
        use_face = face and bool(item.face)
        dest = self.cfg.cache_dir / "thumbs" / (f"{item.id}.face.webp" if use_face else f"{item.id}.webp")
        if dest.is_file():
            return dest
        src = source_path(self.cfg, item)
        if src is None:
            raise ApiError(404, "파일을 찾을 수 없습니다.")
        with self.thumb_lock:  # 같은 썸네일을 두 요청이 동시에 만들지 않게
            if dest.is_file():
                return dest
            dest.parent.mkdir(parents=True, exist_ok=True)
            im = open_first_frame(src)
            if use_face:
                im = im.crop(face_crop_box(item.face, FACE_THUMB_SCALE))
            im.thumbnail((THUMB_SIDE, THUMB_SIDE), Image.LANCZOS)
            tmp = dest.with_name(dest.name + ".tmp")
            im.save(tmp, "WEBP", quality=82, method=3)
            tmp.replace(dest)
        return dest

    def full_path(self, item_id: str) -> tuple[Path, str]:
        item = self.state.items.get(item_id)
        src = source_path(self.cfg, item) if item else None
        if item is None or src is None:
            raise ApiError(404, "파일을 찾을 수 없습니다.")
        return src, CONTENT_TYPES.get(item.ext, "application/octet-stream")


def _index_html() -> str:
    return resources.files("emokit.review").joinpath("index.html").read_text(encoding="utf-8")


def index_page(token: str, app_mode: bool = False) -> str:
    """검수 화면 HTML. app_mode 면 emokit 앱 창 안에 들어가는 모양(완료 버튼이 '정리하기'로 이어짐)."""
    return _index_html().replace("__EMOKIT_TOKEN__", token).replace("__EMOKIT_APP__", "1" if app_mode else "0")


def drop_body(handler: BaseHTTPRequestHandler, left: int | None = None, limit: int = 1 << 20) -> None:
    """거절한 요청의 남은 본문을 읽어 버리고 연결을 닫게 한다. left 를 비우면 본문 전체.

    읽지 않은 본문이 남은 채로 닫으면 Windows 가 연결을 끊어 버려서, 거절한 까닭이 화면에 닿지 않는다.
    limit 보다 크면 받아 주지 않고 그냥 닫는다.
    """
    handler.close_connection = True
    if left is None:
        given = handler.headers.get("Content-Length") or ""
        left = int(given) if given.isdecimal() else 0
    while 0 < left <= limit:
        chunk = handler.rfile.read(min(1 << 16, left))
        if not chunk:
            break
        left -= len(chunk)


def make_handler(app: ReviewApp, token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "emokit"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # 콘솔을 조용하게
            pass

        # ── 응답 도우미 ──
        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Any) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            # 다른 사이트가 이 서버를 이름만 바꿔 부르는 것(DNS 리바인딩)을 막는다.
            host = (self.headers.get("Host") or "").lower()
            port = self.server.server_address[1]
            return host in (f"127.0.0.1:{port}", f"localhost:{port}")

        def _token_ok(self, query: dict[str, list[str]]) -> bool:
            given = self.headers.get("X-Emokit-Token") or (query.get("t") or [""])[0]
            return secrets.compare_digest(given, token)

        # ── GET ──
        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if not self._host_ok():
                return self._json(403, {"error": "허용되지 않은 접근입니다."})
            if not self._token_ok(query):
                return self._json(403, {"error": "주소가 올바르지 않습니다. 콘솔에 표시된 주소로 다시 열어 주세요."})
            try:
                if url.path == "/":
                    html = index_page(token)
                    return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                if url.path == "/api/state":
                    return self._json(200, app.snapshot())
                if url.path.startswith("/thumb/"):
                    path = app.thumb_path(url.path[len("/thumb/"):], face=(query.get("face") or [""])[0] == "1")
                    return self._send(200, path.read_bytes(), "image/webp", cache=True)
                if url.path.startswith("/full/"):
                    path, ctype = app.full_path(url.path[len("/full/"):])
                    return self._send(200, path.read_bytes(), ctype, cache=True)
                raise ApiError(404, "없는 주소입니다.")
            except ApiError as exc:
                self._json(exc.status, {"error": exc.message})
            except Exception as exc:  # 화면에 원인을 보여 준다
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        # ── POST ──
        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if not self._host_ok() or not self._token_ok({}):
                drop_body(self)
                return self._json(403, {"error": "허용되지 않은 접근입니다."})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0 or length > MAX_BODY:
                    self.close_connection = True
                    raise ApiError(413, "요청이 너무 큽니다.")
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise ApiError(400, "요청 형식이 올바르지 않습니다.") from None
                if not isinstance(body, dict):
                    raise ApiError(400, "요청 형식이 올바르지 않습니다.")
                self._json(200, app.post(url.path, body))
            except ApiError as exc:
                self._json(exc.status, {"error": exc.message})
            except Exception as exc:
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


class ReviewServer:
    """테스트와 CLI 가 함께 쓰는 서버 래퍼."""

    def __init__(self, cfg: Config, state: State, port: int = 0):
        self.app = ReviewApp(cfg, state)
        self.token = secrets.token_urlsafe(18)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(self.app, self.token))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?t={self.token}"

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def serve(cfg: Config, state: State, port: int = 0, open_browser: bool = True, log: Callable[[str], None] = print) -> None:
    """검수 화면을 열고, 화면에서 '완료'를 누르거나 Ctrl+C 를 누를 때까지 기다린다."""
    server = ReviewServer(cfg, state, port)
    server.start()
    log(f"검수 화면: {server.url}")
    log("화면에서 '완료하고 닫기'를 누르거나, 여기서 Ctrl+C 를 누르면 끝납니다.")
    if open_browser:
        try:
            webbrowser.open(server.url)
        except Exception:
            pass
    try:
        while not server.app.finished.wait(0.5):
            pass
    except KeyboardInterrupt:
        log("\n중단했습니다. 지금까지의 검수 내용은 저장되어 있습니다.")
    finally:
        server.stop()
