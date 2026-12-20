"""emokit 앱의 동작. HTTP 와 무관하게 짜서, 테스트는 이 클래스를 직접 부른다.

- Session: 지금 열려 있는 프로젝트 하나(설정 + 상태 + 검수 동작).
- AppCore: 프로젝트 열기/만들기, 현황 계산, 작업 시작, 설정 고치기, 파일 넣기 …
"""

from __future__ import annotations

import csv
import dataclasses
import fnmatch
import functools
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, Callable

from .. import __version__, cli, peropix
from ..build import make_plan
from ..classify import all_labels, needs_review, visible_labels
from ..codes import CodeLock, full_key
from ..config import CONFIG_NAME, DESCRIPTION_MAX, LABEL_KINDS, Config, ConfigError, LabelRule, find_root, load_config
from ..hosting import resolve_base_url
from ..naming import normalize_ext, normalize_label, sanitize_component
from ..review.server import ApiError, ReviewApp
from ..scan import IMAGE_EXTS, _walk, add_to_inbox, inbox_parts, sha256_file
from ..state import (
    STATUS_AUTO, STATUS_CONFIRMED, STATUS_EXCLUDED, STATUS_NEW, State, atomic_write_json, read_json,
)
from ..tagger import EXPRESSION_TAGS, expected_name, model_home
from . import desktop, tomledit
from .jobs import Busy, Job, JobRunner

RECENT_MAX = 10
MAX_UPLOAD = 512 * 1024 * 1024
IDLE_LIMIT = 20 * 60        # 창에서 이만큼 아무 연락이 없으면 앱을 끈다(초)
BYE_GRACE = 8               # 창을 닫은 뒤 이만큼 기다렸다가 끈다(새로 고침이면 그 사이 다시 연결됨)
STARTUP_GRACE = 120         # 처음 창이 뜰 때까지 기다리는 시간
SHEET_NAME = re.compile(r"^sheet-\d+\.jpg$")

# 명령 창을 기준으로 쓴 안내를 앱의 화면·단추 이름으로 바꿔 보여 준다 (명령줄 쪽 글은 그대로 둔다)
APP_WORDS: list[tuple[str, str]] = [
    ("`emokit review` 에서 확정하세요.", "검수 화면에서 확정하세요."),
    ("(고치려면 `emokit review`)", "(고치려면 검수 화면을 여세요)"),
    ("`emokit build` 를 실행하면 파일 이름과 표에 반영됩니다.", "정리하기를 하면 파일 이름과 표에 반영됩니다."),
    ("`emokit build` 를 실행하면 번호가 다시 매겨집니다.", "정리하기를 하면 번호가 다시 매겨집니다."),
    ("먼저 `emokit build` 를 실행하세요.", "먼저 정리하기를 하세요."),
    ("emokit.toml 의 [export] strip_metadata = true 로 바꾸고 `emokit build` 를 다시 실행하세요.",
     "설정의 '생성 정보 지우기'를 켜고 다시 정리하세요."),
    ("호스팅 폴더를 GitHub 에 올린 뒤  emokit verify-links  로 주소가 열리는지 확인할 수 있습니다.",
     "호스팅 폴더를 GitHub 에 올린 뒤 'GitHub 올리기' 화면에서 주소가 열리는지 확인할 수 있습니다."),
    ("emokit.toml 의 [hosting] user, repo 를 적거나, 프로젝트를 저장소 폴더 안에 두세요.",
     "설정의 '이미지 주소 (GitHub)' 에 사용자와 저장소를 적거나, 프로젝트를 저장소 폴더 안에 두세요."),
    ("(emokit.toml 의 [[route]] 로 자동 분류 가능)", "(설정 파일의 [[route]] 로 자동 분류 가능)"),
    ("(export.format 으로 바꿀 수 있음)", "(설정의 '호스팅 사본' 에서 바꿀 수 있음)"),
]
_CODES_HINT = re.compile(r"`emokit codes rewidth --\w+ \d+` 로 자리수를 늘릴 수 있지만, ")


def appify(text: str) -> str:
    for old, new in APP_WORDS:
        if old in text:
            text = text.replace(old, new)
    return _CODES_HINT.sub("'번호' 화면에서 자리수를 늘릴 수 있지만, ", text)


# ── 설정 화면에서 고칠 수 있는 항목 ───────────────────────────────
def _f(key, attr, label, kind, help="", **extra) -> dict[str, Any]:
    return {"key": key, "attr": attr, "label": label, "type": kind, "help": help, **extra}


SETTINGS_GROUPS: list[tuple[str, list[dict[str, Any]]]] = [
    ("프로젝트", [
        _f("project.name", "name", "프로젝트 이름", "str", "보고서와 검수 화면 제목에 쓰입니다."),
        _f("defaults.character", "default_character", "기본 캐릭터", "str", "inbox 바로 아래에 둔 이미지의 캐릭터 이름입니다."),
        _f("defaults.set", "default_set", "기본 세트", "str", "폴더로 나누지 않은 이미지의 세트 이름입니다."),
    ]),
    ("이미지 넣는 방식", [
        _f("paths.inbox_levels", "inbox_levels", "inbox 안 폴더의 뜻", "levels",
           "inbox 아래에 만든 폴더 이름을 무엇으로 읽을지 정합니다.",
           choices=[["character/set", "캐릭터 / 세트"], ["set", "세트만"], ["", "폴더를 쓰지 않음"]]),
        _f("paths.exclude", "exclude", "판별에서 뺄 파일 이름", "list",
           "쉼표로 나눠 적습니다. * 는 아무 글자나 뜻합니다. 예: 컷씬*, *_배경.png"),
    ]),
    ("표정 판별", [
        _f("tagger.focus", "focus", "얼굴 확대", "choice",
           "바꾸면 다음 판별 때 모든 이미지를 다시 판별합니다.",
           choices=[["face", "얼굴을 찾아 한 번 더 판별 (정확)"], ["full", "전체 그림만 (약 2배 빠름)"]]),
        _f("classify.use_prompt", "use_prompt", "생성 프롬프트도 근거로 쓰기", "bool",
           "NovelAI 로 만든 이미지에 든 프롬프트를 판별에 함께 씁니다."),
        _f("classify.review_below", "review_below", "검수 필요 기준 점수", "float",
           "추천 점수가 이보다 낮으면 '검수 필요'로 표시합니다. 올리면 더 많이 묻습니다.", min=0, max=1, step=0.05),
        _f("classify.review_margin", "review_margin", "1·2위 점수 차 기준", "float",
           "1위와 2위의 점수 차가 이보다 작으면 '검수 필요'로 표시합니다.", min=0, max=1, step=0.05),
        _f("classify.min_score", "min_score", "최소 점수", "float",
           "가장 높은 점수가 이보다 낮으면 아래의 '뚜렷하지 않을 때 붙일 표정'을 붙입니다.", min=0, max=1, step=0.05),
        _f("classify.fallback_label", "fallback_label", "뚜렷하지 않을 때 붙일 표정", "str"),
        _f("tagger.providers", "providers", "계산 장치", "choice",
           "그래픽카드 가속이 문제를 일으키면 CPU 로 바꾸세요.",
           choices=[["auto", "자동 (그래픽카드가 있으면 사용)"], ["cpu", "CPU 만"]]),
        _f("tagger.batch_size", "batch_size", "한 번에 판별할 장수", "int", "", min=1, max=64, step=1),
    ]),
    ("정리", [
        _f("organize.mode", "organize_mode", "inbox 원본", "choice",
           "옮기기를 고르면 정리한 뒤 inbox 의 원본을 지웁니다.",
           choices=[["copy", "그대로 두기 (권장)"], ["move", "정리한 뒤 지우기"]]),
        _f("codes.scheme", "codes_scheme", "번호 매기는 방식", "choice",
           "처음 정리하기 전에만 바꿀 수 있습니다. 이미 번호가 잠겨 있으면 바꿔도 적용되지 않습니다.",
           choices=[["positional", "자리수 조합 (권장)"], ["sequential", "단순 일련번호"]]),
    ]),
    ("호스팅 사본", [
        _f("export.format", "export_format", "파일 형식", "choice", "",
           choices=[["auto", "자동 (섞여 있으면 png)"], ["keep", "원본 그대로"], ["png", "png"], ["webp", "webp (용량 작음)"], ["jpg", "jpg"]]),
        _f("export.max_side", "max_side", "긴 변 최대 픽셀", "int", "0 이면 원본 크기 그대로입니다.", min=0, max=20000, step=64),
        _f("export.quality", "quality", "webp/jpg 품질", "int", "", min=1, max=100, step=1),
        _f("export.strip_metadata", "strip_metadata", "생성 정보 지우기", "bool",
           "켜면 호스팅 사본에서 프롬프트 같은 생성 정보를 지웁니다. 정리본과 원본은 그대로 둡니다."),
    ]),
    ("이미지 주소 (GitHub)", [
        _f("hosting.user", "hosting_user", "GitHub 사용자", "str", "비우면 프로젝트가 든 git 저장소에서 읽습니다."),
        _f("hosting.repo", "hosting_repo", "저장소 이름", "str"),
        _f("hosting.branch", "hosting_branch", "브랜치", "str", "비우면 지금 브랜치, 그것도 없으면 main 입니다."),
        _f("hosting.dir", "hosting_dir", "저장소 안 호스팅 폴더 경로", "str", "비우면 자동으로 계산합니다."),
        _f("hosting.cdn", "hosting_cdn", "주소 종류", "choice", "",
           choices=[["jsdelivr", "jsDelivr (기본)"], ["raw", "raw.githubusercontent.com"], ["pages", "GitHub Pages"]]),
        _f("hosting.base_url", "base_url", "주소 직접 적기", "str", "적으면 위의 값들보다 우선합니다. 끝에 / 없이 적습니다."),
    ]),
    ("프롬프트 문구", [
        _f("prompt.image_syntax", "image_syntax", "이미지 출력 문법", "str",
           "{url} 자리에 이미지 주소가 들어갑니다. 기본은 마크다운 ![]({url}) 입니다."),
        _f("prompt.style", "prompt_style", "번호 적는 방식", "choice", "",
           choices=[["auto", "자동"], ["table", "번호를 모두 적기"], ["rule", "계산 규칙으로 적기"]]),
    ]),
    ("미리 보기", [
        _f("sheet.max_rating", "sheet_max_rating", "모아 보기 그림에 보여 줄 수위", "choice",
           "이보다 수위가 높다고 본 그림은 모아 보기 그림에서 가립니다.",
           choices=[["general", "전체 이용가만"], ["sensitive", "약간 민감까지 (기본)"], ["questionable", "아슬아슬까지"], ["explicit", "모두 보이기"]]),
    ]),
]
SETTINGS = {f["key"]: f for _, fields in SETTINGS_GROUPS for f in fields}


def _coerce(field: dict[str, Any], value: Any) -> Any:
    kind = field["type"]
    try:
        if kind == "bool":
            return bool(value)
        if kind == "int":
            v = int(value)
        elif kind == "float":
            v = float(value)
        elif kind == "str":
            return str(value).strip()
        elif kind == "choice":
            allowed = [c[0] for c in field["choices"]]
            if value not in allowed:
                raise ValueError(value)
            return value
        elif kind == "levels":
            return [p for p in str(value).split("/") if p]
        elif kind == "list":
            items = value if isinstance(value, list) else str(value).split(",")
            return [str(x).strip() for x in items if str(x).strip()]
        else:
            raise ValueError(kind)
    except (TypeError, ValueError):
        raise ApiError(400, f"'{field['label']}' 값이 올바르지 않습니다.") from None
    lo, hi = field.get("min"), field.get("max")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ApiError(400, f"'{field['label']}' 는 {lo} 에서 {hi} 사이여야 합니다.")
    return v


def _field_value(cfg: Config, field: dict[str, Any]) -> Any:
    value = getattr(cfg, field["attr"])
    if field["type"] == "levels":
        return "/".join(value)
    return value


# ── 최근 프로젝트 ─────────────────────────────────────────────────
def recent_path() -> Path:
    return model_home() / "app-recent.json"


def load_recent() -> list[dict[str, Any]]:
    try:
        data = read_json(recent_path(), [])
    except (OSError, ValueError):
        return []
    return [r for r in data if isinstance(r, dict) and isinstance(r.get("path"), str)] if isinstance(data, list) else []


def remember_project(root: Path, name: str) -> None:
    items = [r for r in load_recent() if os.path.normcase(r["path"]) != os.path.normcase(str(root))]
    items.insert(0, {"path": str(root), "name": name, "opened": time.time()})
    try:
        atomic_write_json(recent_path(), items[:RECENT_MAX])
    except OSError:
        pass


def forget_project(path: str) -> None:
    items = [r for r in load_recent() if os.path.normcase(r["path"]) != os.path.normcase(path)]
    try:
        atomic_write_json(recent_path(), items)
    except OSError:
        pass


def peropix_path() -> Path:
    return model_home() / "app-peropix.json"


def load_peropix() -> dict[str, str]:
    """마지막에 이은 PeroPix 폴더(path)와, 화면에서 처음에 골라 둘 하위 폴더(folder)."""
    try:
        data = read_json(peropix_path(), {})
    except (OSError, ValueError):
        data = {}
    return {key: str(data.get(key) or "") for key in ("path", "folder")}


@functools.lru_cache(maxsize=20000)
def _content(path: Path, size: int, mtime_ns: int) -> str:
    """파일 내용의 해시. 크기와 고친 시각이 그대로면 다시 읽지 않는다."""
    return sha256_file(path)


# ── 열린 프로젝트 ─────────────────────────────────────────────────
class Session:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()
        self.cfg: Config | None = None
        self.state: State | None = None
        self.review: ReviewApp | None = None
        self.error: str | None = None
        self.reload()

    def reload(self) -> None:
        with self.lock:
            try:
                cfg = load_config(self.root)
                state = State.load(cfg.state_path)
            except ConfigError as exc:
                self.error = f"설정 파일(emokit.toml)에 문제가 있습니다.\n{exc}"
                return
            except (OSError, ValueError) as exc:
                self.error = f"상태 파일(.emokit/state.json)을 읽지 못했습니다: {exc}"
                return
            self.cfg, self.state, self.error = cfg, state, None
            if self.review is None:
                self.review = ReviewApp(cfg, state)
                self.review.lock = self.lock       # 검수 동작과 현황 계산이 같은 잠금을 쓴다
            else:
                self.review.replace(cfg, state)

    @property
    def name(self) -> str:
        return self.cfg.name if self.cfg else self.root.name


def _fresh(root: Path) -> tuple[Config, State]:
    cfg = load_config(root)
    for w in cfg.warnings:
        cli.say(f"설정 경고: {w}")
    return cfg, State.load(cfg.state_path)


def inbox_images(cfg: Config) -> list[str]:
    """inbox 에 있는 이미지 파일(제외 패턴에 걸린 것은 뺌)의 상대 경로."""
    inbox = cfg.inbox_dir
    if not inbox.is_dir():
        return []
    out = []
    for path in _walk(inbox):
        if normalize_ext(path.suffix) not in IMAGE_EXTS:
            continue
        if any(fnmatch.fnmatch(path.name.lower(), pat.lower()) for pat in cfg.exclude):
            continue
        out.append(path.relative_to(inbox).as_posix())
    return out


LEVEL_NAMES = {"character": "캐릭터", "set": "세트"}


class AppCore:
    def __init__(self, opener: Callable[[Path], None] | None = None,
                 picker: Callable[[str | None], str | None] | None = None,
                 shortcut_maker: Callable[[], list[str]] | None = None):
        self.lock = threading.RLock()
        self.session: Session | None = None
        self.jobs = JobRunner(rewrite=appify)
        self.opener = opener or desktop.open_path
        self.picker = picker or desktop.pick_folder
        self.shortcut_maker = shortcut_maker or desktop.make_shortcuts
        self.clients: dict[str, float] = {}
        self.ever_connected = False
        self.started = time.monotonic()
        self.bye_at: float | None = None
        self.quit_requested = threading.Event()

    # ── 연결 유지 ──
    def ping(self, client: str = "") -> dict[str, Any]:
        now = time.monotonic()
        if client:
            self.clients[client[:40]] = now
            self.ever_connected = True
        job = self.jobs.current
        return {"ok": True, "version": __version__, "job": job.view(10 ** 9) if job else None,
                "project": str(self.session.root) if self.session else None}

    def bye(self, client: str = "") -> dict[str, Any]:
        self.clients.pop(client[:40], None)
        self.bye_at = time.monotonic()
        return {"ok": True}

    def wake(self) -> None:
        """PC 가 잠들었다 깨어난 뒤: 창들이 다시 연락할 시간을 준다."""
        now = time.monotonic()
        for key in list(self.clients):
            self.clients[key] = now

    def should_exit(self, now: float | None = None) -> bool:
        if self.quit_requested.is_set():
            return not self.jobs.busy
        now = time.monotonic() if now is None else now
        if self.jobs.busy:
            return False
        if any(now - t < IDLE_LIMIT for t in self.clients.values()):
            return False
        if not self.ever_connected:
            return now - self.started > STARTUP_GRACE
        if self.bye_at is not None and now - self.bye_at < BYE_GRACE:
            return False
        return True

    # ── 프로젝트 ──
    def need(self) -> Session:
        if self.session is None:
            raise ApiError(409, "프로젝트를 먼저 여세요.")
        return self.session

    def ready(self) -> Session:
        s = self.need()
        if s.error or s.cfg is None or s.state is None:
            raise ApiError(409, s.error or "프로젝트를 읽지 못했습니다.")
        return s

    def _no_job(self) -> None:
        if self.jobs.busy:
            raise ApiError(409, f"'{self.jobs.current.title}' 작업이 끝난 뒤에 다시 해 주세요.")  # type: ignore[union-attr]

    def open_project(self, path: str) -> dict[str, Any]:
        raw = str(path or "").strip().strip('"')
        if not raw:
            raise ApiError(400, "폴더 경로를 적어 주세요.")
        start = Path(raw).expanduser()
        if not start.is_dir():
            raise ApiError(404, f"폴더가 없습니다: {raw}")
        root = find_root(start)
        if root is None:
            raise ApiError(404, f"이 폴더나 그 위 폴더에 {CONFIG_NAME} 이 없습니다. 새 프로젝트를 만들거나 다른 폴더를 고르세요.")
        with self.lock:
            self._no_job()
            self.session = Session(root.resolve())
            remember_project(self.session.root, self.session.name)
        return self.home()

    def create_project(self, parent: str, folder: str, name: str = "") -> dict[str, Any]:
        base = Path(str(parent or "").strip().strip('"')).expanduser()
        if not str(parent or "").strip() or not base.is_dir():
            raise ApiError(400, "프로젝트를 만들 위치(이미 있는 폴더)를 골라 주세요.")
        folder_name = sanitize_component(folder or "", fallback="")
        if not folder_name:
            raise ApiError(400, "새 프로젝트 폴더 이름을 적어 주세요.")
        root = base / folder_name
        if (root / CONFIG_NAME).exists():
            raise ApiError(409, f"이미 프로젝트가 있는 폴더입니다: {root}  ('프로젝트 열기'로 여세요)")
        if root.exists() and any(root.iterdir()):
            raise ApiError(409, f"비어 있지 않은 폴더입니다: {root}  다른 이름을 적어 주세요.")
        with self.lock:
            self._no_job()
            lines: list[str] = []
            with cli.capture(lines.append):
                cli.do_init(root, (name or "").strip() or folder_name, hint=False)
            self.session = Session(root.resolve())
            remember_project(self.session.root, self.session.name)
        return self.home()

    def close_project(self) -> dict[str, Any]:
        with self.lock:
            self._no_job()
            self.session = None
        return self.home()

    def forget(self, path: str) -> dict[str, Any]:
        forget_project(str(path))
        return self.home()

    def home(self) -> dict[str, Any]:
        recent = []
        for r in load_recent():
            recent.append({**r, "exists": (Path(r["path"]) / CONFIG_NAME).is_file()})
        s = self.session
        project = None
        if s is not None:
            project = {"root": str(s.root), "name": s.name, "error": s.error}
        job = self.jobs.current
        return {"version": __version__, "recent": recent, "project": project,
                "job": job.view(10 ** 9) if job else None, "windows": os.name == "nt"}

    # ── 현황 ──
    def status(self) -> dict[str, Any]:
        s = self.need()
        if s.error:
            return {"project": {"root": str(s.root), "name": s.name}, "error": s.error}
        with s.lock:
            cfg, state = s.cfg, s.state
            assert cfg is not None and state is not None
            live = state.live()
            counts = Counter(i.status for i in live)
            review = sum(1 for i in live if needs_review(cfg, i))
            want = expected_name(cfg)
            untagged = sum(1 for i in live if i.status != STATUS_EXCLUDED and i.tagger != want)
            files = inbox_images(cfg)
            known = {src for i in state.items.values() for src in i.sources}
            new_files = [f for f in files if f not in known]
            lock = CodeLock.load(cfg.lock_path)
            plan = make_plan(cfg, state, lock)
            base = resolve_base_url(cfg)
            labels = Counter(i.label for i in live if i.status == STATUS_CONFIRMED)
            coverage = self._coverage(plan)
            mapping = cfg.out_dir / "mapping.csv"
        built = None
        if mapping.is_file():
            with mapping.open("r", encoding="utf-8-sig", newline="") as fh:
                n = sum(1 for _ in csv.DictReader(fh))
            built = {"count": n, "time": mapping.stat().st_mtime}
        waiting = counts[STATUS_NEW] + counts[STATUS_AUTO]
        return {
            "project": {
                "root": str(s.root), "name": cfg.name,
                "inbox": cfg.inbox, "library": cfg.library, "hosting": cfg.hosting, "out": cfg.out,
                "levels": [LEVEL_NAMES[l] for l in cfg.inbox_levels],
            },
            "warnings": cfg.warnings,
            "counts": {
                "total": len(live), "confirmed": counts[STATUS_CONFIRMED], "excluded": counts[STATUS_EXCLUDED],
                "review": review, "suggested": waiting - review, "waiting": waiting, "untagged": untagged,
            },
            "inbox": {"files": len(files), "new": len(new_files)},
            "labels_confirmed": labels.most_common(),
            "scheme": lock.describe(),
            "locked": bool(lock.scheme),
            "base_url": {"url": base.url, "resolved": base.resolved, "notes": [appify(n) for n in base.notes]},
            "plan": {
                "entries": len(plan.entries), "new_codes": len(plan.new_codes),
                "library_write": len(plan.library_write), "hosting_write": len(plan.hosting_write),
                "library_remove": len(plan.library_remove), "hosting_remove": len(plan.hosting_remove),
                "errors": [appify(e) for e in plan.errors], "warnings": [appify(w) for w in plan.warnings],
            },
            "coverage": coverage,
            "built": built,
        }

    @staticmethod
    def _coverage(plan) -> dict[str, Any]:
        heads: list[str] = []
        cells: dict[tuple[str, str], int] = {}
        for e in plan.entries:
            head = f"{e.character}/{e.set_name}"
            if head not in heads:
                heads.append(head)
            cells[(e.label, head)] = cells.get((e.label, head), 0) + 1
        order = plan.lock.data["index"]["emotion"] if plan.lock else {}
        labels = sorted(dict.fromkeys(e.label for e in plan.entries), key=lambda l: order.get(l, 0))
        return {"heads": heads, "rows": [[l, order.get(l), [cells.get((l, h), 0) for h in heads]] for l in labels]}

    # ── 정리 미리 보기와 결과 ──
    def plan(self, include_auto: bool = False) -> dict[str, Any]:
        s = self.ready()
        with s.lock:
            cfg, state = s.cfg, s.state
            assert cfg is not None and state is not None
            plan = make_plan(cfg, state, CodeLock.load(cfg.lock_path), include_auto=include_auto)
            base = resolve_base_url(cfg)
            auto_ids = {i.id for i in state.live() if i.status != STATUS_CONFIRMED}
        new = set(plan.new_codes)
        lib_write, host_write = set(plan.library_write), set(plan.hosting_write)
        entries = [{
            "id": e.item_id, "code": e.code, "character": e.character, "set": e.set_name, "label": e.label,
            "variant": e.variant, "library": e.library_rel, "hosting": e.hosting_name,
            "new": full_key(e.character, e.set_name, e.label, e.variant) in new,
            "write": e.library_rel in lib_write or e.hosting_name in host_write,
            "auto": e.item_id in auto_ids, "kind": cfg.label_kind(e.label),
        } for e in plan.entries]
        return {
            "entries": entries, "warnings": [appify(w) for w in plan.warnings], "errors": [appify(e) for e in plan.errors],
            "unconfirmed": plan.unconfirmed, "excluded": plan.excluded,
            "library_remove": plan.library_remove, "hosting_remove": plan.hosting_remove,
            "library_write": len(plan.library_write), "hosting_write": len(plan.hosting_write),
            "base_url": base.url, "base_notes": [appify(n) for n in base.notes],
        }

    def outputs(self) -> dict[str, Any]:
        s = self.ready()
        cfg = s.cfg
        assert cfg is not None
        out = cfg.out_dir
        snippet_md = out / "prompt_snippet.md"
        if not snippet_md.is_file():
            return {"built": False}
        text = snippet_md.read_text(encoding="utf-8")
        m = re.search(r"```text\n(.*?)\n```", text, re.S)
        rows = []
        mapping = out / "mapping.csv"
        if mapping.is_file():
            with mapping.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
        report = out / "report.md"
        files = []
        for p in sorted(out.glob("*")):
            if p.is_file() and p.suffix.lower() in (".md", ".csv", ".json"):
                files.append({"name": p.name, "time": p.stat().st_mtime, "size": p.stat().st_size})
        return {
            "built": True, "snippet": m.group(1) if m else text, "snippet_notes": [
                appify(line[2:]) for line in text.splitlines() if line.startswith("- ")],
            "mapping": rows, "report": appify(report.read_text(encoding="utf-8")) if report.is_file() else "",
            "files": files, "time": snippet_md.stat().st_mtime,
        }

    # ── 표정 ──
    def labels(self) -> dict[str, Any]:
        s = self.ready()
        with s.lock:
            cfg, state = s.cfg, s.state
            assert cfg is not None and state is not None
            names = all_labels(cfg, state)
            live = state.live()
            confirmed = Counter(i.label for i in live if i.status == STATUS_CONFIRMED)
            suggested = Counter(i.auto_label for i in live if i.status in (STATUS_NEW, STATUS_AUTO) and i.auto_label)
            index = CodeLock.load(cfg.lock_path).data["index"]["emotion"]
            seen_tags = Counter(t for i in live for t, p in i.tags.items() if p >= 0.2)
            dock = visible_labels(cfg, state)
        keys = {name: ("1234567890"[k] if k < 10 else None) for k, name in enumerate(dock)}
        items = []
        for name in names:
            rule = cfg.labels.get(name)
            has_rule = bool(rule and (rule.any or rule.not_ or rule.words))
            items.append({
                "name": name, "code": index.get(name),
                "rule": {"any": rule.any, "not": rule.not_, "words": rule.words} if has_rule else None,
                "kind": cfg.label_kind(name), "description": cfg.label_description(name),
                "hidden": bool(rule and rule.hidden), "key": keys.get(name),
                "fallback": name == cfg.fallback_label,
                "confirmed": confirmed.get(name, 0), "suggested": suggested.get(name, 0),
            })
        vocab = sorted(set(EXPRESSION_TAGS) | {t for t, _ in seen_tags.most_common(300)})
        return {"labels": items, "vocab": vocab, "fallback": cfg.fallback_label}

    @staticmethod
    def _rule_for(cfg: Config, name: str) -> LabelRule:
        """설정에 있는 규칙(없으면 빈 규칙)의 복사본."""
        rule = cfg.labels.get(name)
        return dataclasses.replace(rule) if rule else LabelRule(name=name)

    def _known_labels(self, s: Session) -> list[str]:
        with s.lock:
            assert s.cfg is not None and s.state is not None
            return all_labels(s.cfg, s.state)

    def set_label_meta(self, body: dict[str, Any]) -> dict[str, Any]:
        """표정의 종류(감정/장면), 설명, 숨기기를 바꾼다. 번호와 확정한 이미지는 그대로다."""
        s = self.ready()
        name = str(body.get("name", ""))
        if name not in self._known_labels(s):
            raise ApiError(404, f"없는 표정입니다: {name}")
        assert s.cfg is not None
        rule = self._rule_for(s.cfg, name)
        notes: list[str] = []
        if "kind" in body:
            if body["kind"] not in LABEL_KINDS:
                raise ApiError(400, "종류는 감정 표정(emotion) 또는 장면 컷(scene)이어야 합니다.")
            rule.kind = body["kind"]
        if "description" in body:
            text = " ".join(str(body["description"] or "").split())
            if len(text) > DESCRIPTION_MAX:
                raise ApiError(400, f"설명은 {DESCRIPTION_MAX}자 이하로 적어 주세요.")
            rule.description = text
        clear_fallback = False
        if "hidden" in body:
            rule.hidden = bool(body["hidden"])
            if rule.hidden and name == s.cfg.fallback_label:
                clear_fallback = True
                notes.append(f"'{name}' 은 '뚜렷하지 않을 때 붙일 표정'이었습니다. 숨기면서 그 설정을 비웠습니다"
                             " (이제 뚜렷하지 않을 때는 가장 점수가 높은 표정을 추천합니다).")

        def change(text: str) -> str:
            text = tomledit.set_label_rule(text, rule)
            if clear_fallback:
                text = tomledit.set_value(text, "classify", "fallback_label", "")
            return text

        self._edit_config(change)
        return {**self.labels(), "notes": notes}

    def set_label_order(self, body: dict[str, Any]) -> dict[str, Any]:
        """표정 순서를 바꾼다. 검수 화면의 숫자 키와, 앞으로 새로 매길 번호의 순서가 이 순서를 따른다."""
        s = self.ready()
        names = body.get("names")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ApiError(400, "names 는 표정 이름 목록이어야 합니다.")
        known = self._known_labels(s)
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ApiError(400, f"없는 표정이 있습니다: {', '.join(unknown)}")
        assert s.cfg is not None
        rules = {n: self._rule_for(s.cfg, n) for n in names}
        self._edit_config(lambda text: tomledit.reorder_labels(text, names, rules))
        return self.labels()

    def hide_unused(self) -> dict[str, Any]:
        """확정한 이미지도 매긴 번호도 없는 표정을 모두 숨긴다."""
        s = self.ready()
        data = self.labels()
        targets = [l["name"] for l in data["labels"] if not l["hidden"] and not l["confirmed"] and l["code"] is None]
        if not targets:
            return {**data, "hidden_now": [], "notes": []}
        assert s.cfg is not None
        rules = []
        for name in targets:
            rule = self._rule_for(s.cfg, name)
            rule.hidden = True
            rules.append(rule)
        clear_fallback = s.cfg.fallback_label in targets
        notes = [f"'{s.cfg.fallback_label}' 은 '뚜렷하지 않을 때 붙일 표정'이었습니다. 숨기면서 그 설정을 비웠습니다."] if clear_fallback else []

        def change(text: str) -> str:
            for rule in rules:
                text = tomledit.set_label_rule(text, rule)
            if clear_fallback:
                text = tomledit.set_value(text, "classify", "fallback_label", "")
            return text

        self._edit_config(change)
        return {**self.labels(), "hidden_now": targets, "notes": notes}

    def _edit_config(self, change: Callable[[str], str]) -> Config:
        s = self.need()
        with self.lock:
            self._no_job()
            try:
                text = tomledit.read_config_text(s.root)
                cfg = tomledit.save_config(s.root, change(text))
            except tomledit.EditError as exc:
                raise ApiError(400, f"설정을 저장하지 않았습니다. {exc}") from None
            except OSError as exc:
                raise ApiError(500, f"설정 파일을 쓰지 못했습니다: {exc}") from None
            s.reload()
        return cfg

    def save_rule(self, body: dict[str, Any]) -> dict[str, Any]:
        name = normalize_label(str(body.get("name", "")))
        if not name:
            raise ApiError(400, "표정 이름이 비어 있습니다.")
        s = self.ready()
        assert s.cfg is not None
        rule = self._rule_for(s.cfg, name)        # 종류·설명·숨김은 그대로 둔다
        try:
            rule.any = tomledit.parse_weights(body.get("any"), "특징(any)")
            rule.not_ = tomledit.parse_weights(body.get("not"), "빼는 특징(not)")
            rule.words = tomledit.parse_weights(body.get("words"), "프롬프트 낱말(words)")
        except tomledit.EditError as exc:
            raise ApiError(400, str(exc)) from None
        self._edit_config(lambda text: tomledit.set_label_rule(text, rule))
        return self.labels()

    def remove_rule(self, body: dict[str, Any]) -> dict[str, Any]:
        name = str(body.get("name", ""))
        s = self.ready()
        if s.cfg and name == s.cfg.fallback_label:
            raise ApiError(400, "'뚜렷하지 않을 때 붙일 표정'은 규칙을 지울 수 없습니다. 설정에서 다른 표정으로 바꾼 뒤 지우세요.")
        assert s.cfg is not None
        rule = s.cfg.labels.get(name)
        if rule is not None and rule.has_meta:
            emptied = dataclasses.replace(rule, any={}, not_={}, words={})
            self._edit_config(lambda text: tomledit.set_label_rule(text, emptied))
        else:
            self._edit_config(lambda text: tomledit.remove_label_rule(text, name))
        return self.labels()

    # ── 번호 ──
    def codes(self) -> dict[str, Any]:
        s = self.ready()
        cfg = s.cfg
        assert cfg is not None
        lock = CodeLock.load(cfg.lock_path)
        entries = []
        for key, code in lock.data["codes"].items():
            head, _, variant = key.partition("#")
            parts = head.split("/")
            if len(parts) == 3:
                entries.append({"code": code, "character": parts[0], "set": parts[1], "label": parts[2],
                                "variant": int(variant or 0)})
        entries.sort(key=lambda e: int(e["code"]) if str(e["code"]).isdigit() else 0)
        index = {axis: sorted(table.items(), key=lambda kv: kv[1]) for axis, table in lock.data["index"].items()}
        return {"describe": lock.describe(), "scheme": lock.scheme, "index": index, "entries": entries}

    # ── 설정 ──
    def settings(self) -> dict[str, Any]:
        s = self.need()
        try:
            raw = tomledit.read_config_text(s.root)
        except OSError as exc:
            raise ApiError(500, f"설정 파일을 읽지 못했습니다: {exc}") from None
        groups = []
        if s.cfg is not None and not s.error:
            for title, fields in SETTINGS_GROUPS:
                groups.append({"title": title, "fields": [
                    {k: v for k, v in f.items() if k != "attr"} | {"value": _field_value(s.cfg, f)} for f in fields]})
        locked = bool(s.cfg and CodeLock.load(s.cfg.lock_path).scheme)
        return {"groups": groups, "raw": raw, "error": s.error, "codes_locked": locked,
                "path": str(s.root / CONFIG_NAME)}

    def save_settings(self, body: dict[str, Any]) -> dict[str, Any]:
        changes = body.get("changes")
        if not isinstance(changes, dict) or not changes:
            raise ApiError(400, "바꿀 값이 없습니다.")
        values = []
        for key, value in changes.items():
            field = SETTINGS.get(key)
            if field is None:
                raise ApiError(400, f"이 화면에서 바꿀 수 없는 항목입니다: {key}")
            values.append((key, _coerce(field, value)))

        def change(text: str) -> str:
            for key, value in values:
                section, _, name = key.rpartition(".")
                text = tomledit.set_value(text, section, name, value)
            return text

        self._edit_config(change)
        return self.settings()

    def save_raw_settings(self, body: dict[str, Any]) -> dict[str, Any]:
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ApiError(400, "설정 내용이 비어 있습니다.")
        self._edit_config(lambda _old: text.replace("\r\n", "\n"))
        return self.settings()

    # ── inbox 에 이미지 넣기 ──
    def inbox_folders(self) -> dict[str, Any]:
        s = self.ready()
        cfg = s.cfg
        assert cfg is not None
        depth = len(cfg.inbox_levels)
        folders = [""]
        inbox = cfg.inbox_dir
        if inbox.is_dir() and depth:
            for dirpath, dirnames, _ in os.walk(inbox):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "_")))
                rel = Path(dirpath).relative_to(inbox)
                if len(rel.parts) >= depth:
                    dirnames[:] = []
                for d in dirnames:
                    folders.append((rel / d).as_posix())
        return {"folders": folders, "levels": [LEVEL_NAMES[l] for l in cfg.inbox_levels],
                "default": {"character": cfg.default_character, "set": cfg.default_set}}

    def upload(self, name: str, folder: str, stream: BinaryIO, length: int) -> dict[str, Any]:
        s = self.ready()
        cfg = s.cfg
        assert cfg is not None
        if length <= 0:
            raise ApiError(400, "빈 파일입니다.")
        if length > MAX_UPLOAD:
            raise ApiError(413, "파일이 너무 큽니다.")
        base = Path(str(name or "")).name
        stem, dot, ext = base.rpartition(".")
        ext = ext.lower().replace("jpeg", "jpg")
        if not dot or ext not in IMAGE_EXTS:
            raise ApiError(400, f"이미지 파일만 넣을 수 있습니다: {base}")
        stem = sanitize_component(stem, fallback="image")
        parts = [sanitize_component(p) for p in str(folder or "").replace("\\", "/").split("/") if p.strip()]
        if len(parts) > max(len(cfg.inbox_levels), 0):
            raise ApiError(400, "폴더 단계가 설정(inbox 안 폴더의 뜻)보다 깊습니다.")
        try:
            status, file = add_to_inbox(cfg, parts, f"{stem}.{ext}", stream, length)
        except EOFError as exc:
            raise ApiError(400, str(exc)) from None
        return {"status": status, "file": file}

    # ── PeroPix ──
    def open_peropix(self, path: str, folder: str = "") -> dict[str, Any]:
        """이을 PeroPix 폴더를 정하고 기억한다. folder 는 화면에서 처음에 골라 둘 하위 폴더."""
        raw = str(path or "").strip().strip('"')
        root = peropix.find_root(Path(raw)) if raw else None
        if root is None:
            raise ApiError(404, "PeroPix 폴더가 아닙니다. PeroPix.exe 나 PeroPix.bat 이 들어 있는 폴더를 골라 주세요.")
        atomic_write_json(peropix_path(), {"path": str(root), "folder": str(folder or "")})
        return {"path": str(root)}

    def peropix_root(self) -> Path | None:
        path = load_peropix()["path"]
        return peropix.find_root(Path(path)) if path else None

    def peropix(self, folder: str = "") -> dict[str, Any]:
        """'PeroPix 연결' 화면에 보일 것: 그림이 든 폴더들과, 고른 폴더의 슬롯별 그림 수와 표정."""
        s = self.ready()
        root = self.peropix_root()
        if root is None:
            return {"connected": False, "path": load_peropix()["path"]}
        with s.lock:
            cfg, state = s.cfg, s.state
            assert cfg is not None and state is not None
            names = visible_labels(cfg, state)
            have = {item.sha256 for item in state.items.values() if not item.missing}
        found = peropix.folders(root)
        paths = [f["path"] for f in found]
        folder = next((f for f in (folder, load_peropix()["folder"], *paths) if f in paths), "")
        sizes = {entry[0] for entry in read_json(cfg.cache_dir / "hashes.json", {}).values()}

        def is_new(path: Path) -> bool:
            # 이름은 바뀌었을 수 있으므로 내용으로 가린다. 크기가 같은 파일만 읽으면 되니 큰 폴더도 빠르다.
            st = path.stat()
            return st.st_size not in sizes or _content(path, st.st_size, st.st_mtime_ns) not in have

        slots = [{
            "key": slot.key, "number": slot.number, "name": slot.name, "images": len(slot.files),
            "new": sum(map(is_new, slot.files)),
            "label": peropix.match_label(slot.name, names) or "",
        } for slot in (peropix.slots(root / folder) if folder else [])]
        inbox = self.inbox_folders()
        return {"connected": True, "path": str(root), "folders": found, "folder": folder, "slots": slots,
                "labels": names, "levels": inbox["levels"], "default": inbox["default"]}

    def make_slot_set(self) -> dict[str, Any]:
        s = self.ready()
        root = self.peropix_root()
        if root is None:
            raise ApiError(409, "PeroPix 폴더를 먼저 이어 주세요.")
        with s.lock:
            assert s.cfg is not None and s.state is not None
            try:
                return peropix.write_slot_set(root, s.cfg, visible_labels(s.cfg, s.state))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ApiError(500, f"슬롯 세트를 쓰지 못했습니다: {exc}") from None

    # ── 바깥 프로그램 ──
    def _target(self, which: str) -> Path:
        s = self.need()
        root = s.root
        cfg = s.cfg
        if cfg is None:
            if which == "root":
                return root
            raise ApiError(409, s.error or "프로젝트를 읽지 못했습니다.")
        out = cfg.out_dir
        targets = {
            "root": root, "inbox": cfg.inbox_dir, "library": cfg.library_dir, "hosting": cfg.hosting_path,
            "out": out, "preview": out / "preview",
            "report": out / "report.md", "prompt": out / "prompt_snippet.md", "mapping_csv": out / "mapping.csv",
            "mapping_md": out / "mapping.md", "labels_csv": out / "labels.csv", "metadata_csv": out / "metadata.csv",
            "preview_md": out / "preview" / "preview.md",
        }
        path = targets.get(which)
        if path is None:
            raise ApiError(400, "열 수 없는 대상입니다.")
        return path

    def open_target(self, which: str) -> dict[str, Any]:
        path = self._target(which)
        if not path.exists():
            if path.suffix:
                raise ApiError(404, f"아직 없는 파일입니다: {path.name}")
            path.mkdir(parents=True, exist_ok=True)
        try:
            self.opener(path)
        except Exception as exc:
            raise ApiError(500, f"열지 못했습니다: {exc}") from None
        return {"ok": True, "path": str(path)}

    def pick_folder(self, initial: str | None = None) -> dict[str, Any]:
        try:
            chosen = self.picker(initial)
        except desktop.DesktopError as exc:
            raise ApiError(501, str(exc)) from None
        return {"path": chosen}

    def make_shortcuts(self) -> dict[str, Any]:
        try:
            made = self.shortcut_maker()
        except desktop.DesktopError as exc:
            raise ApiError(501, str(exc)) from None
        return {"made": made}

    def preview_image(self, name: str) -> Path:
        s = self.ready()
        if not SHEET_NAME.match(name):
            raise ApiError(404, "없는 그림입니다.")
        path = s.cfg.out_dir / "preview" / name  # type: ignore[union-attr]
        if not path.is_file():
            raise ApiError(404, "없는 그림입니다.")
        return path

    # ── 작업 ──
    def job_view(self, since: int = 0) -> dict[str, Any]:
        job = self.jobs.current
        return {"job": job.view(since) if job else None}

    def stop_job(self) -> dict[str, Any]:
        return {"stopped": self.jobs.stop()}

    def start_job(self, body: dict[str, Any]) -> dict[str, Any]:
        kind = str(body.get("kind", ""))
        params = body.get("params") or {}
        if not isinstance(params, dict):
            raise ApiError(400, "params 형식이 올바르지 않습니다.")
        spec = JOBS.get(kind)
        if spec is None:
            raise ApiError(404, "없는 작업입니다.")
        title, fn, stoppable = spec
        s = self.ready()
        root = s.root
        check = PRECHECK.get(kind)
        if check:
            check(self, params)

        def run(job: Job) -> dict[str, Any] | None:
            return fn(job, root, params)

        def done(job: Job) -> None:
            with self.lock:
                if self.session is not None and self.session.root == root:
                    self.session.reload()

        with self.lock, s.lock:     # 검수 동작이 끝난 뒤에 시작하고, 시작한 뒤에는 검수 변경을 막는다
            try:
                job = self.jobs.start(kind, title, run, on_done=done, stoppable=stoppable)
            except Busy as exc:
                raise ApiError(409, str(exc)) from None
        return {"job": job.view(0)}

    def review_post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        s = self.ready()
        assert s.review is not None
        with s.lock:
            if self.jobs.busy:
                raise ApiError(409, f"'{self.jobs.current.title}' 작업 중에는 바꿀 수 없습니다. 끝난 뒤에 다시 해 주세요.")  # type: ignore[union-attr]
            return s.review.post(path, body)

    def import_labels_text(self, text: str) -> dict[str, Any]:
        s = self.ready()
        if not text.strip():
            raise ApiError(400, "빈 파일입니다.")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = s.cfg.out_dir / f"labels-import-{stamp}.csv"  # type: ignore[union-attr]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8-sig")
        return self.start_job({"kind": "import_labels", "params": {"file": path.name}})


# ── 작업 정의 ─────────────────────────────────────────────────────
def _summary(cfg: Config, state: State) -> dict[str, Any]:
    live = state.live()
    counts = Counter(i.status for i in live)
    review = sum(1 for i in live if needs_review(cfg, i))
    return {"images": len(live), "confirmed": counts[STATUS_CONFIRMED],
            "waiting": counts[STATUS_NEW] + counts[STATUS_AUTO], "review": review}


def job_prepare(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    job.set_progress("이미지 확인 중", 0, 0)
    cli.do_scan(cfg, state)
    if not state.live():
        cli.say(f"이미지가 없습니다. {cfg.inbox}/ 에 이미지를 넣고 다시 실행하세요.")
        return {"ok": True, **_summary(cfg, state)}
    stats = cli.do_tag(cfg, state, force=bool(params.get("force")),
                       progress=job.progress_cb("표정 판별"), stop=job.should_stop)
    return {"ok": not stats.get("stopped"), **_summary(cfg, state), "tagged": stats["tagged"], "failed": stats["failed"]}


def job_scan(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    cli.do_scan(cfg, state)
    return {"ok": True, **_summary(cfg, state)}


def job_relabel(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    cli.do_relabel(cfg, state)
    return {"ok": True, **_summary(cfg, state)}


def job_build(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    rc = cli.do_build(cfg, state, include_auto=bool(params.get("include_auto")))
    return {"ok": rc == 0}


def job_preview(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    only = params.get("only", "all")
    if only not in ("all", "pending", "review"):
        only = "all"
    if params.get("refresh"):
        cli.do_scan(cfg, state)
        cli.do_tag(cfg, state, progress=job.progress_cb("표정 판별"), stop=job.should_stop)
    return cli.do_preview(cfg, state, cfg.out_dir / "preview", only)


def job_eval(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    return cli.do_eval(cfg, state)


def job_adopt(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    n = cli.do_adopt(cfg, state, any_name=bool(params.get("all")))
    if n:
        cli.do_relabel(cfg, state)
    return {"ok": True, "adopted": n}


def job_peropix(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    got = cli.do_peropix(cfg, state, Path(params["source"]), params["parts"], params["labels"], params["skip"],
                         progress=job.progress_cb("그림 복사"), stop=job.should_stop)
    stats = cli.do_tag(cfg, state, progress=job.progress_cb("표정 판별"), stop=job.should_stop)
    return {"ok": not stats.get("stopped"), **_summary(cfg, state), **got}


def job_meta(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    return cli.do_meta_summary(cfg, state)


def job_meta_hosting(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, _ = _fresh(root)
    return cli.do_meta_hosting(cfg)


def job_check(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, _ = _fresh(root)
    return cli.do_check(cfg, strict=bool(params.get("strict")))


def job_verify(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, _ = _fresh(root)
    return cli.do_verify_links(cfg)


def job_rename_label(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    rc = cli.do_rename_label(cfg, state, str(params.get("old", "")), str(params.get("new", "")))
    return {"ok": rc == 0}


def job_rewidth(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, _ = _fresh(root)
    rc = cli.do_rewidth(cfg, params.get("emotion"), params.get("set"), params.get("character"))
    return {"ok": rc == 0}


def job_export_labels(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    path = cli.do_export_labels(cfg, state)
    cli.say("label 열을 채우거나 고친 뒤 '라벨 표 가져오기'로 다시 넣을 수 있습니다.")
    return {"ok": True, "file": path.relative_to(cfg.root).as_posix()}


def job_import_labels(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, state = _fresh(root)
    name = Path(str(params.get("file", ""))).name
    result = cli.do_import_labels(cfg, state, cfg.out_dir / name)
    if result["ok"] and result["confirmed"]:
        cli.do_relabel(cfg, state)
    return result


def job_ci_init(job: Job, root: Path, params: dict[str, Any]) -> dict[str, Any]:
    cfg, _ = _fresh(root)
    return {"ok": cli.do_ci_init(cfg) == 0}


JOBS: dict[str, tuple[str, Callable[[Job, Path, dict[str, Any]], dict[str, Any]], bool]] = {
    "prepare": ("새 이미지 확인과 표정 판별", job_prepare, True),
    "retag": ("모든 이미지 다시 판별", lambda job, root, p: job_prepare(job, root, {**p, "force": True}), True),
    "scan": ("inbox 다시 확인", job_scan, False),
    "relabel": ("추천 다시 계산", job_relabel, False),
    "build": ("정리하기", job_build, False),
    "preview": ("모아 보기 만들기", job_preview, True),
    "eval": ("정확도 재기", job_eval, False),
    "adopt": ("파일 이름으로 확정", job_adopt, False),
    "peropix": ("PeroPix 에서 가져오기", job_peropix, True),
    "meta": ("생성 정보 요약", job_meta, False),
    "meta_hosting": ("호스팅 사본의 생성 정보 점검", job_meta_hosting, False),
    "check": ("번호 표와 호스팅 폴더 점검", job_check, False),
    "verify": ("이미지 주소 확인", job_verify, False),
    "rename_label": ("표정 이름 바꾸기", job_rename_label, False),
    "rewidth": ("번호 자리수 바꾸기", job_rewidth, False),
    "export_labels": ("라벨 표 내보내기", job_export_labels, False),
    "import_labels": ("라벨 표 가져오기", job_import_labels, False),
    "ci_init": ("GitHub 자동 점검 파일 만들기", job_ci_init, False),
}

REWIDTH_CONFIRM = "번호를 바꿉니다"


def _check_rewidth(core: AppCore, params: dict[str, Any]) -> None:
    if params.get("confirm") != REWIDTH_CONFIRM:
        raise ApiError(400, f"확인 칸에 '{REWIDTH_CONFIRM}' 를 그대로 적어야 진행합니다.")
    for key in ("emotion", "set", "character"):
        v = params.get(key)
        if v is None or v == "":
            params[key] = None
            continue
        try:
            params[key] = int(v)
        except (TypeError, ValueError):
            raise ApiError(400, "자리수는 숫자로 적어 주세요.") from None
        if not 1 <= params[key] <= 4:
            raise ApiError(400, "자리수는 1 에서 4 사이여야 합니다.")
    if all(params.get(k) is None for k in ("emotion", "set", "character")):
        raise ApiError(400, "바꿀 자리수를 하나 이상 적어 주세요.")


def _check_rename(core: AppCore, params: dict[str, Any]) -> None:
    old, new = normalize_label(str(params.get("old", ""))), normalize_label(str(params.get("new", "")))
    if not old or not new:
        raise ApiError(400, "바꿀 이름과 새 이름을 모두 적어 주세요.")
    if old == new:
        raise ApiError(400, "새 이름이 지금 이름과 같습니다.")


def _check_import(core: AppCore, params: dict[str, Any]) -> None:
    name = Path(str(params.get("file", ""))).name
    if not re.fullmatch(r"[^/\\]+\.csv", name):
        raise ApiError(400, "CSV 파일이 아닙니다.")


def _check_peropix(core: AppCore, params: dict[str, Any]) -> None:
    cfg, root = core.ready().cfg, core.peropix_root()
    source = peropix.source_dir(root, str(params.get("folder") or "")) if root else None
    labels, skip = params.get("labels") or {}, params.get("skip") or []
    if source is None or not isinstance(labels, dict) or not isinstance(skip, list):
        raise ApiError(400, "가져올 PeroPix 폴더를 찾지 못했습니다. 화면에서 다시 골라 주세요.")
    params["source"] = str(source)
    params["parts"] = inbox_parts(cfg, str(params.get("character") or ""), str(params.get("set") or ""))
    params["labels"] = {str(key): str(label) for key, label in labels.items() if normalize_label(str(label or ""))}
    params["skip"] = [str(key) for key in skip]


PRECHECK: dict[str, Callable[[AppCore, dict[str, Any]], None]] = {
    "rewidth": _check_rewidth, "rename_label": _check_rename, "import_labels": _check_import, "peropix": _check_peropix,
}
