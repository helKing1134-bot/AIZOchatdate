"""inbox 폴더를 훑어 이미지를 상태 저장소에 등록한다."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import secrets
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from PIL import Image

from .config import Config
from .naimeta import prompt_tags, read_metadata
from .naming import normalize_ext, sanitize_component
from .state import Item, State, atomic_write_json, read_json

IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "gif", "bmp"}
FORMAT_EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp", "GIF": "gif", "BMP": "bmp", "MPO": "jpg"}
IGNORED_FILES = {"thumbs.db", "desktop.ini", ".ds_store"}


@dataclass
class ScanReport:
    total_images: int = 0
    new: list[str] = field(default_factory=list)
    duplicates: list[tuple[str, list[str]]] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)
    misc: list[str] = field(default_factory=list)
    routed: list[tuple[str, str]] = field(default_factory=list)
    vanished: list[str] = field(default_factory=list)
    reappeared: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    with_meta: int = 0          # 이번에 생성 정보를 읽어 낸 이미지 수


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_axes(cfg: Config, rel: str) -> tuple[str, str]:
    """inbox/<캐릭터>/<세트>/파일 → (캐릭터, 세트). 폴더가 없으면 기본값."""
    dirs = PurePosixPath(rel).parts[:-1]
    axes = {"character": sanitize_component(cfg.default_character), "set": sanitize_component(cfg.default_set)}
    for level, name in zip(cfg.inbox_levels, dirs):
        axes[level] = sanitize_component(name)
    return axes["character"], axes["set"]


def inbox_parts(cfg: Config, character: str = "", set_name: str = "") -> list[str]:
    """그 캐릭터·세트로 분류되려면 inbox 의 어느 폴더에 넣어야 하는지(infer_axes 의 반대). 둘 다 비우면 inbox 바로 아래."""
    given = {"character": character.strip(), "set": set_name.strip()}
    if not any(given.values()):
        return []
    default = {"character": cfg.default_character, "set": cfg.default_set}
    return [sanitize_component(given[level] or default[level]) for level in cfg.inbox_levels]


def add_to_inbox(cfg: Config, parts: list[str], name: str, stream: BinaryIO, length: int) -> tuple[str, str]:
    """inbox/<parts> 에 이미지 파일을 추가한다. 이미 있는 파일은 덮어쓰지 않는다.

    (결과, inbox 기준 경로)를 돌려준다. 결과: added | same(같은 파일이 이미 있음) | renamed(이름이 겹쳐 뒤에 숫자를 붙임)
    """
    stem, _, ext = name.rpartition(".")
    dest_dir = cfg.inbox_dir.joinpath(*parts)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / f".emokit-upload-{secrets.token_hex(6)}"
    digest = hashlib.sha256()
    left = length
    try:
        with tmp.open("wb") as fh:
            while left > 0:
                chunk = stream.read(min(1 << 20, left))
                if not chunk:
                    raise EOFError("파일을 끝까지 받지 못했습니다.")
                fh.write(chunk)
                digest.update(chunk)
                left -= len(chunk)
        target = dest_dir / name
        status, n = "added", 2
        while target.exists():
            if target.is_file() and sha256_file(target) == digest.hexdigest():
                status = "same"
                break
            target = dest_dir / f"{stem}_{n}.{ext}"
            status = "renamed"
            n += 1
        if status != "same":
            os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return status, target.relative_to(cfg.inbox_dir).as_posix()


def _walk(inbox: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(inbox):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "_")))
        for name in sorted(filenames):
            lowered = name.lower()
            if name.startswith(".") or lowered in IGNORED_FILES or lowered.endswith(".tags.json"):
                continue
            found.append(Path(dirpath) / name)
    return found


def _probe(path: Path) -> tuple[str, int, int, bool]:
    """(실제 형식에 맞는 확장자, 너비, 높이, 움직이는 이미지인가)"""
    with Image.open(path) as im:
        fmt = (im.format or "").upper()
        width, height = im.size
        animated = bool(getattr(im, "is_animated", False)) and getattr(im, "n_frames", 1) > 1
        im.load()
    ext = FORMAT_EXT.get(fmt) or normalize_ext(path.suffix)
    return ext, width, height, animated


def _route_misc(cfg: Config, path: Path, rel: str, report: ScanReport) -> None:
    for pattern, dest in cfg.routes:
        if fnmatch.fnmatch(path.name.lower(), pattern.lower()):
            dest_dir = cfg.root / dest
            dest_dir.mkdir(parents=True, exist_ok=True)
            target = dest_dir / path.name
            if target.exists():
                if target.stat().st_size == path.stat().st_size and sha256_file(target) == sha256_file(path):
                    if cfg.organize_mode == "move":
                        path.unlink()
                    return
                stem, suffix, n = target.stem, target.suffix, 2
                while target.exists():
                    target = dest_dir / f"{stem}_{n}{suffix}"
                    n += 1
            if cfg.organize_mode == "move":
                shutil.move(str(path), str(target))
            else:
                shutil.copy2(path, target)
            report.routed.append((rel, target.relative_to(cfg.root).as_posix()))
            return
    report.misc.append(rel)


def _find_item(state: State, sha: str) -> Item | None:
    for key in (sha[:12], sha):
        item = state.items.get(key)
        if item is not None and item.sha256 == sha:
            return item
    return None


def source_path(cfg: Config, item: Item) -> Path | None:
    """이 항목의 이미지 파일을 찾는다. inbox 원본 우선, 없으면 정리본."""
    for rel in item.sources:
        p = cfg.inbox_dir / rel
        if p.is_file():
            return p
    if item.library_rel:
        p = cfg.library_dir / item.library_rel
        if p.is_file():
            return p
    return None


def scan(cfg: Config, state: State) -> ScanReport:
    report = ScanReport()
    inbox = cfg.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)

    cache_path = cfg.cache_dir / "hashes.json"
    cache: dict[str, list] = read_json(cache_path, {})
    new_cache: dict[str, list] = {}

    seen: dict[str, list[str]] = {}
    probed: dict[str, tuple[str, int, int, bool]] = {}

    for path in _walk(inbox):
        rel = path.relative_to(inbox).as_posix()
        if normalize_ext(path.suffix) not in IMAGE_EXTS:
            _route_misc(cfg, path, rel, report)
            continue
        if any(fnmatch.fnmatch(path.name.lower(), pat.lower()) for pat in cfg.exclude):
            report.excluded.append(rel)
            continue
        stat = path.stat()
        cached = cache.get(rel)
        if cached and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
            sha = cached[2]
        else:
            sha = sha256_file(path)
        if sha not in probed and _find_item(state, sha) is None:
            try:
                probed[sha] = _probe(path)
            except Exception as exc:  # 깨진 이미지
                report.unreadable.append((rel, f"{type(exc).__name__}: {exc}"))
                continue
        new_cache[rel] = [stat.st_size, stat.st_mtime_ns, sha]
        seen.setdefault(sha, []).append(rel)
        report.total_images += 1

    handled: set[str] = set()
    for sha, rels in seen.items():
        rels = sorted(rels)
        item = _find_item(state, sha)
        # 앞 12자리가 다른 이미지와 겹치는 극히 드문 경우에는 전체 해시를 ID 로 쓴다.
        item_id = item.id if item is not None else (sha if sha[:12] in state.items else sha[:12])
        handled.add(item_id)
        if item is None:
            ext, width, height, animated = probed[sha]
            character, set_name = infer_axes(cfg, rels[0])
            item = Item(
                id=item_id, sha256=sha, ext=ext, width=width, height=height,
                animated=animated, sources=rels, character=character, set_name=set_name,
            )
            state.items[item_id] = item
            report.new.append(item_id)
        else:
            if item.missing:
                report.reappeared.append(item_id)
            item.missing = False
            item.sources = rels
            if not item.axes_manual:
                item.character, item.set_name = infer_axes(cfg, rels[0])
        if len(rels) > 1:
            report.duplicates.append((item_id, rels))

    for item in state.items.values():
        if item.id in handled:
            continue
        item.sources = []
        has_library = bool(item.library_rel) and (cfg.library_dir / item.library_rel).is_file()
        if not has_library and not item.missing:
            item.missing = True
            report.vanished.append(item.id)

    # 생성 정보(NovelAI 프롬프트 등)는 이미지마다 한 번만 읽는다
    for item in state.items.values():
        if item.meta_checked or item.missing:
            continue
        path = source_path(cfg, item)
        if path is None:
            continue
        meta = read_metadata(path)
        item.meta_checked = True
        if meta is not None:
            item.prompt_tags = {t: round(w, 3) for t, w in prompt_tags(meta).items()}
            item.meta = meta.summary()
            report.with_meta += 1

    atomic_write_json(cache_path, new_cache)
    return report
