"""정리본(library)과 호스팅 사본(hosting)을 만든다. 계획(plan)을 먼저 세우고, 그대로 실행한다."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

from .classify import needs_review
from .codes import CodeError, CodeLock, slot_key
from .config import Config
from .naimeta import scrub_stealth
from .naming import normalize_label, sanitize_component, variant_filename
from .scan import source_path
from .state import (
    STATUS_AUTO, STATUS_CONFIRMED, STATUS_EXCLUDED, State, atomic_write_json, read_json,
)
from .tagger import open_first_frame

Log = Callable[[str], None]
TMP_SUFFIX = ".emokit-tmp"


@dataclass
class Entry:
    item_id: str
    sha256: str
    character: str
    set_name: str
    label: str
    variant: int
    code: str
    src: Path
    src_ext: str
    out_ext: str
    library_rel: str
    hosting_name: str
    convert: bool
    animated: bool


@dataclass
class Plan:
    entries: list[Entry] = field(default_factory=list)
    lock: CodeLock | None = None
    unconfirmed: int = 0
    excluded: int = 0
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    library_write: list[str] = field(default_factory=list)
    library_remove: list[str] = field(default_factory=list)
    hosting_write: list[str] = field(default_factory=list)
    hosting_remove: list[str] = field(default_factory=list)
    export_ext: str | None = None       # 호스팅 파일 확장자가 하나로 통일됐으면 그 확장자
    new_codes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _manifest(cfg: Config) -> dict[str, dict[str, str]]:
    data = read_json(cfg.manifest_path, {})
    data.setdefault("library", {})
    data.setdefault("hosting", {})
    return data


def _hosting_sig(cfg: Config, e: Entry) -> str:
    if not e.convert:
        return f"{e.sha256}|copy"
    return f"{e.sha256}|{e.out_ext}|{cfg.max_side}|{cfg.quality}|{int(cfg.strip_metadata)}"


def _ordered(names: set[str], first: list[str]) -> list[str]:
    head = [n for n in first if n in names]
    return head + sorted(names - set(head))


def make_plan(cfg: Config, state: State, lock: CodeLock, include_auto: bool = False) -> Plan:
    """무엇을 어디에 어떤 번호로 둘지 계산한다. 파일은 건드리지 않는다."""
    plan = Plan(lock=lock.clone())
    work = plan.lock
    assert work is not None

    chosen = []
    for item in state.live():
        if item.status == STATUS_EXCLUDED:
            plan.excluded += 1
            continue
        if item.status == STATUS_CONFIRMED and item.label:
            label = item.label
        elif include_auto and item.status == STATUS_AUTO and item.auto_label and not needs_review(cfg, item):
            label = item.auto_label
        else:
            plan.unconfirmed += 1
            continue
        label = normalize_label(label)
        if not label:
            plan.unconfirmed += 1
            continue
        src = source_path(cfg, item)
        if src is None:
            plan.missing.append(item.id)
            continue
        chosen.append((item, sanitize_component(item.character), sanitize_component(item.set_name), label, src))

    if plan.unconfirmed:
        plan.warnings.append(f"확정되지 않은 이미지 {plan.unconfirmed}장은 건너뜁니다. `emokit review` 에서 확정하세요.")
    if plan.missing:
        plan.warnings.append(f"파일을 찾을 수 없는 이미지 {len(plan.missing)}장은 건너뜁니다.")
    if not chosen:
        plan.warnings.append("정리할 이미지가 없습니다.")

    # ── 번호 체계와 축별 번호 ──
    labels = {c[3] for c in chosen}
    sets = {c[2] for c in chosen}
    characters = {c[1] for c in chosen}
    known_before = set(work.data["codes"])
    try:
        if chosen:
            work.ensure_scheme(cfg, len(labels), len(sets), len(characters))
            for name in _ordered(labels, [normalize_label(n) for n in cfg.label_names]):
                work.index("emotion", name)
            for name in _ordered(sets, [sanitize_component(cfg.default_set)]):
                work.index("set", name)
            for name in _ordered(characters, [sanitize_component(cfg.default_character)]):
                work.index("character", name)
    except CodeError as exc:
        plan.errors.append(str(exc))
        return plan

    # ── 자리별 변형 번호 ──
    slots: dict[str, list] = {}
    for c in chosen:
        slots.setdefault(slot_key(c[1], c[2], c[3]), []).append(c)
    variants: dict[str, int] = {}
    for slot, members in slots.items():
        members.sort(key=lambda c: (min(c[0].sources) if c[0].sources else (c[0].library_rel or ""), c[0].id))
        variants.update(work.assign_variants(slot, [c[0].id for c in members]))
    work.prune_variants(slots)

    # ── 호스팅 확장자 ──
    fmt = cfg.export_format
    if fmt in ("png", "webp", "jpg"):
        target: str | None = fmt
    elif fmt == "keep":
        target = None
    else:
        exts = {c[0].ext for c in chosen}
        target = None if len(exts) <= 1 else "png"
        if target:
            plan.warnings.append("원본 확장자가 섞여 있어 호스팅 사본을 png 로 통일합니다. (export.format 으로 바꿀 수 있음)")

    try:
        for item, character, set_name, label, src in chosen:
            variant = variants[item.id]
            code = work.code_for(character, set_name, label, variant)
            if item.animated:
                out_ext, convert = item.ext, False
            else:
                out_ext = target or item.ext
                if out_ext == "bmp":
                    out_ext = "png"
                too_big = bool(cfg.max_side) and max(item.width, item.height) > cfg.max_side
                convert = out_ext != item.ext or too_big or cfg.strip_metadata
            plan.entries.append(Entry(
                item_id=item.id, sha256=item.sha256, character=character, set_name=set_name,
                label=label, variant=variant, code=code, src=src, src_ext=item.ext, out_ext=out_ext,
                library_rel=f"{character}/{set_name}/{variant_filename(label, variant, item.ext)}",
                hosting_name=f"{code}.{out_ext}", convert=convert, animated=item.animated,
            ))
    except CodeError as exc:
        plan.errors.append(str(exc))
        return plan

    idx = work.data["index"]
    plan.entries.sort(key=lambda e: (
        idx["character"].get(e.character, 0), idx["set"].get(e.set_name, 0),
        idx["emotion"].get(e.label, 0), e.variant,
    ))
    plan.new_codes = sorted(set(work.data["codes"]) - known_before)

    # ── 충돌 검사 ──
    seen_lib: dict[str, Entry] = {}
    seen_host: dict[str, Entry] = {}
    for e in plan.entries:
        key = e.library_rel.lower()
        if key in seen_lib:
            plan.errors.append(
                f"정리본 파일 이름이 겹칩니다: {e.library_rel} "
                f"(표정 이름 '{seen_lib[key].label}' 과 '{e.label}' 을 서로 다르게 지어 주세요)"
            )
        seen_lib[key] = e
        hkey = e.hosting_name.lower()
        if hkey in seen_host:
            plan.errors.append(f"호스팅 파일 이름이 겹칩니다: {e.hosting_name}")
        seen_host[hkey] = e

    out_exts = {e.out_ext for e in plan.entries}
    plan.export_ext = next(iter(out_exts)) if len(out_exts) == 1 else None
    if len(out_exts) > 1:
        plan.warnings.append(
            "호스팅 파일 확장자가 섞여 있습니다(" + ", ".join(sorted(out_exts)) + "). "
            "프롬프트 문구에는 번호 대신 파일 이름을 그대로 적습니다."
        )
    multi = sorted(slot for slot, members in slots.items() if len(members) > 1)
    if multi:
        plan.warnings.append(
            f"같은 표정이 여러 장인 자리가 {len(multi)}곳 있습니다(변형 번호가 붙음): " + ", ".join(multi[:8])
            + (" …" if len(multi) > 8 else "")
        )

    # ── 무엇이 바뀌는가 ──
    manifest = _manifest(cfg)
    new_lib = {e.library_rel: e for e in plan.entries}
    new_host = {e.hosting_name: e for e in plan.entries}
    for rel, e in new_lib.items():
        if manifest["library"].get(rel) != e.item_id or not (cfg.library_dir / rel).is_file():
            plan.library_write.append(rel)
    for name, e in new_host.items():
        if manifest["hosting"].get(name) != _hosting_sig(cfg, e) or not (cfg.hosting_path / name).is_file():
            plan.hosting_write.append(name)
    lower_lib = {r.lower() for r in new_lib}
    lower_host = {n.lower() for n in new_host}
    plan.library_remove = sorted(r for r in manifest["library"] if r.lower() not in lower_lib)
    plan.hosting_remove = sorted(n for n in manifest["hosting"] if n.lower() not in lower_host)
    return plan


def convert_image(src: Path, dst: Path, ext: str, max_side: int, quality: int, scrub: bool = False) -> None:
    """첫 프레임을 지정한 형식으로 다시 저장한다. PNG 텍스트 칸의 생성 정보는 따라가지 않는다.

    scrub 이면 알파 채널에 숨어 있는 생성 정보(NovelAI)도 지운다.
    """
    im = open_first_frame(src)
    if scrub:
        im = scrub_stealth(im)
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    has_alpha = im.getextrema()[3][0] < 255
    clean = Image.new(im.mode, im.size)
    clean.paste(im)
    if ext == "jpg":
        flat = Image.new("RGB", clean.size, (255, 255, 255))
        flat.paste(clean, mask=clean.split()[3])
        flat.save(dst, "JPEG", quality=quality, optimize=True)
    elif ext == "webp":
        (clean if has_alpha else clean.convert("RGB")).save(dst, "WEBP", quality=quality, method=4)
    elif ext == "png":
        (clean if has_alpha else clean.convert("RGB")).save(dst, "PNG", optimize=True)
    else:
        raise ValueError(f"변환할 수 없는 형식: {ext}")


def _remove_empty_dirs(base: Path) -> None:
    """base 아래의 빈 폴더를 지운다. 비어 있지 않은 폴더는 rmdir 이 실패하므로 안전하다."""
    if not base.is_dir():
        return
    for dirpath, _dirnames, _filenames in os.walk(base, topdown=False):
        path = Path(dirpath)
        if path == base:
            continue
        try:
            path.rmdir()
        except OSError:
            pass


def apply_plan(cfg: Config, state: State, plan: Plan, log: Log = print) -> dict[str, int]:
    """계획대로 파일을 만든다. 프로그램이 만든 파일만 지우고, 그 밖의 파일은 건드리지 않는다."""
    if not plan.ok:
        raise RuntimeError("오류가 있는 계획은 실행할 수 없습니다.")
    assert plan.lock is not None
    manifest = _manifest(cfg)
    stats = {"library_written": 0, "library_removed": 0, "hosting_written": 0, "hosting_removed": 0, "moved": 0}
    library, hosting = cfg.library_dir, cfg.hosting_path
    library.mkdir(parents=True, exist_ok=True)
    hosting.mkdir(parents=True, exist_ok=True)

    # 1) 정리본: 임시 이름으로 모두 복사한 뒤 한꺼번에 제자리로 옮긴다.
    #    (두 이미지가 서로 이름을 맞바꾸는 경우에도 원본을 덮어쓰지 않기 위해서)
    need = set(plan.library_write)
    staged: list[tuple[Path, Path]] = []
    try:
        for e in plan.entries:
            if e.library_rel not in need:
                continue
            dst = library / e.library_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + TMP_SUFFIX)
            shutil.copy2(e.src, tmp)
            staged.append((tmp, dst))
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise
    new_lower = {e.library_rel.lower() for e in plan.entries}
    for rel in plan.library_remove:
        if rel.lower() in new_lower:
            continue
        path = library / rel
        if path.is_file():
            path.unlink()
            stats["library_removed"] += 1
    for tmp, dst in staged:
        os.replace(tmp, dst)
        stats["library_written"] += 1

    items = state.items
    for e in plan.entries:
        item = items.get(e.item_id)
        if item is None:
            continue
        item.library_rel = e.library_rel
        if cfg.organize_mode == "move" and item.sources:
            for rel in item.sources:
                (cfg.inbox_dir / rel).unlink(missing_ok=True)
                stats["moved"] += 1
            item.sources = []
    _remove_empty_dirs(library)

    # 2) 호스팅 사본
    need_host = set(plan.hosting_write)
    for e in plan.entries:
        if e.hosting_name not in need_host:
            continue
        src = library / e.library_rel
        dst = hosting / e.hosting_name
        tmp = dst.with_name(dst.name + TMP_SUFFIX)
        try:
            if e.convert:
                convert_image(src, tmp, e.out_ext, cfg.max_side, cfg.quality, scrub=cfg.strip_metadata)
            else:
                shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        stats["hosting_written"] += 1
    host_lower = {e.hosting_name.lower() for e in plan.entries}
    for name in plan.hosting_remove:
        if name.lower() in host_lower:
            continue
        path = hosting / name
        if path.is_file():
            path.unlink()
            stats["hosting_removed"] += 1

    manifest["library"] = {e.library_rel: e.item_id for e in plan.entries}
    manifest["hosting"] = {e.hosting_name: _hosting_sig(cfg, e) for e in plan.entries}
    atomic_write_json(cfg.manifest_path, manifest)
    plan.lock.save()
    state.save()
    return stats
