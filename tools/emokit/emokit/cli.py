"""명령줄 진입점.  emokit <명령> [옵션]"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Iterable

from . import __version__, peropix
from .build import apply_plan, make_plan
from .check import check as run_check
from .classify import PromptContext, all_labels, needs_review, relabel, unknown_rule_tags, visible_labels
from .codes import CodeError, CodeLock
from .config import CONFIG_NAME, Config, ConfigError, default_config_text, find_root, load_config
from .evaluate import adopt_names, eval_markdown, evaluate
from .hosting import detect_git, resolve_base_url, verify_urls
from .naimeta import read_metadata
from .naming import normalize_label
from .scan import _find_item, add_to_inbox, inbox_parts, scan, sha256_file
from .sheet import make_sheets, preview_markdown, preview_rows
from .snippets import coverage_md, write_outputs
from .state import (
    STATUS_AUTO, STATUS_CONFIRMED, STATUS_EXCLUDED, STATUS_NEW, State, atomic_write_text,
)
from .tagger import TaggerError, expected_name, make_tagger, tag_all


_out = threading.local()


def say(text: str = "") -> None:
    """명령 창에 한 줄 쓴다. 앱에서 실행할 때는 그 작업의 기록으로 들어간다."""
    sink = getattr(_out, "sink", None)
    if sink is not None:
        sink(str(text))
    else:
        print(text, flush=True)


@contextmanager
def capture(sink):
    """이 스레드에서 say() 로 쓰는 글을 sink 로 보낸다 (앱의 작업 기록용)."""
    previous = getattr(_out, "sink", None)
    _out.sink = sink
    try:
        yield
    finally:
        _out.sink = previous


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _open(args: argparse.Namespace) -> tuple[Config, State]:
    start = Path(args.project).resolve() if args.project else Path.cwd()
    root = find_root(start)
    if root is None:
        raise ConfigError(
            f"{start} 와 그 위 폴더에서 {CONFIG_NAME} 을 찾지 못했습니다.\n"
            "프로젝트 폴더 안에서 실행하거나, 먼저 `emokit init <폴더>` 로 프로젝트를 만드세요."
        )
    cfg = load_config(root)
    for w in cfg.warnings:
        say(f"설정 경고: {w}")
    return cfg, State.load(cfg.state_path)


# ── init ──────────────────────────────────────────────────────────
def cmd_init(args: argparse.Namespace) -> int:
    return do_init(Path(args.path).resolve(), args.name)


def do_init(root: Path, name: str | None = None, hint: bool = True) -> int:
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / CONFIG_NAME
    name = name or root.name
    if cfg_path.exists():
        say(f"이미 설정 파일이 있어 그대로 둡니다: {cfg_path}")
    else:
        atomic_write_text(cfg_path, default_config_text(name))
        say(f"설정 파일을 만들었습니다: {cfg_path}")
    cfg = load_config(root)
    made = []
    for d in [cfg.inbox_dir, cfg.library_dir, cfg.hosting_path, cfg.out_dir, cfg.cache_dir, *(root / e for e in cfg.extra_dirs)]:
        if not d.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            made.append(d.relative_to(root).as_posix())
    ignore = cfg.state_dir / ".gitignore"
    if not ignore.exists():
        atomic_write_text(ignore, "cache/\n")
    if made:
        say("폴더를 만들었습니다:")
        for m in made:
            say(f"  {m}/")
    if not hint:
        return 0
    say()
    say("다음 순서")
    say(f"  1. 이미지를 {cfg.inbox}/ 에 넣습니다. ({cfg.inbox}/<캐릭터>/<세트>/ 처럼 폴더를 나눠도 됩니다)")
    say(f"  2. 이 폴더에서  emokit run  을 실행합니다.")
    return 0


# ── scan ──────────────────────────────────────────────────────────
def do_scan(cfg: Config, state: State) -> None:
    report = scan(cfg, state)
    state.save()
    say(f"스캔: 이미지 {report.total_images}개, 새로 등록 {len(report.new)}개")
    if report.duplicates:
        say(f"  내용이 같은 파일 {len(report.duplicates)}묶음 (하나로 취급):")
        for _, rels in report.duplicates[:5]:
            say("    " + " = ".join(rels))
    if report.unreadable:
        say(f"  읽지 못한 파일 {len(report.unreadable)}개:")
        for rel, why in report.unreadable[:10]:
            say(f"    {rel}: {why}")
    if report.routed:
        say(f"  이미지가 아닌 파일 {len(report.routed)}개를 규칙대로 옮겼습니다.")
    if report.misc:
        say(f"  이미지가 아닌 파일 {len(report.misc)}개는 그대로 두었습니다. (emokit.toml 의 [[route]] 로 자동 분류 가능)")
    if report.vanished:
        say(f"  원본이 사라진 이미지 {len(report.vanished)}개는 목록에서 숨겼습니다.")
    if report.excluded:
        say(f"  제외 패턴(paths.exclude)에 맞는 이미지 {len(report.excluded)}개는 건너뛰었습니다.")
    if report.with_meta:
        say(f"  생성 정보(프롬프트)를 읽은 이미지 {report.with_meta}개")


def cmd_scan(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_scan(cfg, state)
    return 0


# ── tag / relabel ─────────────────────────────────────────────────
def do_tag(cfg: Config, state: State, force: bool = False, progress=None, stop=None) -> dict[str, int]:
    """progress(끝낸 장수, 전체 장수), stop() → True 면 다음 묶음 전에 멈춘다 (앱에서 씀)."""
    want = expected_name(cfg)
    pending = [i for i in state.live() if i.status != STATUS_EXCLUDED and (force or i.tagger != want)]
    stats = {"tagged": 0, "failed": 0, "no_face": 0, "stopped": 0}
    if pending:
        say("표정 판별 준비 중…")
        tagger = make_tagger(cfg, say)
        names = getattr(tagger, "tag_names", None)
        if names:
            for label, bad in unknown_rule_tags(cfg, names).items():
                say(f"설정 경고: 표정 '{label}' 규칙에 모델이 모르는 태그가 있습니다: {', '.join(bad)}")
        todo = sum(1 for i in pending if force or i.tagger != tagger.name)
        if todo:
            say(f"  대상 {todo}장")
        stats = tag_all(cfg, state, tagger, force=force, log=say, progress=progress, stop=stop)
        say(f"판별: {stats['tagged']}장 완료" + (f", {stats['failed']}장 실패" if stats["failed"] else ""))
        if stats["no_face"]:
            say(f"  얼굴을 찾지 못한 {stats['no_face']}장은 전체 그림만으로 판별했습니다.")
        if stats.get("stopped"):
            say("판별을 중간에 멈췄습니다. 판별한 이미지까지는 저장되어 있고, 다시 실행하면 나머지만 판별합니다.")
    do_relabel(cfg, state)
    return stats


def do_relabel(cfg: Config, state: State) -> None:
    stats = relabel(cfg, state)
    state.save()
    line = f"추천: {stats['classified']}장 판별, 그중 검수 필요 {stats['needs_review']}장"
    if stats["examples"] >= cfg.knn_min_examples:
        line += f" (확정한 {stats['examples']}장을 본보기로 사용)"
    say(line)
    if stats["prompt_examples"]:
        say(f"  프롬프트가 있는 확정 이미지 {stats['prompt_examples']}장과 프롬프트를 비교했습니다.")
    if stats["untagged"]:
        say(f"  아직 태그가 없는 이미지 {stats['untagged']}장")


def cmd_tag(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_tag(cfg, state, force=args.force)
    return 0


def cmd_relabel(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_relabel(cfg, state)
    return 0


# ── review ────────────────────────────────────────────────────────
def cmd_review(args: argparse.Namespace) -> int:
    from .review import serve

    cfg, state = _open(args)
    serve(cfg, state, port=args.port, open_browser=not args.no_browser, log=say)
    return 0


# ── build ─────────────────────────────────────────────────────────
def do_build(cfg: Config, state: State, dry_run: bool = False, include_auto: bool = False) -> int:
    lock = CodeLock.load(cfg.lock_path)
    plan = make_plan(cfg, state, lock, include_auto=include_auto)
    for w in plan.warnings:
        say(f"주의: {w}")
    if not plan.ok:
        for e in plan.errors:
            say(f"오류: {e}")
        say("오류가 있어 아무 파일도 바꾸지 않았습니다.")
        return 1
    say(
        f"계획: 이미지 {len(plan.entries)}장 / 정리본 {len(plan.library_write)}개 쓰기, {len(plan.library_remove)}개 삭제 / "
        f"호스팅 {len(plan.hosting_write)}개 쓰기, {len(plan.hosting_remove)}개 삭제 / 새 번호 {len(plan.new_codes)}개"
    )
    if dry_run:
        by_file = {e.hosting_name: e for e in plan.entries}
        for name in plan.hosting_write[:60]:
            e = by_file[name]
            say(f"  {e.code:>6}  {e.character}/{e.set_name}/{e.label}" + (f" (변형 {e.variant + 1})" if e.variant else "") + f"  →  {name}")
        if len(plan.hosting_write) > 60:
            say(f"  … 외 {len(plan.hosting_write) - 60}개")
        for rel in plan.library_remove[:20]:
            say(f"  정리본 삭제 예정: {rel}")
        for name in plan.hosting_remove[:20]:
            say(f"  호스팅 삭제 예정: {name}")
        say("미리 보기만 했습니다. 실제로 만들려면 --dry-run 없이 실행하세요.")
        return 0
    stats = apply_plan(cfg, state, plan, say)
    written = write_outputs(cfg, plan, stats)
    say(
        f"완료: 정리본 {stats['library_written']}개 기록, 호스팅 {stats['hosting_written']}개 기록"
        + (f", inbox 에서 {stats['moved']}개 정리" if stats["moved"] else "")
    )
    say(f"  정리본      {cfg.library}/")
    say(f"  호스팅 사본  {cfg.hosting}/")
    for path in written:
        say(f"  {path.relative_to(cfg.root).as_posix()}")
    base = resolve_base_url(cfg)
    if base.resolved:
        say(f"호스팅 폴더를 GitHub 에 올린 뒤  emokit verify-links  로 주소가 열리는지 확인할 수 있습니다.")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    return do_build(cfg, state, dry_run=args.dry_run, include_auto=args.include_auto)


# ── run ───────────────────────────────────────────────────────────
def cmd_run(args: argparse.Namespace) -> int:
    from .review import serve

    cfg, state = _open(args)
    do_scan(cfg, state)
    if not state.live():
        say(f"이미지가 없습니다. {cfg.inbox}/ 에 이미지를 넣고 다시 실행하세요.")
        return 0
    do_tag(cfg, state)
    waiting = sum(1 for i in state.live() if i.status in (STATUS_NEW, STATUS_AUTO))
    if args.skip_review:
        pass
    elif not waiting:
        say("확정을 기다리는 이미지가 없어 검수 화면을 건너뜁니다. (고치려면 `emokit review`)")
    else:
        serve(cfg, state, open_browser=not args.no_browser, log=say)
        state = State.load(cfg.state_path)
    return do_build(cfg, state, include_auto=args.include_auto)


# ── 화면 없이 확인하기: sheet / eval / preview ────────────────────
def do_preview(cfg: Config, state: State, out_dir: Path, only: str = "all") -> dict:
    """모아 보기 그림과 표(preview.md)를 만든다. 정리본이나 호스팅 폴더는 건드리지 않는다."""
    rows = preview_rows(cfg, state, only)
    sheets = make_sheets(cfg, rows, out_dir)
    eval_rows, skipped = evaluate(cfg, state)
    parts = [f"# emokit 미리 보기: {cfg.name}", "", "## 추천 결과", "", preview_markdown(cfg, rows, sheets)]
    if eval_rows:
        parts += ["## 이름 붙은 이미지로 잰 정확도", "", eval_markdown(eval_rows, skipped)]
    atomic_write_text(out_dir / "preview.md", "\n".join(parts))
    say(f"미리 보기: 이미지 {len(rows)}장, 그림 {len(sheets)}장")
    top1 = sum(r.ok for r in eval_rows)
    if eval_rows:
        say(f"평가: 이름 붙은 {len(eval_rows)}장 중 추천 1순위가 정답인 것 {top1}장")
    say(f"  {out_dir / 'preview.md'}")
    for path in sheets:
        say(f"  {path}")
    return {
        "ok": True,
        "rows": [asdict(row) for row, _ in rows],
        "sheets": [path.name for path in sheets],
        "out_dir": str(out_dir),
        "eval": {"n": len(eval_rows), "top1": top1},
    }


def _preview_dir(cfg: Config, args: argparse.Namespace) -> Path:
    return Path(args.out).resolve() if args.out else cfg.out_dir / "preview"


def cmd_sheet(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_preview(cfg, state, _preview_dir(cfg, args), args.only)
    return 0


def do_adopt(cfg: Config, state: State, any_name: bool) -> int:
    adopted = adopt_names(cfg, state, any_name=any_name)
    state.save()
    by_label = Counter(i.label for i in adopted)
    say(f"이름으로 확정: {len(adopted)}장" + (" (" + ", ".join(f"{l} {n}" for l, n in by_label.most_common()) + ")" if adopted else ""))
    return len(adopted)


def cmd_preview(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_scan(cfg, state)
    if not state.live():
        say(f"이미지가 없습니다. {cfg.inbox}/ 에 이미지를 넣고 다시 실행하세요.")
        return 0
    do_tag(cfg, state)
    if args.adopt_names and do_adopt(cfg, state, any_name=True):
        do_relabel(cfg, state)
    do_preview(cfg, state, _preview_dir(cfg, args), args.only)
    return 0


def cmd_adopt_names(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    if do_adopt(cfg, state, any_name=args.all):
        do_relabel(cfg, state)
    return 0


# ── peropix: PeroPix 의 그림 가져오기 ─────────────────────────────
def do_peropix(cfg: Config, state: State, source: Path, parts: list[str], labels: dict[str, str],
               skip: Iterable[str] = (), progress=None, stop=None) -> dict[str, int]:
    """source 폴더의 그림을 inbox/<parts> 로 복사하고, 슬롯에 정해 준 표정으로 확정한다. 원본은 그대로 둔다.

    labels = {슬롯 키: 표정}. 표정을 정하지 않은 슬롯은 판별과 검수에 맡긴다.
    사람이 이미 확정했거나 제외한 이미지는 건드리지 않는다.
    """
    skip = set(skip)
    picked = [(path, slot.key) for slot in peropix.slots(source) if slot.key not in skip for path in slot.files]
    stats = {"added": 0, "same": 0, "confirmed": 0}
    wanted: dict[str, str] = {}     # 이미지 내용(해시) → 표정
    for n, (path, key) in enumerate(picked, 1):
        if stop and stop():
            break
        sha = sha256_file(path)
        item = _find_item(state, sha)
        if item is None or item.missing:
            with path.open("rb") as fh:
                status, _ = add_to_inbox(cfg, parts, path.name, fh, path.stat().st_size)
        else:
            status = "same"
        stats["same" if status == "same" else "added"] += 1
        if labels.get(key):
            wanted[sha] = normalize_label(labels[key])
        if progress:
            progress(n, len(picked))
    say(f"PeroPix 에서 가져옴: 새 그림 {stats['added']}장" + (f", 이미 있던 그림 {stats['same']}장" if stats["same"] else ""))
    do_scan(cfg, state)

    known = set(all_labels(cfg, state))
    by_label: Counter[str] = Counter()
    for sha, label in wanted.items():
        item = _find_item(state, sha)
        if item is None or item.status not in (STATUS_NEW, STATUS_AUTO):
            continue
        if label not in known:
            state.custom_labels.append(label)
            known.add(label)
        item.label, item.status = label, STATUS_CONFIRMED
        by_label[label] += 1
    state.save()
    stats["confirmed"] = sum(by_label.values())
    if by_label:
        say(f"슬롯으로 확정: {stats['confirmed']}장 (" + ", ".join(f"{l} {n}" for l, n in by_label.most_common()) + ")")
    return stats


def cmd_peropix(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    source = Path(args.folder).resolve()
    if not source.is_dir():
        say(f"폴더가 없습니다: {source}")
        return 1
    names = visible_labels(cfg, state)
    labels = {slot.key: label for slot in peropix.slots(source) if (label := peropix.match_label(slot.name, names))}
    do_peropix(cfg, state, source, inbox_parts(cfg, args.character, args.set), labels)
    do_tag(cfg, state)
    return 0


# ── meta: 생성 정보 보기 ──────────────────────────────────────────
def _print_meta(path: Path, full: bool) -> bool:
    meta = read_metadata(path)
    say(f"{path}")
    if meta is None:
        say("  생성 정보가 없습니다.")
        return False
    where = {"text": "PNG 텍스트 칸", "alpha": "알파 채널의 숨은 사본"}.get(meta.found_in, meta.found_in)
    say(f"  찾은 곳: {where}")
    say(f"  만든 도구: {meta.software or '(없음)'} / {meta.model or '(없음)'}")
    bits = [f"시드 {meta.seed}" if meta.seed is not None else "", f"스텝 {meta.steps}" if meta.steps is not None else "",
            f"스케일 {meta.scale}" if meta.scale is not None else "", meta.sampler,
            f"{meta.width}x{meta.height}" if meta.width and meta.height else ""]
    say("  " + ", ".join(b for b in bits if b))
    cut = (lambda t: t) if full else (lambda t: t if len(t) <= 300 else t[:300] + " …")
    say(f"  프롬프트: {cut(meta.prompt)}")
    for n, ch in enumerate(meta.char_prompts, start=1):
        say(f"  캐릭터 {n}: {cut(ch)}")
    if meta.negative:
        say(f"  빼는 말: {cut(meta.negative)}")
    return True


def _leftover_meta(folder: Path) -> list[tuple[Path, str]]:
    """폴더의 이미지 가운데 생성 정보가 남아 있는 것."""
    found = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if path.is_file() and path.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
            meta = read_metadata(path)
            if meta is not None:
                found.append((path, meta.found_in))
    return found


def do_meta_hosting(cfg: Config) -> dict:
    """호스팅 폴더의 이미지에 생성 정보가 남아 있는지 점검한다."""
    left = _leftover_meta(cfg.hosting_path)
    for path, where in left:
        say(f"  생성 정보가 남아 있음 ({'텍스트 칸' if where == 'text' else '알파 채널'}): {path.name}")
    if left:
        say(f"호스팅 폴더의 이미지 {len(left)}장에 생성 정보(프롬프트)가 남아 있습니다.")
        say("지우려면 emokit.toml 의 [export] strip_metadata = true 로 바꾸고 `emokit build` 를 다시 실행하세요.")
    else:
        say("호스팅 폴더의 이미지에는 생성 정보가 남아 있지 않습니다.")
    return {"ok": not left, "left": [[path.name, where] for path, where in left]}


def do_meta_summary(cfg: Config, state: State) -> dict:
    """생성 정보가 있는 이미지를 세고 out/metadata.csv 에 그림별 표를 쓴다."""
    live = state.live()
    have = [i for i in live if i.prompt_tags]
    say(f"이미지 {len(live)}장 중 생성 정보가 있는 것: {len(have)}장")
    models = []
    for (model, where), n in Counter((i.meta.get("model", ""), i.meta.get("found_in", "")) for i in have).most_common():
        say(f"  {n}장: {model or '(모델 표시 없음)'} ({'텍스트 칸' if where == 'text' else '알파 채널'})")
        models.append([n, model, where])
    result = {"ok": True, "total": len(live), "with_meta": len(have), "models": models, "csv": None}
    if not have:
        return result
    ctx = PromptContext(state)
    out = cfg.out_dir / "metadata.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "character", "set", "label", "model", "seed", "steps", "scale", "sampler", "distinct_prompt_tags"])
        for item in sorted(have, key=lambda i: (i.character, i.set_name, i.sources[:1], i.id)):
            name = item.sources[0] if item.sources else (item.library_rel or item.id)
            writer.writerow([
                name, item.character, item.set_name, item.effective_label or "", item.meta.get("model", ""),
                item.meta.get("seed", ""), item.meta.get("steps", ""), item.meta.get("scale", ""), item.meta.get("sampler", ""),
                ", ".join(t for t, _ in ctx.distinct(item)),
            ])
    rel = out.relative_to(cfg.root).as_posix()
    say(f"그림마다의 생성 정보와 '그 그림만의 프롬프트 태그'를 표로 썼습니다: {rel}")
    result["csv"] = rel
    return result


def cmd_meta(args: argparse.Namespace) -> int:
    if args.files:
        for name in args.files:
            _print_meta(Path(name), args.full)
        return 0
    cfg, state = _open(args)
    if args.hosting:
        return 0 if do_meta_hosting(cfg)["ok"] else 1
    do_meta_summary(cfg, state)
    return 0


def do_eval(cfg: Config, state: State, out: Path | None = None) -> dict:
    rows, skipped = evaluate(cfg, state)
    text = eval_markdown(rows, skipped)
    say(text)
    if out:
        atomic_write_text(out, text)
    return {
        "ok": True, "rows": [asdict(r) for r in rows], "skipped": skipped,
        "top1": sum(r.ok for r in rows), "top3": sum(1 for r in rows if r.rank is not None and r.rank <= 3),
        "plain_top1": sum(r.plain_ok for r in rows), "compare": any(r.has_prompt for r in rows),
    }


def cmd_eval(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_eval(cfg, state, Path(args.out) if args.out else None)
    return 0


# ── status ────────────────────────────────────────────────────────
def cmd_status(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    live = state.live()
    counts = Counter(i.status for i in live)
    review = sum(1 for i in live if needs_review(cfg, i))
    say(f"프로젝트: {cfg.name}  ({cfg.root})")
    say(
        f"이미지 {len(live)}장: 확정 {counts[STATUS_CONFIRMED]}, 추천 {counts[STATUS_AUTO] + counts[STATUS_NEW] - review}, "
        f"검수 필요 {review}, 제외 {counts[STATUS_EXCLUDED]}"
    )
    labels = Counter(i.label for i in live if i.status == STATUS_CONFIRMED)
    if labels:
        say("확정된 표정: " + ", ".join(f"{l} {n}" for l, n in labels.most_common()))
    lock = CodeLock.load(cfg.lock_path)
    say("번호 체계")
    for line in lock.describe():
        say(f"  {line}")
    base = resolve_base_url(cfg)
    say(f"호스팅 주소: {base.url}")
    for note in base.notes:
        say(f"  주의: {note}")
    plan = make_plan(cfg, state, lock)
    if plan.entries:
        say()
        say(coverage_md(plan))
    for e in plan.errors:
        say(f"오류: {e}")
    return 0


# ── check / verify-links ──────────────────────────────────────────
def do_check(cfg: Config, strict: bool = False) -> dict:
    errors, warnings = run_check(cfg.out_dir / "mapping.csv", cfg.hosting_path, strict=strict)
    for w in warnings:
        say(f"경고: {w}")
    for e in errors:
        say(f"오류: {e}")
    say("점검 실패" if errors else "점검 통과")
    return {"ok": not errors, "errors": list(errors), "warnings": list(warnings)}


def cmd_check(args: argparse.Namespace) -> int:
    cfg, _ = _open(args)
    return 0 if do_check(cfg, strict=args.strict)["ok"] else 1


def do_verify_links(cfg: Config) -> dict:
    mapping = cfg.out_dir / "mapping.csv"
    if not mapping.is_file():
        say("매핑 표가 없습니다. 먼저 `emokit build` 를 실행하세요.")
        return {"ok": False, "total": 0, "bad": [], "no_mapping": True}
    with mapping.open("r", encoding="utf-8-sig", newline="") as fh:
        urls = [row["url"] for row in csv.DictReader(fh) if row.get("url")]
    if not urls:
        say("확인할 주소가 없습니다.")
        return {"ok": True, "total": 0, "bad": []}
    say(f"주소 {len(urls)}개를 확인합니다…")
    bad = [(u, msg) for u, ok, msg in verify_urls(urls) if not ok]
    for url, msg in bad:
        say(f"  실패 ({msg}): {url}")
    if bad:
        say(f"{len(bad)}개가 열리지 않습니다. 아직 올리지 않았거나, CDN 반영을 기다려야 할 수 있습니다.")
    else:
        say("모든 주소가 열립니다.")
    return {"ok": not bad, "total": len(urls), "bad": [list(b) for b in bad]}


def cmd_verify_links(args: argparse.Namespace) -> int:
    cfg, _ = _open(args)
    return 0 if do_verify_links(cfg)["ok"] else 1


# ── codes ─────────────────────────────────────────────────────────
def do_rewidth(cfg: Config, emotion: int | None, set_: int | None, character: int | None) -> int:
    """자리수를 바꾼다. 부르는 쪽이 사용자의 확인을 받은 뒤에만 부른다."""
    lock = CodeLock.load(cfg.lock_path)
    try:
        lock.rewidth(emotion, set_, character)
    except CodeError as exc:
        say(f"오류: {exc}")
        return 1
    lock.save()
    say("자리수를 바꿨습니다. `emokit build` 를 실행하면 번호가 다시 매겨집니다.")
    return 0


def cmd_codes(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    lock = CodeLock.load(cfg.lock_path)
    if args.action == "show":
        for line in lock.describe():
            say(line)
        for axis, title in (("character", "캐릭터"), ("set", "세트"), ("emotion", "표정")):
            table = lock.data["index"][axis]
            if table:
                say(f"{title}: " + ", ".join(f"{k}={v}" for k, v in sorted(table.items(), key=lambda kv: kv[1])))
        return 0
    # rewidth
    if not args.yes:
        say("자리수를 바꾸면 기존 번호가 바뀌어, 이미 프롬프트에 넣은 번호가 맞지 않게 됩니다.")
        say("그래도 진행하려면 --yes 를 붙여 다시 실행하세요.")
        return 1
    return do_rewidth(cfg, args.emotion, args.set, args.character)


def do_rename_label(cfg: Config, state: State, old: str, new: str) -> int:
    old, new = normalize_label(old), normalize_label(new)
    if not old or not new or old == new:
        say("바꿀 이름과 새 이름을 올바르게 적어 주세요.")
        return 1
    changed = 0
    for item in state.items.values():
        if item.label == old:
            item.label = new
            changed += 1
        if item.auto_label == old:
            item.auto_label = new
        item.alts = [[new if l == old else l, s] for l, s in item.alts]
    state.custom_labels = list(dict.fromkeys(new if l == old else l for l in state.custom_labels))
    state.save()
    lock = CodeLock.load(cfg.lock_path)
    kept = lock.rename("emotion", old, new)
    lock.save()
    toml_path = cfg.root / CONFIG_NAME
    text = toml_path.read_text(encoding="utf-8-sig")
    header_old, header_new = f'[labels."{old}"]', f'[labels."{new}"]'
    if header_old in text and header_new not in text:
        text = text.replace(header_old, header_new)
        text = text.replace(f'fallback_label = "{old}"', f'fallback_label = "{new}"')
        atomic_write_text(toml_path, text)
        say(f"{CONFIG_NAME} 의 규칙 이름도 바꿨습니다.")
    say(f"'{old}' → '{new}': 확정 이미지 {changed}장 변경" + ("" if kept else " (이미 있는 표정과 합쳐져, 옮겨 온 이미지는 새 번호를 받습니다)"))
    say("`emokit build` 를 실행하면 파일 이름과 표에 반영됩니다.")
    return 0


def cmd_rename_label(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    return do_rename_label(cfg, state, args.old, args.new)


# ── labels export/import ──────────────────────────────────────────
LABEL_COLUMNS = ["id", "file", "character", "set", "status", "label", "auto_label", "auto_score"]


def do_export_labels(cfg: Config, state: State, path: Path | None = None) -> Path:
    path = path or cfg.out_dir / "labels.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        for item in sorted(state.live(), key=lambda i: (i.character, i.set_name, i.sources[:1], i.id)):
            writer.writerow({
                "id": item.id, "file": item.sources[0] if item.sources else (item.library_rel or ""),
                "character": item.character, "set": item.set_name, "status": item.status,
                "label": item.label or "", "auto_label": item.auto_label or "", "auto_score": item.auto_score,
            })
    say(f"라벨 표를 썼습니다: {path}")
    return path


def cmd_export_labels(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    do_export_labels(cfg, state, Path(args.file) if args.file else None)
    say("label 열을 채우거나 고친 뒤  emokit import-labels <파일>  로 다시 넣을 수 있습니다.")
    return 0


def do_import_labels(cfg: Config, state: State, path: Path) -> dict:
    if not path.is_file():
        say(f"파일이 없습니다: {path}")
        return {"ok": False, "confirmed": 0, "excluded": 0, "unknown": 0}
    known = set(all_labels(cfg, state))
    confirmed = excluded = unknown = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if "id" not in (reader.fieldnames or []):
            say("CSV 첫 줄에 id 열이 없습니다. 내보낸 라벨 표(labels.csv)의 형식을 그대로 써 주세요.")
            return {"ok": False, "confirmed": 0, "excluded": 0, "unknown": 0}
        for row in reader:
            item = state.items.get((row.get("id") or "").strip())
            if item is None:
                unknown += 1
                continue
            if (row.get("status") or "").strip() == STATUS_EXCLUDED:
                item.status = STATUS_EXCLUDED
                excluded += 1
                continue
            label = normalize_label(row.get("label") or "")
            if label:
                item.label, item.status = label, STATUS_CONFIRMED
                if label not in known:
                    state.custom_labels.append(label)
                    known.add(label)
                confirmed += 1
    state.save()
    say(f"라벨을 넣었습니다: 확정 {confirmed}장, 제외 {excluded}장" + (f", 모르는 id {unknown}행" if unknown else ""))
    return {"ok": True, "confirmed": confirmed, "excluded": excluded, "unknown": unknown}


def cmd_import_labels(args: argparse.Namespace) -> int:
    cfg, state = _open(args)
    return 0 if do_import_labels(cfg, state, Path(args.file))["ok"] else 1


# ── ci-init ───────────────────────────────────────────────────────
WORKFLOW = """\
name: emokit check

# 호스팅 폴더나 매핑 표가 바뀔 때마다, 표와 실제 파일이 서로 맞는지 점검합니다.
on:
  push:
    paths:
      - "@@HOSTING@@/**"
      - "@@MAPPING@@"
  pull_request:
    paths:
      - "@@HOSTING@@/**"
      - "@@MAPPING@@"
  workflow_dispatch:

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: 매핑 표와 호스팅 폴더 점검
        run: python3 tools/emokit_check.py --mapping "@@MAPPING@@" --hosting "@@HOSTING@@" --strict
"""


def cmd_ci_init(args: argparse.Namespace) -> int:
    cfg, _ = _open(args)
    return do_ci_init(cfg)


def do_ci_init(cfg: Config) -> int:
    git = detect_git(cfg.root)
    repo_root = git.root if git else cfg.root
    if not git:
        say("git 저장소를 찾지 못해 프로젝트 폴더를 기준으로 파일을 만듭니다.")
    try:
        hosting_rel = cfg.hosting_path.resolve().relative_to(repo_root).as_posix()
        mapping_rel = (cfg.out_dir / "mapping.csv").resolve().relative_to(repo_root).as_posix()
    except ValueError:
        say("프로젝트 폴더가 저장소 밖에 있습니다.")
        return 1
    tools = repo_root / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    src = resources.files("emokit").joinpath("check.py")
    with resources.as_file(src) as src_path:
        shutil.copyfile(src_path, tools / "emokit_check.py")
    wf = repo_root / ".github" / "workflows" / "emokit-check.yml"
    atomic_write_text(wf, WORKFLOW.replace("@@HOSTING@@", hosting_rel).replace("@@MAPPING@@", mapping_rel))
    say("만든 파일:")
    say(f"  {wf.relative_to(repo_root).as_posix()}")
    say("  tools/emokit_check.py")
    say("이 두 파일과 매핑 표, 호스팅 폴더를 커밋해 올리면 GitHub 이 올릴 때마다 자동으로 점검합니다.")
    return 0


# ── app ───────────────────────────────────────────────────────────
def cmd_app(args: argparse.Namespace) -> int:
    from .app import main as app_main

    argv: list[str] = []
    if args.project:
        argv.append(args.project)
    if args.port:
        argv += ["--port", str(args.port)]
    if args.window:
        argv += ["--window", args.window]
    if args.keep_open:
        argv.append("--keep-open")
    if args.make_shortcuts:
        argv.append("--make-shortcuts")
    return app_main(argv)


# ── 파서 ──────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emokit",
        description="챗봇 표정 이미지 정리기: 표정 판별, 이름과 번호 부여, 호스팅 사본과 프롬프트 문구 생성",
    )
    parser.add_argument("--version", action="version", version=f"emokit {__version__}")
    parser.add_argument("-C", "--project", help="프로젝트 폴더 (기본: 현재 폴더에서 위로 찾음)")
    sub = parser.add_subparsers(dest="command", metavar="<명령>")

    p = sub.add_parser("init", help="프로젝트 폴더 구조와 설정 파일을 만든다")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--name", help="프로젝트(기본 캐릭터) 이름")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("run", help="스캔 → 판별 → 검수 화면 → 정리까지 한 번에")
    p.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않는다")
    p.add_argument("--skip-review", action="store_true", help="검수 화면을 건너뛴다")
    p.add_argument("--include-auto", action="store_true", help="확신 높은 추천은 확정하지 않아도 정리에 포함")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("scan", help="inbox 의 이미지를 등록한다")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("tag", help="표정을 판별한다 (첫 실행 때 모델을 내려받음)")
    p.add_argument("--force", action="store_true", help="이미 판별한 이미지도 다시")
    p.set_defaults(func=cmd_tag)

    p = sub.add_parser("relabel", help="규칙이나 확정 내용이 바뀐 뒤 추천만 다시 계산한다")
    p.set_defaults(func=cmd_relabel)

    p = sub.add_parser("review", help="브라우저 검수 화면을 연다")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("build", help="정리본, 호스팅 사본, 매핑 표, 프롬프트 문구를 만든다")
    p.add_argument("--dry-run", action="store_true", help="무엇이 바뀌는지만 보여 준다")
    p.add_argument("--include-auto", action="store_true", help="확신 높은 추천은 확정하지 않아도 포함")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("status", help="현재 상태를 보여 준다")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("preview", help="화면 없이 확인: 스캔·판별 뒤 모아 보기 그림과 표를 만든다 (정리는 하지 않음)")
    p.add_argument("--out", help="결과 폴더 (기본: out/preview)")
    p.add_argument("--only", choices=["all", "pending", "review"], default="all", help="그림에 넣을 범위")
    p.add_argument("--adopt-names", action="store_true", help="이름이 붙은 파일을 그 이름으로 확정한 뒤 나머지를 추천")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("adopt-names", help="파일 이름이 표정 이름인 이미지를 그 표정으로 확정한다")
    p.add_argument("--all", action="store_true", help="표정 목록에 없는 이름도 새 표정으로 받아들인다")
    p.set_defaults(func=cmd_adopt_names)

    p = sub.add_parser("peropix", help="PeroPix 폴더의 그림을 inbox 로 가져온다 (슬롯 이름이 표정 이름이면 그 표정으로 확정)")
    p.add_argument("folder", help="그림이 든 폴더. 예: D:/PeroPix-App/gallery")
    p.add_argument("--character", default="", help="넣을 캐릭터 (기본: 설정의 기본 캐릭터)")
    p.add_argument("--set", default="", help="넣을 세트 (기본: 설정의 기본 세트)")
    p.set_defaults(func=cmd_peropix)

    p = sub.add_parser("meta", help="이미지에 들어 있는 생성 정보(NovelAI 프롬프트 등)를 본다")
    p.add_argument("files", nargs="*", help="볼 이미지 파일. 비우면 프로젝트 전체를 요약한다")
    p.add_argument("--full", action="store_true", help="프롬프트를 줄이지 않고 모두 보여 준다")
    p.add_argument("--hosting", action="store_true", help="호스팅 폴더의 이미지에 생성 정보가 남아 있는지 점검한다")
    p.set_defaults(func=cmd_meta)

    p = sub.add_parser("sheet", help="이미 판별한 결과로 모아 보기 그림과 표만 다시 만든다")
    p.add_argument("--out", help="결과 폴더 (기본: out/preview)")
    p.add_argument("--only", choices=["all", "pending", "review"], default="all")
    p.set_defaults(func=cmd_sheet)

    p = sub.add_parser("eval", help="이름을 붙여 둔 이미지를 정답으로 삼아 판별 정확도를 잰다")
    p.add_argument("--out", help="결과를 쓸 마크다운 파일")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("check", help="매핑 표와 호스팅 폴더가 맞는지 점검한다")
    p.add_argument("--strict", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("verify-links", help="올린 뒤 주소가 실제로 열리는지 확인한다")
    p.set_defaults(func=cmd_verify_links)

    p = sub.add_parser("codes", help="번호 체계를 보거나 자리수를 바꾼다")
    p.add_argument("action", choices=["show", "rewidth"])
    p.add_argument("--emotion", type=int)
    p.add_argument("--set", type=int)
    p.add_argument("--character", type=int)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_codes)

    p = sub.add_parser("rename-label", help="표정 이름을 바꾼다 (번호는 유지)")
    p.add_argument("old")
    p.add_argument("new")
    p.set_defaults(func=cmd_rename_label)

    p = sub.add_parser("export-labels", help="라벨을 CSV 로 내보낸다")
    p.add_argument("file", nargs="?")
    p.set_defaults(func=cmd_export_labels)

    p = sub.add_parser("import-labels", help="CSV 의 label 열을 확정 라벨로 넣는다")
    p.add_argument("file")
    p.set_defaults(func=cmd_import_labels)

    p = sub.add_parser("ci-init", help="GitHub 자동 점검 파일을 저장소에 넣는다")
    p.set_defaults(func=cmd_ci_init)

    p = sub.add_parser("app", help="명령 창 대신 앱 창으로 연다")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--window", choices=["auto", "default", "none"], default=None,
                   help="auto = Edge/Chrome 앱 창, default = 기본 브라우저, none = 창을 열지 않음")
    p.add_argument("--keep-open", action="store_true", help="창을 모두 닫아도 끄지 않는다")
    p.add_argument("--make-shortcuts", action="store_true", help="바탕화면과 시작 메뉴에 바로가기를 만든다")
    p.set_defaults(func=cmd_app)
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except (ConfigError, TaggerError, CodeError) as exc:
        say(f"오류: {exc}")
        return 1
    except KeyboardInterrupt:
        say("\n중단했습니다.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
