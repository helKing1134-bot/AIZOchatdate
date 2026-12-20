"""매핑 표, 프롬프트 문구, 보고서를 만든다."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from urllib.parse import quote

from .build import Entry, Plan
from .config import Config
from .hosting import BaseUrl, resolve_base_url
from .state import atomic_write_text

MAPPING_COLUMNS = ["code", "character", "set", "label", "variant", "library_file", "hosting_file", "url"]
CODE_SLOT = "{번호}"
FILE_SLOT = "{파일}"


def entry_url(base: BaseUrl, e: Entry) -> str:
    return f"{base.url}/{quote(e.hosting_name)}"


def mapping_rows(plan: Plan, base: BaseUrl) -> list[dict[str, str]]:
    return [
        {
            "code": e.code, "character": e.character, "set": e.set_name, "label": e.label,
            "variant": str(e.variant), "library_file": e.library_rel,
            "hosting_file": e.hosting_name, "url": entry_url(base, e),
        }
        for e in plan.entries
    ]


def mapping_csv(rows: list[dict[str, str]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=MAPPING_COLUMNS, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _groups(plan: Plan) -> list[tuple[str, str, list[Entry]]]:
    """(캐릭터, 세트, 항목들) 을 번호 순서대로."""
    out: list[tuple[str, str, list[Entry]]] = []
    for e in plan.entries:
        if out and out[-1][0] == e.character and out[-1][1] == e.set_name:
            out[-1][2].append(e)
        else:
            out.append((e.character, e.set_name, [e]))
    return out


def _label_codes(entries: list[Entry], by_file: bool) -> list[tuple[str, list[str]]]:
    table: dict[str, list[str]] = {}
    for e in entries:
        table.setdefault(e.label, []).append(e.hosting_name if by_file else e.code)
    return list(table.items())


def _pairs(items: list[tuple[str, list[str]]]) -> str:
    return ", ".join(f"{label}={'|'.join(codes)}" for label, codes in items)


def choose_style(cfg: Config, plan: Plan) -> str:
    """table = 번호를 전부 적는다, rule = 계산 규칙으로 적는다."""
    scheme = (plan.lock.scheme if plan.lock else None) or {}
    groups = _groups(plan)
    can_rule = (
        scheme.get("type") == "positional"
        and plan.export_ext is not None
        and len(groups) >= 2
        and all(e.variant == 0 for e in plan.entries)
    )
    if cfg.prompt_style == "table" or not can_rule:
        return "table"
    if cfg.prompt_style == "rule":
        return "rule"
    label_sets = [frozenset(e.label for e in g[2]) for g in groups]
    return "rule" if all(s == label_sets[0] for s in label_sets) else "table"


def _by_kind(cfg: Config, items: list[tuple[str, list[str]]]) -> tuple[list, list]:
    """(감정 표정들, 장면 컷들) 로 나눈다. 순서는 그대로."""
    emotion = [x for x in items if cfg.label_kind(x[0]) != "scene"]
    scene = [x for x in items if cfg.label_kind(x[0]) == "scene"]
    return emotion, scene


def prompt_block(cfg: Config, plan: Plan, base: BaseUrl) -> str:
    """프롬프트에 그대로 붙여 넣을 문구.

    표정마다 종류(감정 표정 / 장면 컷)와 설명을 적어 두었으면, 번호를 두 묶음으로 나누고 설명을 붙인다.
    둘 다 없으면 예전과 똑같은 문구를 만든다.
    """
    if not plan.entries:
        return "(정리된 이미지가 없습니다)"
    by_file = plan.export_ext is None
    slot = FILE_SLOT if by_file else CODE_SLOT
    url_pattern = f"{base.url}/{slot}" + ("" if by_file else f".{plan.export_ext}")
    image_line = cfg.image_syntax.replace("{url}", url_pattern)
    what = "파일 이름" if by_file else "번호"
    what_obj, what_subj, what_topic = ("파일 이름을", "파일 이름이", "파일 이름은") if by_file else ("번호를", "번호가", "번호는")
    groups = _groups(plan)
    multi_char = len({g[0] for g in groups}) > 1
    has_variants = any(e.variant > 0 for e in plan.entries)
    style = choose_style(cfg, plan)
    in_plan = list(dict.fromkeys(e.label for e in plan.entries))
    scenes = [l for l in in_plan if cfg.label_kind(l) == "scene"]
    emotions = [l for l in in_plan if cfg.label_kind(l) != "scene"]
    split = bool(scenes)

    if not split:
        first = f"응답할 때마다 지금 감정에 가장 가까운 표정 하나를 고르고, 아래 형식의 {slot} 자리에 그 표정의 {what_obj} 넣어 한 번만 출력한다."
        how = []
    elif emotions:
        first = f"응답할 때마다 아래에서 하나를 골라, 아래 형식의 {slot} 자리에 그 {what_obj} 넣어 한 번만 출력한다."
        how = ["응답이 '장면 컷'에 해당하는 장면을 그리면 그 장면 컷을 고르고, 그렇지 않으면 지금 감정에 가장 가까운 '감정 표정'을 고른다."]
    else:
        first = f"응답이 그리는 장면에 가장 맞는 장면 컷 하나를 골라, 아래 형식의 {slot} 자리에 그 {what_obj} 넣어 한 번만 출력한다."
        how = []
    lines = ["[표정 이미지 규칙]", first, *how, image_line, ""]
    if style == "rule":
        scheme = plan.lock.scheme  # type: ignore[union-attr]
        idx = plan.lock.data["index"]  # type: ignore[union-attr]
        we, ws = scheme["emotion_width"], scheme["set_width"]
        set_mul, char_mul = 10 ** we, 10 ** (we + ws)
        sets = list(dict.fromkeys(g[1] for g in groups))
        chars = list(dict.fromkeys(g[0] for g in groups))
        labels = list(dict.fromkeys(e.label for e in plan.entries))
        parts = []
        if multi_char:
            parts.append(f"캐릭터 번호 × {char_mul}")
        if len(sets) > 1:
            parts.append(f"세트 번호 × {set_mul}")
        parts.append("표정 번호")
        lines.append(f"{slot} = " + " + ".join(parts))
        if multi_char:
            lines.append("캐릭터 번호: " + ", ".join(f"{c}={idx['character'][c]}" for c in chars))
        if len(sets) > 1:
            lines.append("세트 번호: " + ", ".join(f"{s}={idx['set'][s]}" for s in sets))
        if split:
            if emotions:
                lines.append("감정 표정 번호: " + ", ".join(f"{l}={idx['emotion'][l]}" for l in labels if l in emotions))
            lines.append("장면 컷 번호: " + ", ".join(f"{l}={idx['emotion'][l]}" for l in labels if l in scenes))
        else:
            lines.append("표정 번호: " + ", ".join(f"{l}={idx['emotion'][l]}" for l in labels))
        sample = plan.entries[-1]
        lines.append(f"예: {sample.character + '의 ' if multi_char else ''}{sample.set_name} 세트의 {sample.label} → {sample.code}")
        present = {(e.character, e.set_name, e.label) for e in plan.entries}
        holes = [
            f"{c + ' / ' if multi_char else ''}{s}의 {l}"
            for c, s, _ in groups for l in labels if (c, s, l) not in present
        ]
        if holes:
            lines.append("다음 조합은 이미지가 없으므로 쓰지 않는다: " + ", ".join(holes))
    elif len(groups) == 1:
        if split:
            emotion_items, scene_items = _by_kind(cfg, _label_codes(groups[0][2], by_file))
            if emotion_items:
                lines.append(f"감정 표정 {what}:")
                lines.append(_pairs(emotion_items))
            lines.append(f"장면 컷 {what}:")
            lines.append(_pairs(scene_items))
        else:
            lines.append(f"표정 {what}:")
            lines.append(_pairs(_label_codes(groups[0][2], by_file)))
    else:
        where = f"지금의 {'캐릭터와 ' if multi_char else ''}세트에 해당하는 줄에서만 고른다"
        if split:
            for title, pick in (("감정 표정", 0), ("장면 컷", 1)):
                rows = []
                for character, set_name, entries in groups:
                    part = _by_kind(cfg, _label_codes(entries, by_file))[pick]
                    if part:
                        head = f"{character} / {set_name}" if multi_char else set_name
                        rows.append(f"- {head}: {_pairs(part)}")
                if rows:
                    lines.append(f"{title} {what} ({where}):")
                    lines += rows
        else:
            lines.append(f"표정 {what} ({where}):")
            for character, set_name, entries in groups:
                head = f"{character} / {set_name}" if multi_char else set_name
                lines.append(f"- {head}: {_pairs(_label_codes(entries, by_file))}")
    described = [(l, cfg.label_description(l)) for l in in_plan if cfg.label_description(l)]
    if described:
        lines.append("")
        lines.append("표정 설명 (이럴 때 고른다):")
        lines += [f"- {l}: {d}" for l, d in described]
    lines.append("")
    if has_variants and style == "table":
        lines.append(f"{what_subj} | 로 여러 개 적혀 있으면 그중 하나를 골라 쓴다.")
    lines.append(f"위에 없는 {what_topic} 쓰지 않는다.")
    return "\n".join(lines)


def prompt_snippet_md(cfg: Config, plan: Plan, base: BaseUrl) -> str:
    block = prompt_block(cfg, plan, base)
    out = [
        "# 프롬프트에 붙일 문구",
        "",
        "아래 블록을 복사해 프롬프트에 넣으세요. 문장은 쓰는 플랫폼과 캐릭터에 맞게 고쳐도 됩니다.",
        "주소 틀과 번호 표만 그대로 두면 됩니다.",
        "",
        "```text",
        block,
        "```",
        "",
        f"- 길이: {len(block)}자",
        f"- 이미지 수: {len(plan.entries)}장",
        f"- 주소 틀: `{base.url}/…`",
    ]
    for note in base.notes:
        out.append(f"- 주의: {note}")
    return "\n".join(out) + "\n"


def mapping_md(plan: Plan, base: BaseUrl) -> str:
    out = ["# 번호 매핑 표", ""]
    for character, set_name, entries in _groups(plan):
        out += [f"## {character} / {set_name}", "", "| 번호 | 표정 | 변형 | 정리본 | 호스팅 파일 |", "|---:|---|---:|---|---|"]
        for e in entries:
            variant = "" if e.variant == 0 else str(e.variant + 1)
            out.append(f"| {e.code} | {e.label} | {variant} | {e.library_rel} | [{e.hosting_name}]({entry_url(base, e)}) |")
        out.append("")
    return "\n".join(out)


def coverage_md(plan: Plan) -> str:
    """표정 × (캐릭터/세트) 표. 칸의 숫자는 이미지 장수."""
    groups = _groups(plan)
    if not groups:
        return ""
    order = plan.lock.data["index"]["emotion"] if plan.lock else {}
    labels = sorted(dict.fromkeys(e.label for e in plan.entries), key=lambda l: order.get(l, 0))
    heads = [f"{c}/{s}" for c, s, _ in groups]
    counts = {(c, s): {} for c, s, _ in groups}
    for c, s, entries in groups:
        for e in entries:
            counts[(c, s)][e.label] = counts[(c, s)].get(e.label, 0) + 1
    out = ["| 표정 | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(heads)]
    for label in labels:
        cells = [str(counts[(c, s)].get(label, "")) or "·" for c, s, _ in groups]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def report_md(cfg: Config, plan: Plan, base: BaseUrl, stats: dict[str, int] | None) -> str:
    out = [f"# 정리 보고서: {cfg.name}", ""]
    out.append(f"- 정리된 이미지: {len(plan.entries)}장")
    if plan.unconfirmed:
        out.append(f"- 확정되지 않아 건너뜀: {plan.unconfirmed}장")
    if plan.excluded:
        out.append(f"- 제외됨: {plan.excluded}장")
    if plan.missing:
        out.append(f"- 파일 없음: {len(plan.missing)}장")
    if stats:
        out.append(
            f"- 이번 실행: 정리본 {stats['library_written']}개 기록, {stats['library_removed']}개 삭제 / "
            f"호스팅 {stats['hosting_written']}개 기록, {stats['hosting_removed']}개 삭제"
        )
    out += ["", "## 번호 체계", ""]
    if plan.lock:
        out += [f"- {line}" for line in plan.lock.describe()]
    out += ["", "## 표정 보유 현황", "", coverage_md(plan) or "(없음)", ""]
    notes = plan.warnings + base.notes
    if notes:
        out += ["## 확인할 점", ""] + [f"- {w}" for w in notes] + [""]
    return "\n".join(out)


def write_outputs(cfg: Config, plan: Plan, stats: dict[str, int] | None = None) -> list[Path]:
    """out 폴더에 결과 파일을 쓴다."""
    base = resolve_base_url(cfg)
    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = mapping_rows(plan, base)
    files = {
        "mapping.csv": ("utf-8-sig", mapping_csv(rows)),          # BOM: 엑셀에서 한글이 깨지지 않게
        "mapping.md": ("utf-8", mapping_md(plan, base)),
        "prompt_snippet.md": ("utf-8", prompt_snippet_md(cfg, plan, base)),
        "report.md": ("utf-8", report_md(cfg, plan, base, stats)),
        "codes.json": ("utf-8", json.dumps({
            "base_url": base.url,
            "scheme": plan.lock.scheme if plan.lock else None,
            "entries": rows,
        }, ensure_ascii=False, indent=1) + "\n"),
    }
    written = []
    for name, (encoding, text) in files.items():
        path = out_dir / name
        atomic_write_text(path, text, encoding=encoding)
        written.append(path)
    return written
