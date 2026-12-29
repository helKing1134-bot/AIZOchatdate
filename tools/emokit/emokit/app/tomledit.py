"""emokit.toml 을 고치되, 사용자가 적어 둔 주석과 줄 배치는 그대로 두는 작은 편집기.

TOML 전체를 다시 쓰면 주석이 사라지므로, 바꿀 줄만 찾아 값 부분만 바꾼다.
결과는 늘 tomllib 과 parse_config 로 다시 읽어 검사한 뒤에만 저장한다(save_config).
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 전용
    import tomli as tomllib

from ..config import CONFIG_NAME, Config, ConfigError, LabelRule, parse_config
from ..state import atomic_write_text

BACKUP_KEEP = 20
_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


class EditError(Exception):
    """고친 결과가 올바른 설정이 아닐 때."""


# ── 값 → TOML 표기 ────────────────────────────────────────────────
def quote(text: str) -> str:
    out = []
    for ch in str(text):
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def key_text(key: str) -> str:
    return key if _BARE.match(key) else quote(key)


def literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EditError("숫자가 올바르지 않습니다.")
        text = repr(round(value, 6))
        return text
    if isinstance(value, str):
        return quote(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        return "{ " + ", ".join(f"{key_text(str(k))} = {literal(v)}" for k, v in value.items()) + " }"
    raise EditError(f"설정 파일에 쓸 수 없는 값입니다: {value!r}")


# ── 머리줄([표]) 읽기 ──────────────────────────────────────────────
def _parse_key_path(text: str) -> tuple[str, ...] | None:
    """'labels."웃음"' → ('labels', '웃음'). 알아볼 수 없으면 None."""
    parts: list[str] = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i] in " \t":
            i += 1
        if i >= n:
            return None
        ch = text[i]
        if ch == '"':
            j, buf = i + 1, []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    esc = text[j + 1]
                    buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(esc, esc))
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            if j >= n:
                return None
            parts.append("".join(buf))
            i = j + 1
        elif ch == "'":
            j = text.find("'", i + 1)
            if j < 0:
                return None
            parts.append(text[i + 1:j])
            i = j + 1
        else:
            m = re.match(r"[A-Za-z0-9_-]+", text[i:])
            if not m:
                return None
            parts.append(m.group(0))
            i += m.end()
        while i < n and text[i] in " \t":
            i += 1
        if i < n:
            if text[i] != ".":
                return None
            i += 1
    return tuple(parts)


def header_of(line: str) -> tuple[tuple[str, ...], bool] | None:
    """머리줄이면 (키 경로, [[배열 표]] 인가). 아니면 None."""
    body = _strip_comment(line).strip()
    if body.startswith("[[") and body.endswith("]]"):
        path = _parse_key_path(body[2:-2])
        return (path, True) if path else None
    if body.startswith("[") and body.endswith("]"):
        path = _parse_key_path(body[1:-1])
        return (path, False) if path else None
    return None


def _strip_comment(line: str) -> str:
    """문자열 밖의 # 부터 끝까지를 뗀다."""
    quote_ch = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote_ch:
            if ch == "\\" and quote_ch == '"':
                i += 2
                continue
            if ch == quote_ch:
                quote_ch = None
        elif ch in "\"'":
            quote_ch = ch
        elif ch == "#":
            return line[:i]
        i += 1
    return line


def _sections(lines: list[str]) -> list[tuple[tuple[str, ...] | None, int, int]]:
    """(표 경로, 머리줄 번호, 다음 머리줄 번호). 첫 머리줄 앞은 경로 None."""
    heads = [(i, header_of(line)) for i, line in enumerate(lines)]
    heads = [(i, h) for i, h in heads if h is not None]
    out: list[tuple[tuple[str, ...] | None, int, int]] = []
    first = heads[0][0] if heads else len(lines)
    out.append((None, -1, first))
    for k, (i, (path, is_array)) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        out.append((None if is_array else path, i, end))
    return out


def _find_section(lines: list[str], path: tuple[str, ...]) -> tuple[int, int] | None:
    for p, start, end in _sections(lines):
        if p == path:
            return start, end
    return None


def _content_end(lines: list[str], start: int, end: int) -> int:
    """표 안에서 마지막 '내용 줄' 다음 번호. 표 끝의 빈 줄과 다음 표를 위한 주석은 표에 넣지 않는다."""
    last = start
    for i in range(start + 1, end):
        stripped = lines[i].strip()
        if stripped and not stripped.startswith("#"):
            last = i
    return last + 1


def _value_span(line: str, eq: int) -> tuple[int, int, int]:
    """'key = value  # 주석' 에서 (값 시작, 값 끝, 이 값이 끝나는 데 필요한 괄호 깊이)."""
    i = eq + 1
    while i < len(line) and line[i] in " \t":
        i += 1
    start = i
    depth = 0
    quote_ch = None
    last_non_space = start
    while i < len(line):
        ch = line[i]
        if quote_ch:
            if ch == "\\" and quote_ch == '"':
                i += 2
                last_non_space = i
                continue
            if ch == quote_ch:
                quote_ch = None
            last_non_space = i + 1
        elif ch in "\"'":
            quote_ch = ch
            last_non_space = i + 1
        elif ch == "#":
            break
        elif ch in "[{":
            depth += 1
            last_non_space = i + 1
        elif ch in "]}":
            depth -= 1
            last_non_space = i + 1
        elif ch in "\r\n":
            break
        elif ch not in " \t":
            last_non_space = i + 1
        i += 1
    return start, last_non_space, depth


def set_value(text: str, section: str, key: str, value: Any) -> str:
    """[section] 의 key 값을 value 로 바꾼다. 줄 끝 주석은 둔다. 없으면 추가한다."""
    path = tuple(section.split("."))
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += "\n"
    new_value = literal(value)
    found = _find_section(lines, path)
    if found is None:
        tail = "" if not lines or lines[-1].strip() == "" else "\n"
        return "".join(lines) + f"{tail}[{section}]\n{key_text(key)} = {new_value}\n"
    start, end = found
    key_re = re.compile(r"^\s*(" + re.escape(key) + r'|"' + re.escape(key) + r'")\s*=')
    for i in range(start + 1, end):
        m = key_re.match(lines[i])
        if not m:
            continue
        line = lines[i]
        eq = line.index("=", m.start(1))
        vstart, vend, depth = _value_span(line, eq)
        if depth > 0:
            # 여러 줄에 걸친 배열: 닫힐 때까지의 줄을 하나로 바꾼다
            j = i + 1
            while j < end and depth > 0:
                for ch in _strip_comment(lines[j]):
                    if ch in "[{":
                        depth += 1
                    elif ch in "]}":
                        depth -= 1
                j += 1
            ending = "\n"
            lines[i:j] = [line[:vstart] + new_value + ending]
        else:
            lines[i] = line[:vstart] + new_value + line[vend:]
        return "".join(lines)
    insert_at = _content_end(lines, start, end)
    lines.insert(insert_at, f"{key_text(key)} = {new_value}\n")
    return "".join(lines)


# ── 표정 규칙 블록 ────────────────────────────────────────────────
def label_block(rule: LabelRule) -> str:
    lines = [f"[labels.{quote(rule.name)}]\n"]
    if rule.kind != "emotion":
        lines.append(f"kind = {quote(rule.kind)}\n")
    if rule.description:
        lines.append(f"description = {quote(rule.description)}\n")
    if rule.hidden:
        lines.append("hidden = true\n")
    lines += [f"any = {literal(rule.any)}\n", f"not = {literal(rule.not_)}\n"]
    if rule.words:
        lines.append(f"words = {literal(rule.words)}\n")
    return "".join(lines)


def set_label_rule(text: str, rule: LabelRule) -> str:
    """[labels."이름"] 블록을 통째로 바꾼다. 없으면 파일 끝에 붙인다(새 표정은 번호를 나중에 받는다)."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += "\n"
    found = _find_section(lines, ("labels", rule.name))
    block = label_block(rule)
    if found is None:
        tail = "" if not lines or lines[-1].strip() == "" else "\n"
        return "".join(lines) + tail + block
    start, end = found
    stop = _content_end(lines, start, end)
    lines[start:stop] = [block]
    return "".join(lines)


def remove_label_rule(text: str, name: str) -> str:
    lines = text.splitlines(keepends=True)
    found = _find_section(lines, ("labels", name))
    if found is None:
        raise EditError(f"'{name}' 의 규칙이 설정 파일에 없습니다.")
    start, end = found
    stop = _content_end(lines, start, end)
    # 블록 뒤의 빈 줄 하나도 함께 지워 빈 줄이 겹치지 않게 한다
    if stop < len(lines) and lines[stop].strip() == "" and (start == 0 or lines[start - 1].strip() == ""):
        stop += 1
    del lines[start:stop]
    return "".join(lines)


def _label_blocks(lines: list[str]) -> list[tuple[str, int, int]]:
    """[labels."이름"] 블록들: (이름, 머리줄 번호, 내용 끝 다음 번호)."""
    out = []
    for path, start, end in _sections(lines):
        if path is not None and len(path) == 2 and path[0] == "labels":
            out.append((path[1], start, _content_end(lines, start, end)))
    return out


def reorder_labels(text: str, order: list[str], rules: dict[str, LabelRule]) -> str:
    """표정 블록을 order 순서로 다시 늘어놓는다.

    - 이미 있는 블록은 글자 그대로 옮긴다(블록 안의 주석도 지킴).
    - 블록이 없는 표정(검수 화면에서 새로 만든 표정)은 rules 로 새 블록을 만든다.
    - order 에 없는 기존 블록은 맨 뒤에 원래 순서대로 둔다.
    - 표정 블록이 아닌 내용(다른 표, 주석)은 건드리지 않는다.
    """
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += "\n"
    blocks = _label_blocks(lines)
    existing: dict[str, str] = {}
    drop: set[int] = set()
    for name, start, stop in blocks:
        existing[name] = "".join(lines[start:stop])
        stop2 = stop
        while stop2 < len(lines) and lines[stop2].strip() == "":   # 블록 사이의 빈 줄도 함께 걷어 낸다
            stop2 += 1
        drop.update(range(start, stop2))
    first = blocks[0][1] if blocks else len(lines)
    kept = [line for i, line in enumerate(lines) if i not in drop]
    insert_at = sum(1 for i in range(min(first, len(lines))) if i not in drop)
    names = list(dict.fromkeys(order)) + [n for n, _, _ in blocks if n not in order]
    chunks = []
    for name in names:
        if name in existing:
            chunks.append(existing[name].rstrip("\n") + "\n")
        elif name in rules:
            chunks.append(label_block(rules[name]))
    body = "\n".join(chunks)
    if insert_at > 0 and kept[insert_at - 1].strip() != "":
        body = "\n" + body
    if insert_at < len(kept):
        body += "\n"
    kept[insert_at:insert_at] = [body]
    return "".join(kept)


def parse_weights(raw: Any, where: str) -> dict[str, float]:
    """화면에서 온 {태그: 가중치} 를 검사한다."""
    if raw in (None, ""):
        return {}
    if not isinstance(raw, dict):
        raise EditError(f"{where} 형식이 올바르지 않습니다.")
    out: dict[str, float] = {}
    for tag, weight in raw.items():
        tag = str(tag).strip()
        if not tag:
            continue
        try:
            w = float(weight)
        except (TypeError, ValueError):
            raise EditError(f"{where} 의 '{tag}' 가중치가 숫자가 아닙니다.") from None
        if not 0.0 <= w <= 1.0:
            raise EditError(f"{where} 의 '{tag}' 가중치는 0 에서 1 사이여야 합니다.")
        out[tag] = round(w, 3)
    return out


# ── 검사와 저장 ───────────────────────────────────────────────────
def validate(root: Path, text: str) -> Config:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise EditError(f"문법 오류: {exc}") from None
    try:
        return parse_config(root, data)
    except ConfigError as exc:
        raise EditError(str(exc)) from None
    except (TypeError, ValueError) as exc:
        raise EditError(f"값이 올바르지 않습니다: {exc}") from None


def read_config_text(root: Path) -> str:
    return (root / CONFIG_NAME).read_text(encoding="utf-8-sig")


def save_config(root: Path, text: str) -> Config:
    """검사를 통과한 경우에만, 이전 파일을 .emokit/backup 에 남기고 저장한다."""
    cfg = validate(root, text)
    path = root / CONFIG_NAME
    if path.is_file():
        backup_dir = root / ".emokit" / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = backup_dir / f"emokit-{stamp}.toml"
        n = 2
        while dest.exists():
            dest = backup_dir / f"emokit-{stamp}-{n}.toml"
            n += 1
        dest.write_bytes(path.read_bytes())
        olds = sorted(backup_dir.glob("emokit-*.toml"), key=lambda p: p.stat().st_mtime)
        for old in olds[:-BACKUP_KEEP]:
            old.unlink(missing_ok=True)
    atomic_write_text(path, text)
    return cfg
