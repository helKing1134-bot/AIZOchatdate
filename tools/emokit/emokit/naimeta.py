"""NovelAI 가 만든 이미지에 들어 있는 생성 정보(메타데이터) 읽기.

NovelAI 는 생성 정보를 두 군데에 넣는다.
  1. PNG 의 텍스트 칸: Software, Source, Description(프롬프트), Comment(JSON)
  2. 투명도(알파) 채널의 맨 아래 비트: 텍스트 칸이 지워져도 남는 숨은 사본
     ("stealth_pngcomp" 표식 + 길이 + gzip 으로 압축한 JSON, 위에서 아래로 한 열씩 읽는다)

프롬프트는 쉼표로 나뉜 태그 목록이고, 표정을 가리키는 태그(smile, bored …)가 들어 있는 경우가 많다.
그림을 보고 추측하는 것보다 "이렇게 그려 달라"고 적은 말이 더 믿을 만하므로, 판별에 함께 쓴다.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

STEALTH_MAGIC = b"stealth_pngcomp"
STEALTH_MAGIC_PLAIN = b"stealth_pnginfo"
MAX_STEALTH_BYTES = 4 * 1024 * 1024


@dataclass
class NaiMeta:
    found_in: str = ""                 # "text" = PNG 텍스트 칸, "alpha" = 알파 채널의 숨은 사본
    software: str = ""
    model: str = ""                    # Source 칸. 예: "NovelAI Diffusion V4.5 …"
    prompt: str = ""                   # 기본 프롬프트
    char_prompts: list[str] = field(default_factory=list)   # 캐릭터별 프롬프트 (V4 이후)
    negative: str = ""
    seed: int | None = None
    steps: int | None = None
    scale: float | None = None
    sampler: str = ""
    width: int | None = None
    height: int | None = None

    @property
    def is_novelai(self) -> bool:
        return "novelai" in self.software.lower() or "novelai" in self.model.lower()

    @property
    def all_prompts(self) -> list[str]:
        return [p for p in [self.prompt, *self.char_prompts] if p]

    def summary(self) -> dict[str, Any]:
        """상태 파일에 남길 간단한 요약."""
        out: dict[str, Any] = {"found_in": self.found_in, "model": self.model}
        for key in ("seed", "steps", "scale", "sampler"):
            value = getattr(self, key)
            if value not in (None, ""):
                out[key] = value
        return out


# ── 숨은 사본(알파 채널) ─────────────────────────────────────────
def _alpha_bits(im: Image.Image):
    """알파 채널의 맨 아래 비트를 '열 단위(위→아래, 왼→오른)'로 늘어놓은 배열. 알파가 없으면 None."""
    import numpy as np

    if im.mode != "RGBA":
        return None
    alpha = np.asarray(im.getchannel("A"), dtype=np.uint8)
    return (alpha & 1).T.reshape(-1)


def _stealth_payload_bits(bits) -> tuple[bytes, int] | None:
    """(압축된 내용, 표식부터 내용 끝까지의 비트 수). 숨은 사본이 없으면 None."""
    import numpy as np

    head = len(STEALTH_MAGIC) * 8
    if bits is None or bits.size < head + 32:
        return None
    magic = np.packbits(bits[:head]).tobytes()
    if magic not in (STEALTH_MAGIC, STEALTH_MAGIC_PLAIN):
        return None
    length_bits = int.from_bytes(np.packbits(bits[head:head + 32]).tobytes(), "big")
    if length_bits <= 0 or length_bits > MAX_STEALTH_BYTES * 8 or head + 32 + length_bits > bits.size:
        return None
    payload = np.packbits(bits[head + 32:head + 32 + length_bits]).tobytes()
    if magic == STEALTH_MAGIC_PLAIN:
        payload = gzip.compress(payload)   # 아래에서 한 가지 방식으로 풀 수 있게 맞춘다
    return payload, head + 32 + length_bits


def read_stealth(im: Image.Image) -> dict[str, Any] | None:
    """알파 채널에 숨은 생성 정보를 읽는다."""
    try:
        found = _stealth_payload_bits(_alpha_bits(im))
        if found is None:
            return None
        data = json.loads(gzip.decompress(found[0]).decode("utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, EOFError, UnicodeDecodeError):
        return None


def scrub_stealth(im: Image.Image) -> Image.Image:
    """알파 채널에 숨은 생성 정보를 지운 그림을 돌려준다. 없으면 그대로 돌려준다.

    숨은 사본이 차지한 픽셀의 알파 맨 아래 비트만 고친다(불투명은 255, 투명은 0 으로). 눈에 보이는 차이는 없다.
    """
    import numpy as np

    bits = _alpha_bits(im)
    found = _stealth_payload_bits(bits)
    if found is None:
        return im
    used = found[1]
    arr = np.array(im)                              # (높이, 너비, 4)
    alpha = arr[:, :, 3].T.reshape(-1).copy()       # 열 단위로 늘어놓기
    alpha[:used] = (alpha[:used] & 0xFE) | (alpha[:used] >> 7)
    arr[:, :, 3] = alpha.reshape(arr.shape[1], arr.shape[0]).T
    return Image.fromarray(arr, "RGBA")


# ── 읽기 ─────────────────────────────────────────────────────────
def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _num(value: Any, kind):
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def meta_from_fields(fields: dict[str, Any], found_in: str) -> NaiMeta | None:
    """텍스트 칸(또는 숨은 사본)의 내용에서 필요한 값만 뽑는다."""
    comment = _as_dict(fields.get("Comment"))
    software = str(fields.get("Software") or "")
    source = str(fields.get("Source") or "")
    prompt = str(comment.get("prompt") or fields.get("Description") or "")
    if not prompt and not comment:
        return None
    meta = NaiMeta(found_in=found_in, software=software, model=source, prompt=prompt)
    v4 = _as_dict(comment.get("v4_prompt")).get("caption")
    if isinstance(v4, dict):
        base = v4.get("base_caption")
        if isinstance(base, str) and base:
            meta.prompt = base
        for ch in v4.get("char_captions") or []:
            if isinstance(ch, dict) and isinstance(ch.get("char_caption"), str) and ch["char_caption"]:
                meta.char_prompts.append(ch["char_caption"])
    negative = comment.get("uc")
    v4neg = _as_dict(comment.get("v4_negative_prompt")).get("caption")
    if isinstance(v4neg, dict) and isinstance(v4neg.get("base_caption"), str):
        negative = v4neg["base_caption"] or negative
    meta.negative = str(negative or "")
    meta.seed = _num(comment.get("seed"), int)
    meta.steps = _num(comment.get("steps"), int)
    meta.scale = _num(comment.get("scale"), float)
    meta.sampler = str(comment.get("sampler") or "")
    meta.width = _num(comment.get("width"), int)
    meta.height = _num(comment.get("height"), int)
    return meta


def read_metadata(path: Path) -> NaiMeta | None:
    """이미지에서 NovelAI 생성 정보를 읽는다. 없으면 None."""
    try:
        with Image.open(path) as im:
            info = {k: v for k, v in im.info.items() if isinstance(k, str) and isinstance(v, str)}
            meta = meta_from_fields(info, "text") if ("Comment" in info or "Description" in info) else None
            if meta is not None:
                return meta
            if im.format == "PNG" or im.mode == "RGBA":
                rgba = im if im.mode == "RGBA" else None
                if rgba is not None:
                    rgba.load()
                    hidden = read_stealth(rgba)
                    if hidden:
                        return meta_from_fields(hidden, "alpha")
    except (OSError, ValueError):
        return None
    return None


# ── 프롬프트 → 태그 ──────────────────────────────────────────────
_WEIGHT_OPEN = re.compile(r"(-?\d+(?:\.\d+)?)::")


def _split_weighted(prompt: str) -> list[tuple[str, float]]:
    """'1.3::a, b::, c' 꼴의 숫자 강조를 풀어 (조각, 배수) 목록으로 만든다."""
    out: list[tuple[str, float]] = []
    pos, weight = 0, 1.0
    while pos < len(prompt):
        m = _WEIGHT_OPEN.search(prompt, pos)
        end = prompt.find("::", pos)
        if m and (end == -1 or m.start() <= end):
            if m.start() > pos:
                out.append((prompt[pos:m.start()], weight))
            weight = float(m.group(1))
            pos = m.end()
        elif end != -1:
            out.append((prompt[pos:end], weight))
            weight = 1.0
            pos = end + 2
        else:
            out.append((prompt[pos:], weight))
            break
    return out


def _split_braced(chunk: str) -> list[tuple[str, int, int]]:
    """쉼표로 나누면서, 각 조각이 {} 와 [] 에 몇 겹 싸여 있는지 센다. '{{a, b}}' 는 a 와 b 모두 두 겹."""
    out: list[tuple[str, int, int]] = []
    buf: list[str] = []
    up = down = tok_up = tok_down = 0
    for ch in chunk:
        if ch == "{":
            up += 1
            tok_up = max(tok_up, up)
        elif ch == "}":
            up = max(0, up - 1)
        elif ch == "[":
            down += 1
            tok_down = max(tok_down, down)
        elif ch == "]":
            down = max(0, down - 1)
        elif ch == ",":
            out.append(("".join(buf), tok_up, tok_down))
            buf, tok_up, tok_down = [], up, down
        else:
            buf.append(ch)
    out.append(("".join(buf), tok_up, tok_down))
    return out


def normalize_tag(text: str) -> str:
    """'Half-Closed  Eyes' → 'half-closed_eyes'. 태거 모델의 태그 표기와 맞춘다."""
    tag = text.strip().lower().replace("\\(", "(").replace("\\)", ")")
    tag = re.sub(r"\s+", " ", tag)
    return tag.replace(" ", "_")


def parse_prompt_tags(prompt: str) -> dict[str, float]:
    """프롬프트를 {태그: 강조 배수} 로 바꾼다.

    {tag} 는 한 겹마다 1.05배, [tag] 는 한 겹마다 1/1.05배, '1.3::tag::' 은 1.3배.
    배수가 0 이하(빼 달라는 뜻)인 태그는 버린다.
    """
    tags: dict[str, float] = {}
    for chunk, weight in _split_weighted(prompt):
        if weight <= 0:
            continue
        for piece, up, down in _split_braced(chunk):
            name = normalize_tag(piece)
            if not name or len(name) > 80:
                continue
            factor = weight * (1.05 ** up) / (1.05 ** down)
            tags[name] = max(tags.get(name, 0.0), factor)
    return tags


def prompt_tags(meta: NaiMeta) -> dict[str, float]:
    """기본 프롬프트와 캐릭터 프롬프트의 태그를 모두 합친다."""
    merged: dict[str, float] = {}
    for prompt in meta.all_prompts:
        for tag, factor in parse_prompt_tags(prompt).items():
            merged[tag] = max(merged.get(tag, 0.0), factor)
    return merged
