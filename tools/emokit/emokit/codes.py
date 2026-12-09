"""번호(코드) 체계와 잠금 파일(emokit.lock.json).

한 번 매긴 번호는 잠금 파일에 남아, 이미지를 추가하거나 교체해도 바뀌지 않는다.

positional 방식:
    번호 = 표정 + 10^E × ( 세트 + 10^S × ( 캐릭터 + 10^C × 변형 ) )
    - 표정 번호는 1부터, 세트·캐릭터·변형 번호는 0부터 시작한다.
    - 그래서 캐릭터 1명·세트 1개·표정당 1장이면 번호는 그냥 1, 2, 3 … 이고,
      나중에 세트나 캐릭터가 늘어도 기존 번호는 그대로다.
sequential 방식:
    새 자리가 생길 때마다 다음 번호를 준다.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

from .config import Config
from .state import atomic_write_json, read_json

LOCK_VERSION = 1
AXES = ("emotion", "set", "character")


class CodeError(Exception):
    pass


def slot_key(character: str, set_name: str, label: str) -> str:
    return f"{character}/{set_name}/{label}"


def full_key(character: str, set_name: str, label: str, variant: int) -> str:
    return f"{slot_key(character, set_name, label)}#{variant}"


def _auto_width(count: int, small: int) -> int:
    """여유를 두고 자리수를 고른다. small = 최소 자리수."""
    width = small
    while count > 0.6 * (10 ** width):
        width += 1
    return width


class CodeLock:
    def __init__(self, path: Path, data: dict[str, Any] | None = None):
        self.path = path
        self.data: dict[str, Any] = data or {
            "version": LOCK_VERSION,
            "scheme": None,
            "index": {axis: {} for axis in AXES},
            "variants": {},
            "codes": {},
        }
        for axis in AXES:
            self.data.setdefault("index", {}).setdefault(axis, {})
        self.data.setdefault("variants", {})
        self.data.setdefault("codes", {})

    # ── 입출력 ──
    @classmethod
    def load(cls, path: Path) -> "CodeLock":
        return cls(path, read_json(path, None))

    def save(self) -> None:
        atomic_write_json(self.path, self.data)

    def clone(self) -> "CodeLock":
        return CodeLock(self.path, copy.deepcopy(self.data))

    # ── 체계 ──
    @property
    def scheme(self) -> dict[str, Any] | None:
        return self.data.get("scheme")

    def ensure_scheme(self, cfg: Config, n_emotions: int, n_sets: int, n_characters: int) -> dict[str, Any]:
        """처음 한 번만 체계를 정한다. 이후에는 잠긴 체계를 그대로 쓴다."""
        if self.scheme:
            return self.scheme
        if cfg.codes_scheme == "sequential":
            scheme: dict[str, Any] = {"type": "sequential"}
        else:
            scheme = {
                "type": "positional",
                "emotion_width": cfg.emotion_width or _auto_width(n_emotions, 2),
                "set_width": cfg.set_width or _auto_width(n_sets, 1),
                "character_width": cfg.character_width or _auto_width(n_characters, 1),
            }
        self.data["scheme"] = scheme
        return scheme

    # ── 축별 번호 ──
    def index(self, axis: str, name: str, create: bool = True) -> int:
        table: dict[str, int] = self.data["index"][axis]
        if name in table:
            return table[name]
        if not create:
            raise CodeError(f"잠금 파일에 없는 이름입니다: {axis} {name!r}")
        start = 1 if axis == "emotion" else 0
        used = set(table.values())
        n = start
        while n in used:
            n += 1
        scheme = self.scheme or {}
        if scheme.get("type") == "positional":
            width = scheme[f"{axis}_width"]
            if n > 10 ** width - 1:
                kind = {"emotion": "표정", "set": "세트", "character": "캐릭터"}[axis]
                raise CodeError(
                    f"{kind} 번호가 {width}자리를 넘었습니다 ({name!r} 를 넣을 자리가 없음).\n"
                    f"`emokit codes rewidth --{axis} {width + 1}` 로 자리수를 늘릴 수 있지만, "
                    "그러면 기존 번호가 바뀝니다."
                )
        table[name] = n
        return n

    def assign_variants(self, slot: str, item_ids: Iterable[str]) -> dict[str, int]:
        """같은 자리(캐릭터/세트/표정)에 이미지가 여러 장일 때 변형 번호를 준다.

        이미 번호가 있는 이미지는 그대로 두고, 빠진 이미지의 번호는 새 이미지가 물려받는다.
        (그래서 이미지를 더 나은 것으로 교체해도 번호가 유지된다.)
        """
        ids = list(item_ids)
        table: dict[str, int] = self.data["variants"].setdefault(slot, {})
        live = set(ids)
        for stale in [k for k in table if k not in live]:
            del table[stale]
        used = set(table.values())
        for iid in ids:
            if iid not in table:
                n = 0
                while n in used:
                    n += 1
                table[iid] = n
                used.add(n)
        result = dict(table)
        if not table:
            del self.data["variants"][slot]
        return result

    def prune_variants(self, live_slots: Iterable[str]) -> None:
        keep = set(live_slots)
        for slot in [s for s in self.data["variants"] if s not in keep]:
            del self.data["variants"][slot]

    # ── 번호 계산 ──
    def code_for(self, character: str, set_name: str, label: str, variant: int) -> str:
        scheme = self.scheme
        if not scheme:
            raise CodeError("번호 체계가 아직 정해지지 않았습니다.")
        key = full_key(character, set_name, label, variant)
        codes: dict[str, str] = self.data["codes"]
        if scheme["type"] == "sequential":
            if key not in codes:
                used = [int(v) for v in codes.values()]
                codes[key] = str(max(used) + 1 if used else 1)
            return codes[key]
        e = self.index("emotion", label)
        s = self.index("set", set_name)
        c = self.index("character", character)
        we, ws, wc = scheme["emotion_width"], scheme["set_width"], scheme["character_width"]
        value = e + 10 ** we * (s + 10 ** ws * (c + 10 ** wc * variant))
        code = str(value)
        previous = codes.get(key)
        if previous is not None and previous != code:
            raise CodeError(
                f"잠긴 번호와 계산한 번호가 다릅니다: {key} (잠금 {previous}, 계산 {code}).\n"
                "emokit.lock.json 을 손으로 고쳤다면 되돌려 주세요."
            )
        codes[key] = code
        return code

    # ── 관리 ──
    def rename(self, axis: str, old: str, new: str) -> bool:
        """이름만 바꾸고 번호는 유지한다. new 가 이미 있으면 합치기라서 번호를 옮길 수 없다(False)."""
        table: dict[str, int] = self.data["index"][axis]
        merged = new in table
        if old in table and not merged:
            table[new] = table.pop(old)
        elif old in table:
            del table[old]
        pos = {"character": 0, "set": 1, "emotion": 2}[axis]

        def rewrite(key: str) -> str:
            head, _, tail = key.partition("#")
            parts = head.split("/")
            if len(parts) == 3 and parts[pos] == old:
                parts[pos] = new
            head = "/".join(parts)
            return f"{head}#{tail}" if tail else head

        for section in ("variants", "codes"):
            src = self.data[section]
            out: dict[str, Any] = {}
            for key, value in src.items():
                new_key = rewrite(key)
                if new_key != key and (merged or new_key in src):
                    continue  # 합치기: 옛 자리의 기록은 버린다
                out[new_key] = value
            self.data[section] = out
        return not merged

    def rewidth(self, emotion: int | None, set_: int | None, character: int | None) -> None:
        scheme = self.scheme
        if not scheme or scheme["type"] != "positional":
            raise CodeError("positional 체계에서만 자리수를 바꿀 수 있습니다.")
        for axis, width in (("emotion", emotion), ("set", set_), ("character", character)):
            if width is None:
                continue
            biggest = max(self.data["index"][axis].values(), default=0)
            if biggest > 10 ** width - 1:
                raise CodeError(f"{axis} 자리수 {width} 로는 이미 쓰는 번호 {biggest} 를 담을 수 없습니다.")
            scheme[f"{axis}_width"] = width
        self.data["codes"] = {}  # 다음 build 에서 전부 다시 계산

    def describe(self) -> list[str]:
        scheme = self.scheme
        if not scheme:
            return ["번호 체계가 아직 없습니다. `emokit build` 를 한 번 실행하면 정해집니다."]
        if scheme["type"] == "sequential":
            return ["방식: sequential (새 자리마다 다음 번호)"]
        we, ws, wc = scheme["emotion_width"], scheme["set_width"], scheme["character_width"]
        return [
            "방식: positional",
            f"번호 = 표정 + {10 ** we}×세트 + {10 ** (we + ws)}×캐릭터 + {10 ** (we + ws + wc)}×변형",
            f"자리수: 표정 {we}자리(1~{10 ** we - 1}), 세트 {ws}자리(0~{10 ** ws - 1}), 캐릭터 {wc}자리(0~{10 ** wc - 1})",
        ]
