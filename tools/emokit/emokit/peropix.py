"""PeroPix(이미지 생성 프로그램)와 잇기.

PeroPix 는 그림을 `001_웃음_0000001.png`(슬롯 번호_슬롯 이름_순번)로 저장하고, 별표를 누른 그림은 앞에 저장한
시각을 붙여(`20261221_034304_001_웃음_0000001.png`) gallery 폴더에 따로 모은다.

- 가져오기: gallery·outputs 의 그림을 inbox 로 복사하고, 슬롯마다 정해 준 표정으로 확정한다(cli.do_peropix).
- 슬롯 세트: emokit 표정 이름이 붙은 슬롯 세트를 PeroPix 에 만든다. 그 세트로 만든 그림은 파일 이름에 표정이
  들어 있어서, 가져올 때 표정이 저절로 정해진다.

PeroPix 폴더에는 이 슬롯 세트 파일(presets/*.json)만 쓴다. 그림은 읽기만 한다.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import Config
from .naming import normalize_ext
from .scan import IMAGE_EXTS
from .state import atomic_write_json, read_json

SOURCES = {"gallery": "갤러리", "outputs": "출력"}     # PeroPix 에서 그림이 쌓이는 폴더
_NAME = re.compile(r"^(?:\d{8}_\d{6}_)?(?:(\d{3})_)?(?:(.+)_)?\d{7}$")


# ── 파일 이름 ─────────────────────────────────────────────────────
def slot_of(stem: str) -> tuple[int | None, str] | None:
    """파일 이름(확장자 제외)에 적힌 (슬롯 번호, 슬롯 이름). PeroPix 가 지은 이름이 아니면 None."""
    m = _NAME.match(stem)
    return (int(m[1]) if m[1] else None, m[2] or "") if m else None


def saved_name(slot_name: str) -> str:
    """PeroPix 가 슬롯 이름을 파일 이름에 넣을 때 바꾸는 모양 (backend.py 의 sanitize_filename 과 같은 규칙)."""
    return re.sub(r"[^\w\s-]", "", Path(slot_name).stem).replace(" ", "_")[:100] if slot_name else ""


def match_label(slot_name: str, labels: Iterable[str]) -> str | None:
    """파일 이름에 적힌 슬롯 이름이 가리키는 표정. '스킨십2' 처럼 숫자가 붙은 표정과 헷갈리지 않게 똑같을 때만."""
    return next((label for label in labels if slot_name and saved_name(label) == slot_name), None)


# ── PeroPix 폴더 ──────────────────────────────────────────────────
def find_root(path: Path) -> Path | None:
    """PeroPix 가 깔린 폴더. 그 안의 폴더(gallery 등)를 골라도 찾는다."""
    path = path.resolve()
    for folder in (path, *path.parents[:3]):
        if (folder / "backend.py").is_file() and (folder / "index.html").is_file():
            return folder
    return None


def source_dir(root: Path, folder: str) -> Path | None:
    """gallery 나 outputs 안에 실제로 있는 폴더일 때만 그 경로."""
    path = (root / folder).resolve()
    inside = any(path.is_relative_to((root / name).resolve()) for name in SOURCES)
    return path if inside and path.is_dir() else None


def _images(entries: Iterable[os.DirEntry[str]]) -> list[os.DirEntry[str]]:
    return [e for e in entries if normalize_ext(Path(e.name).suffix) in IMAGE_EXTS and e.is_file()]


def folders(root: Path) -> list[dict[str, Any]]:
    """그림이 든 폴더 목록. 갤러리(사용자가 골라 담은 그림)가 먼저."""
    found = []
    for name, title in SOURCES.items():
        for dirpath, dirnames, _ in os.walk(root / name):
            dirnames.sort()
            with os.scandir(dirpath) as entries:
                count = len(_images(entries))
            if count:
                rel = Path(dirpath).relative_to(root)
                found.append({"path": rel.as_posix(), "title": " / ".join((title, *rel.parts[1:])), "images": count})
    return found


@dataclass
class Slot:
    """한 폴더 안에서 같은 슬롯으로 만든 그림들."""
    number: int | None
    name: str
    files: list[Path] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.number or 0}/{self.name}"


def slots(folder: Path) -> list[Slot]:
    """폴더 바로 아래의 그림을 슬롯별로 묶는다. PeroPix 이름이 아닌 그림은 번호도 이름도 없는 슬롯에 모은다."""
    groups: dict[tuple[int | None, str], Slot] = {}
    with os.scandir(folder) as entries:
        for entry in sorted(_images(entries), key=lambda e: e.name):
            number, name = slot_of(Path(entry.name).stem) or (None, "")
            groups.setdefault((number, name), Slot(number, name)).files.append(Path(entry.path))
    return sorted(groups.values(), key=lambda s: (s.number is None, s.number or 0, s.name))


# ── 슬롯 세트 ─────────────────────────────────────────────────────
def starter_tag(cfg: Config, label: str) -> str:
    """새 슬롯에 미리 적어 둘 태그: 그 표정 규칙의 대표 태그. 규칙이 없는 표정은 빈칸."""
    rule = cfg.labels.get(label)
    return next((tag.replace("_", " ") for tag, weight in (rule.any if rule else {}).items() if weight >= 1.0), "")


def slot_set_path(root: Path, cfg: Config) -> Path:
    return root / "presets" / f"{saved_name('emokit ' + cfg.name).replace('_', ' ')}.json"


def write_slot_set(root: Path, cfg: Config, labels: Iterable[str]) -> dict[str, Any]:
    """emokit 표정 이름이 붙은 슬롯 세트를 만든다. 이미 있으면 사용자가 적은 내용은 두고 빠진 표정만 뒤에 덧붙인다."""
    path = slot_set_path(root, cfg)
    data = read_json(path, {"name": path.stem, "prefix": "", "slots": []})
    have = {slot["name"] for slot in data["slots"]}
    added = [label for label in labels if label not in have]
    data["slots"] += [{"name": label, "content": starter_tag(cfg, label), "locked": False} for label in added]
    if added:
        atomic_write_json(path, data)
    return {"name": data["name"], "added": len(added), "slots": len(data["slots"])}
