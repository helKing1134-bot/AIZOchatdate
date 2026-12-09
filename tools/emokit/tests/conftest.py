"""테스트 공용 도구. 실제 모델 대신 이미지 옆의 .tags.json 을 읽는 sidecar 태거를 쓴다."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
from PIL import Image

from emokit.cli import main
from emokit.config import load_config
from emokit.state import State

_colors = itertools.count(1)

SMILE = {"smile": 0.92, "closed_mouth": 0.6}
LAUGH = {"smile": 0.9, "open_mouth": 0.85, ":d": 0.7}
ANGRY = {"angry": 0.8, "anger_vein": 0.5, "v-shaped_eyebrows": 0.6}
CRY = {"crying": 0.85, "tears": 0.9}
SURPRISED = {"surprised": 0.7, ":o": 0.8, "open_mouth": 0.7}
BLANK = {"1girl": 0.99}


def make_image(path: Path, tags: dict | None = None, size=(40, 56), mode="RGB", fmt=None, **save) -> Path:
    """내용이 서로 다른 작은 이미지를 만든다. tags 를 주면 옆에 .tags.json 도 쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = next(_colors)
    color = ((n * 37) % 256, (n * 91) % 256, (n * 53) % 256)
    if mode == "RGBA":
        color = (*color, 180)
    Image.new(mode, size, color).save(path, fmt, **save)
    if tags is not None:
        Path(str(path) + ".tags.json").write_text(json.dumps(tags), encoding="utf-8")
    return path


class Project:
    def __init__(self, root: Path):
        self.root = root

    @property
    def cfg(self):
        return load_config(self.root)

    @property
    def state(self) -> State:
        return State.load(self.cfg.state_path)

    @property
    def inbox(self) -> Path:
        return self.cfg.inbox_dir

    def run(self, *args: str) -> int:
        return main(["-C", str(self.root), *args])

    def set_config(self, old: str, new: str) -> None:
        path = self.root / "emokit.toml"
        text = path.read_text(encoding="utf-8")
        assert old in text, old
        path.write_text(text.replace(old, new), encoding="utf-8")

    def confirm_all(self) -> None:
        """추천된 표정을 모두 확정한다(검수 화면에서 전부 Enter 를 누른 것과 같다)."""
        state = self.state
        for item in state.live():
            if item.status in ("new", "auto") and item.auto_label:
                item.label, item.status = item.auto_label, "confirmed"
        state.save()

    def by_name(self, name: str):
        for item in self.state.items.values():
            if any(Path(s).name == name for s in item.sources) or (item.library_rel or "").endswith(name):
                return item
        raise KeyError(name)

    def mapping(self) -> list[dict[str, str]]:
        import csv
        with (self.cfg.out_dir / "mapping.csv").open("r", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    def codes(self) -> dict[tuple[str, str, str, str], str]:
        return {(r["character"], r["set"], r["label"], r["variant"]): r["code"] for r in self.mapping()}


@pytest.fixture
def proj(tmp_path: Path) -> Project:
    root = tmp_path / "하루"
    assert main(["init", str(root), "--name", "하루"]) == 0
    p = Project(root)
    p.set_config('backend = "wd"', 'backend = "sidecar"')
    return p
