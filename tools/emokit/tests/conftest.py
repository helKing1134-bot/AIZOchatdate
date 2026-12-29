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


# ── NovelAI 식 생성 정보가 든 시험용 이미지 ──
def nai_fields(prompt: str, char_prompts: list[str] | None = None, seed: int = 1234) -> dict[str, str]:
    comment = {
        "prompt": prompt, "steps": 28, "scale": 5.0, "seed": seed, "sampler": "k_euler_ancestral",
        "width": 64, "height": 64, "uc": "lowres, bad quality",
        "v4_prompt": {"caption": {
            "base_caption": prompt,
            "char_captions": [{"char_caption": c, "centers": [{"x": 0.5, "y": 0.5}]} for c in (char_prompts or [])],
        }},
    }
    return {
        "Title": "AI generated image", "Software": "NovelAI", "Source": "NovelAI Diffusion V4.5 TEST",
        "Description": prompt, "Comment": json.dumps(comment),
    }


def embed_stealth(im: Image.Image, fields: dict[str, str]) -> Image.Image:
    """NovelAI 처럼 알파 채널의 맨 아래 비트에 생성 정보를 숨긴다 (열 단위, gzip)."""
    import gzip
    import numpy as np
    payload = gzip.compress(json.dumps(fields).encode("utf-8"))
    data = b"stealth_pngcomp" + (len(payload) * 8).to_bytes(4, "big") + payload
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    arr = np.array(im.convert("RGBA"))
    alpha = arr[:, :, 3].T.reshape(-1).copy()
    assert len(bits) <= alpha.size, "그림이 너무 작아 정보를 다 숨길 수 없음"
    alpha[:len(bits)] = (alpha[:len(bits)] & 0xFE) | bits
    arr[:, :, 3] = alpha.reshape(arr.shape[1], arr.shape[0]).T
    return Image.fromarray(arr, "RGBA")


def make_nai_image(path: Path, prompt: str, char_prompts: list[str] | None = None, tags: dict | None = None,
                   text: bool = True, stealth: bool = False, size=(96, 96), seed: int = 1234) -> Path:
    from PIL.PngImagePlugin import PngInfo
    path.parent.mkdir(parents=True, exist_ok=True)
    n = next(_colors)
    im = Image.new("RGBA", size, ((n * 37) % 256, (n * 91) % 256, (n * 53) % 256, 255))
    fields = nai_fields(prompt, char_prompts, seed)
    if stealth:
        im = embed_stealth(im, fields)
    info = PngInfo()
    if text:
        for key, value in fields.items():
            info.add_text(key, value)
    im.save(path, "PNG", pnginfo=info)
    if tags is not None:
        Path(str(path) + ".tags.json").write_text(json.dumps(tags), encoding="utf-8")
    return path
