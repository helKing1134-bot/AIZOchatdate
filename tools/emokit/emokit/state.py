"""판별·검수 상태 저장소(.emokit/state.json)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable

STATE_VERSION = 1

STATUS_NEW = "new"              # 스캔만 됨
STATUS_AUTO = "auto"            # 자동 판별됨, 사람 확인 전
STATUS_CONFIRMED = "confirmed"  # 사람이 확정
STATUS_EXCLUDED = "excluded"    # 정리 대상에서 제외


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """같은 폴더에 임시 파일을 쓰고 교체해서, 중간에 끊겨도 파일이 깨지지 않게 한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class Item:
    id: str
    sha256: str
    ext: str
    width: int = 0
    height: int = 0
    animated: bool = False
    sources: list[str] = field(default_factory=list)   # inbox 기준 상대 경로
    character: str = ""
    set_name: str = ""
    axes_manual: bool = False                          # 캐릭터/세트를 사람이 고쳤는가
    tags: dict[str, float] = field(default_factory=dict)
    tagger: str = ""
    face: list[float] | None = None                    # 얼굴 상자 [x0, y0, x1, y1], 못 찾았으면 None
    rating: str = ""                                   # 모델이 본 수위: general | sensitive | questionable | explicit
    prompt_tags: dict[str, float] = field(default_factory=dict)  # 생성 프롬프트의 태그 → 강조 배수 (NovelAI)
    meta: dict[str, Any] = field(default_factory=dict)  # 생성 정보 요약: 모델, 시드, 스텝 …
    meta_checked: bool = False                         # 생성 정보를 이미 읽어 보았는가
    auto_label: str | None = None
    auto_score: float = 0.0
    auto_margin: float = 0.0
    alts: list[list[Any]] = field(default_factory=list)  # [[라벨, 점수], ...]
    label: str | None = None                           # 사람이 확정한 라벨
    status: str = STATUS_NEW
    library_rel: str | None = None                     # 정리본 경로 (library 기준)
    missing: bool = False                              # 원본도 정리본도 없음

    @property
    def effective_label(self) -> str | None:
        if self.status == STATUS_CONFIRMED:
            return self.label
        if self.status == STATUS_EXCLUDED:
            return None
        return self.auto_label

    @property
    def tagged(self) -> bool:
        return bool(self.tagger)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "Item":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})


class State:
    def __init__(self, path: Path):
        self.path = path
        self.items: dict[str, Item] = {}
        self.custom_labels: list[str] = []   # 검수 화면에서 새로 만든 표정 이름

    @classmethod
    def load(cls, path: Path) -> "State":
        state = cls(path)
        raw = read_json(path, None)
        if raw:
            for item_raw in raw.get("items", {}).values():
                item = Item.from_json(item_raw)
                state.items[item.id] = item
            state.custom_labels = [str(x) for x in raw.get("custom_labels", [])]
        return state

    def save(self) -> None:
        data = {
            "version": STATE_VERSION,
            "custom_labels": self.custom_labels,
            "items": {i.id: i.to_json() for i in self.items.values()},
        }
        atomic_write_json(self.path, data)

    def live(self) -> list[Item]:
        """사라지지 않은 항목."""
        return [i for i in self.items.values() if not i.missing]

    def get_many(self, ids: Iterable[str]) -> list[Item]:
        return [self.items[i] for i in ids if i in self.items]
