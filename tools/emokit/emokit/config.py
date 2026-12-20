"""설정 파일(emokit.toml) 읽기, 기본값, 프로젝트 경로."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 3.10 전용
    import tomli as tomllib

CONFIG_NAME = "emokit.toml"
LOCK_NAME = "emokit.lock.json"
STATE_DIR = ".emokit"


class ConfigError(Exception):
    """설정 파일에 문제가 있을 때."""


# ── 기본 표정 규칙 ────────────────────────────────────────────────
# 태그 이름은 WD 태거(SmilingWolf/wd-*-tagger-v3)의 selected_tags.csv 표기를 그대로 쓴다.
DEFAULT_LABELS_TOML = '''\
[labels."무표정"]
any = { expressionless = 1.0, ":|" = 0.8, blank_stare = 0.7, "._." = 0.5, jitome = 0.3, closed_mouth = 0.2 }
not = { smile = 0.7, angry = 0.6, crying = 0.6, surprised = 0.6, pout = 0.5, smirk = 0.5 }

[labels."미소"]
any = { light_smile = 1.0, smile = 0.8, ":3" = 0.3 }
not = { open_mouth = 0.55, grin = 0.7, laughing = 0.9, ":d" = 0.8, teeth = 0.3, evil_smile = 0.8, crazy_smile = 0.9, smirk = 0.6, smug = 0.6, nervous_smile = 0.6, forced_smile = 0.6, tears = 0.5, crying = 0.7 }

[labels."웃음"]
any = { laughing = 1.0, ":d" = 0.85, grin = 0.85, xd = 0.8, ";d" = 0.8, "^_^" = 0.7, happy = 0.5, smile = 0.45 }
not = { evil_smile = 0.8, evil_grin = 0.8, crazy_smile = 0.9, smirk = 0.5, smug = 0.5, nervous_smile = 0.6, forced_smile = 0.6, crying = 0.6, tears = 0.4 }
words = { happy = 0.6 }

[labels."분노"]
any = { angry = 1.0, anger_vein = 0.9, ">:(" = 0.9, glaring = 0.8, scowl = 0.8, shouting = 0.6, clenched_teeth = 0.5, "v-shaped_eyebrows" = 0.35, frown = 0.3 }
not = { smile = 0.5, pout = 0.4, crying = 0.3 }
words = { angry = 0.9 }

[labels."짜증"]
any = { annoyed = 1.0, ":/" = 0.6, sigh = 0.5, jitome = 0.4, frown = 0.35 }
not = { angry = 0.5, anger_vein = 0.5, smile = 0.5, crying = 0.5 }
words = { annoyed = 0.9 }

[labels."삐짐"]
any = { pout = 1.0, ":t" = 0.9, ":<" = 0.5 }
not = { smile = 0.4 }

[labels."슬픔"]
any = { sad = 1.0, depressed = 0.9, "gloom_(expression)" = 0.8, tearing_up = 0.5, frown = 0.3, wavy_mouth = 0.3 }
not = { crying = 0.6, streaming_tears = 0.8, smile = 0.5, angry = 0.5 }
words = { sad = 0.9 }

[labels."울음"]
any = { crying = 1.0, streaming_tears = 1.0, crying_with_eyes_open = 1.0, tears = 0.75, tearing_up = 0.6, teardrop = 0.6 }
not = { laughing = 0.5, smile = 0.3 }

[labels."놀람"]
any = { surprised = 1.0, "wide-eyed" = 0.8, "o_o" = 0.8, "0_0" = 0.8, ":o" = 0.6, "!?" = 0.6, "!!" = 0.5, "!" = 0.4, constricted_pupils = 0.3 }
not = { scared = 0.5, smile = 0.4, crying = 0.4 }
words = { surprised = 0.9 }

[labels."당황"]
any = { flustered = 1.0, panicking = 0.9, flying_sweatdrops = 0.8, nervous = 0.8, nervous_smile = 0.8, "@_@" = 0.8, confused = 0.7, worried = 0.6, sweatdrop = 0.6, wavy_mouth = 0.5, "?" = 0.4, sweat = 0.3 }
not = { angry = 0.4, crying = 0.4 }

[labels."부끄러움"]
any = { embarrassed = 1.0, "full-face_blush" = 1.0, shy = 0.9, nose_blush = 0.5, blush = 0.45 }
not = { drunk = 0.7, smile = 0.2 }
words = { shy = 0.9 }

[labels."조소"]
any = { smirk = 1.0, smug = 1.0, evil_smile = 0.9, evil_grin = 0.9, doyagao = 0.9, naughty_face = 0.5 }
not = { crazy_smile = 0.5 }
words = { contempt = 0.8, smug = 0.8 }

[labels."공포"]
any = { scared = 1.0, turn_pale = 0.8, screaming = 0.6, panicking = 0.6, trembling = 0.5, constricted_pupils = 0.5, shaded_face = 0.3 }
not = { smile = 0.5, angry = 0.5 }
words = { scared = 0.9 }

[labels."졸림"]
any = { sleepy = 1.0, yawning = 1.0, sleeping = 0.9, zzz = 0.9, "=_=" = 0.6, "u_u" = 0.6, "half-closed_eyes" = 0.25 }
not = { smile = 0.3 }
words = { sleepy = 0.8 }

[labels."윙크"]
any = { ";)" = 1.0, one_eye_closed = 0.85, ";d" = 0.6, ";o" = 0.6, ";p" = 0.6 }
not = { wince = 0.7, pain = 0.7, crying = 0.5 }

[labels."진지"]
any = { serious = 1.0, determined = 0.8, furrowed_brow = 0.4, "v-shaped_eyebrows" = 0.35, closed_mouth = 0.15 }
not = { smile = 0.6, angry = 0.5, anger_vein = 0.6, open_mouth = 0.3 }
words = { serious = 0.9 }

[labels."고통"]
any = { pain = 1.0, wince = 0.9, grimace = 0.9, "x_x" = 0.6, ">_<" = 0.5, clenched_teeth = 0.4 }
not = { smile = 0.5 }
words = { pain = 0.9 }

[labels."광기"]
any = { crazy_smile = 1.0, crazy_eyes = 1.0, crazy = 1.0, yandere = 1.0, empty_eyes = 0.5, constricted_pupils = 0.3 }
not = {}
words = { insane = 0.9 }

[labels."혐오"]
any = { disgust = 1.0, shaded_face = 0.5, scowl = 0.4, jitome = 0.4, frown = 0.3 }
not = { smile = 0.5 }
words = { disgust = 0.9 }
'''

DEFAULT_CONFIG_HEAD = '''\
# emokit 설정 파일
# 고친 뒤에는 `emokit status` 로 문법 오류가 없는지 확인하세요.

[project]
name = "@@NAME@@"

[paths]
inbox = "assets/00_inbox"       # 원본을 넣는 곳 (copy 모드에서는 프로그램이 건드리지 않음)
library = "assets/10_library"   # 정리본: 캐릭터/세트/표정.png
hosting = "assets/20_hosting"   # 호스팅용 숫자 이름 사본
out = "out"                     # 매핑 표, 프롬프트 문구
extra_dirs = ["docs/prompt", "docs/lorebook", "docs/examples"]  # init 때 함께 만드는 폴더
inbox_levels = ["character", "set"]   # inbox 아래 폴더 단계의 뜻. ["set"] 으로 두면 첫 폴더가 세트가 됩니다
exclude = []                          # 표정 판별에서 뺄 파일 이름 패턴. 예: ["컷씬*", "*_배경.png"]

[defaults]
# inbox/<캐릭터>/<세트>/파일 구조로 넣으면 폴더 이름이 그대로 쓰입니다.
# 폴더 없이 inbox 바로 아래에 둔 파일은 아래 이름으로 분류됩니다.
character = "@@NAME@@"
set = "기본"

[tagger]
backend = "wd"            # wd = PC에서 도는 태거 모델, sidecar = 이미지 옆의 <파일명>.tags.json 사용
repo = "SmilingWolf/wd-vit-tagger-v3"
model_dir = ""            # model.onnx 와 selected_tags.csv 를 직접 받아 둔 폴더 (비우면 첫 실행 때 자동 다운로드)
batch_size = 4
providers = "auto"        # auto | cpu
focus = "face"            # face = 얼굴을 찾아 확대해서 한 번 더 판별(정확), full = 전체 그림만(빠름)
face_repo = "deepghs/anime_face_detection"
face_model = "face_detect_v1.4_s"
face_model_dir = ""       # 얼굴 검출 model.onnx 를 직접 받아 둔 폴더 (비우면 자동 다운로드)

[classify]
fallback_label = "무표정"   # 어떤 표정도 뚜렷하지 않을 때 붙이는 이름
min_score = 0.30           # 최고 점수가 이보다 낮으면 fallback_label 로 처리
review_below = 0.55        # 최고 점수가 이보다 낮으면 '검수 필요'
review_margin = 0.15       # 1위와 2위의 점수 차가 이보다 작으면 '검수 필요'
knn_k = 5                  # 확정한 이미지에서 배울 때 참고할 이웃 수
knn_min_examples = 6       # 확정 이미지가 이 수 이상 쌓이면 배우기 시작
use_prompt = true          # 이미지에 들어 있는 생성 프롬프트(NovelAI)를 판별에 함께 쓴다

[organize]
mode = "copy"             # copy = inbox 원본 유지, move = 정리본을 만든 뒤 inbox 에서 삭제

[codes]
scheme = "positional"     # positional = 자리수 조합(권장), sequential = 단순 일련번호
emotion_width = 0         # 표정 번호 자리수. 0 = 자동
set_width = 0             # 세트 번호 자리수. 0 = 자동
character_width = 0       # 캐릭터 번호 자리수. 0 = 자동

[export]
format = "auto"           # auto | keep | png | webp | jpg  (auto: 확장자가 섞여 있으면 png 로 통일)
max_side = 0              # 긴 변 최대 픽셀. 0 = 원본 크기
quality = 90              # webp/jpg 품질
strip_metadata = false    # true 면 호스팅 사본에서 생성 정보(프롬프트 등)를 지웁니다. 텍스트 칸과 알파 채널의 숨은 사본 모두

[hosting]
provider = "github"
user = ""                 # 비우면 git 원격(origin) 주소에서 자동 감지
repo = ""
branch = ""
dir = ""                  # 저장소 안에서 호스팅 폴더의 경로. 비우면 자동 계산
cdn = "jsdelivr"          # jsdelivr | raw | pages
base_url = ""             # 직접 적으면 위 값들보다 우선합니다 (끝에 / 없이)

[prompt]
image_syntax = "![]({url})"   # {url} 자리에 이미지 주소가 들어갑니다
style = "auto"                # auto | table | rule

[sheet]
max_rating = "sensitive"      # 모아 보기 그림에 보여 줄 수위 상한: general | sensitive | questionable | explicit

# inbox 에 섞여 있는 이미지 아닌 파일을 옮기는 규칙 (위에서부터 먼저 맞는 것을 적용)
# [[route]]
# match = "*.json"
# to = "docs/lorebook"

# ── 표정 규칙 ────────────────────────────────────────────────────
# any: 이 태그가 강하게 잡힐수록 점수가 오릅니다 (가중치 0~1)
# not: 이 태그가 강하게 잡힐수록 점수가 깎입니다 (가중치 0~1)
# words: 이미지에 든 생성 프롬프트(NovelAI)에 이 낱말이 있으면 점수가 오릅니다.
#        비슷한 말도 함께 찾습니다 (scared 는 terrified, afraid, horror … 도 포함).
#        프롬프트에 쓰는 자기만의 말을 넣어도 됩니다. 예: words = { pointing = 0.8 }
# kind: "scene" 이면 얼굴 표정이 아니라 장면 컷입니다(스킨십, 시선 …). 판별에서 얼굴보다 전체 그림과
#       프롬프트를 중시하고, 프롬프트 문구에서 '장면 컷' 묶음으로 따로 적습니다. 적지 않으면 감정 표정.
# description: 언제 쓰는 표정인지 짧게. 프롬프트 문구에 함께 적혀 챗봇이 고르는 데 씁니다.
# hidden = true: 추천 후보와 검수 화면의 표정 자판에서 뺍니다. 이미 매긴 번호와 확정한 이미지는 그대로입니다.
# 표정 이름은 자유롭게 바꾸거나 추가, 삭제할 수 있습니다.
# 여기 적힌 순서가 번호를 처음 매길 때의 순서이자, 검수 화면의 숫자 키(1~0) 순서입니다.

'''


def default_config_text(name: str) -> str:
    safe = name.replace("\\", "/").replace('"', "'")
    return DEFAULT_CONFIG_HEAD.replace("@@NAME@@", safe) + DEFAULT_LABELS_TOML


LABEL_KINDS = ("emotion", "scene")
DESCRIPTION_MAX = 200


@dataclass
class LabelRule:
    name: str
    any: dict[str, float] = field(default_factory=dict)
    not_: dict[str, float] = field(default_factory=dict)
    words: dict[str, float] = field(default_factory=dict)   # 생성 프롬프트에서만 찾는 낱말
    kind: str = "emotion"                                   # emotion = 감정 표정, scene = 장면 컷
    description: str = ""                                   # 언제 쓰는 표정인지 (프롬프트 문구에 들어감)
    hidden: bool = False                                    # 추천 후보·검수 자판에서 뺌

    @property
    def has_meta(self) -> bool:
        """규칙(any/not/words) 말고도 이 블록에 남겨 둘 정보가 있는가."""
        return self.kind != "emotion" or bool(self.description) or self.hidden


@dataclass
class Config:
    root: Path
    name: str = "project"
    # paths
    inbox: str = "assets/00_inbox"
    library: str = "assets/10_library"
    hosting: str = "assets/20_hosting"
    out: str = "out"
    extra_dirs: list[str] = field(default_factory=list)
    inbox_levels: list[str] = field(default_factory=lambda: ["character", "set"])
    exclude: list[str] = field(default_factory=list)
    # defaults
    default_character: str = "캐릭터"
    default_set: str = "기본"
    # tagger
    tagger_backend: str = "wd"
    tagger_repo: str = "SmilingWolf/wd-vit-tagger-v3"
    tagger_model_dir: str = ""
    batch_size: int = 4
    providers: str = "auto"
    focus: str = "face"
    face_repo: str = "deepghs/anime_face_detection"
    face_model: str = "face_detect_v1.4_s"
    face_model_dir: str = ""
    # classify
    fallback_label: str = "무표정"
    min_score: float = 0.30
    review_below: float = 0.55
    review_margin: float = 0.15
    knn_k: int = 5
    knn_min_examples: int = 6
    use_prompt: bool = True
    # organize
    organize_mode: str = "copy"
    # codes
    codes_scheme: str = "positional"
    emotion_width: int = 0
    set_width: int = 0
    character_width: int = 0
    # export
    export_format: str = "auto"
    max_side: int = 0
    quality: int = 90
    strip_metadata: bool = False
    # hosting
    hosting_provider: str = "github"
    hosting_user: str = ""
    hosting_repo: str = ""
    hosting_branch: str = ""
    hosting_dir: str = ""
    hosting_cdn: str = "jsdelivr"
    base_url: str = ""
    # prompt
    image_syntax: str = "![]({url})"
    prompt_style: str = "auto"
    sheet_max_rating: str = "sensitive"
    # misc
    routes: list[tuple[str, str]] = field(default_factory=list)
    labels: dict[str, LabelRule] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    # ── 경로 ──
    @property
    def inbox_dir(self) -> Path:
        return self.root / self.inbox

    @property
    def library_dir(self) -> Path:
        return self.root / self.library

    @property
    def hosting_path(self) -> Path:
        return self.root / self.hosting

    @property
    def out_dir(self) -> Path:
        return self.root / self.out

    @property
    def state_dir(self) -> Path:
        return self.root / STATE_DIR

    @property
    def state_path(self) -> Path:
        return self.state_dir / "state.json"

    @property
    def manifest_path(self) -> Path:
        return self.state_dir / "manifest.json"

    @property
    def cache_dir(self) -> Path:
        return self.state_dir / "cache"

    @property
    def lock_path(self) -> Path:
        return self.root / LOCK_NAME

    @property
    def label_names(self) -> list[str]:
        names = list(self.labels)
        if self.fallback_label and self.fallback_label not in names:
            names.insert(0, self.fallback_label)
        return names

    @property
    def hidden_labels(self) -> set[str]:
        return {name for name, rule in self.labels.items() if rule.hidden}

    def label_kind(self, name: str) -> str:
        rule = self.labels.get(name)
        return rule.kind if rule else "emotion"

    def label_description(self, name: str) -> str:
        rule = self.labels.get(name)
        return rule.description if rule else ""

    @property
    def effective_fallback(self) -> str:
        """숨긴 표정은 '뚜렷하지 않을 때 붙일 표정'으로도 쓰지 않는다."""
        return "" if self.fallback_label in self.hidden_labels else self.fallback_label


def _choice(value: Any, allowed: tuple[str, ...], key: str) -> str:
    if value not in allowed:
        raise ConfigError(f"{key} 값이 올바르지 않습니다: {value!r} (가능한 값: {', '.join(allowed)})")
    return value


def _weights(raw: Any, where: str) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} 는 {{ 태그 = 가중치 }} 꼴이어야 합니다.")
    out: dict[str, float] = {}
    for tag, weight in raw.items():
        try:
            w = float(weight)
        except (TypeError, ValueError):
            raise ConfigError(f"{where} 의 {tag!r} 가중치가 숫자가 아닙니다: {weight!r}") from None
        if not 0.0 <= w <= 1.0:
            raise ConfigError(f"{where} 의 {tag!r} 가중치는 0~1 사이여야 합니다: {w}")
        out[str(tag)] = w
    return out


def parse_config(root: Path, data: dict[str, Any]) -> Config:
    cfg = Config(root=root)
    known_top = {
        "project", "paths", "defaults", "tagger", "classify", "organize",
        "codes", "export", "hosting", "prompt", "sheet", "route", "labels",
    }
    for key in data:
        if key not in known_top:
            cfg.warnings.append(f"알 수 없는 설정 항목: [{key}]")

    def section(name: str) -> dict[str, Any]:
        sec = data.get(name, {})
        if not isinstance(sec, dict):
            raise ConfigError(f"[{name}] 항목의 형식이 올바르지 않습니다.")
        return sec

    project = section("project")
    cfg.name = str(project.get("name", root.name or "project"))

    paths = section("paths")
    cfg.inbox = str(paths.get("inbox", cfg.inbox))
    cfg.library = str(paths.get("library", cfg.library))
    cfg.hosting = str(paths.get("hosting", cfg.hosting))
    cfg.out = str(paths.get("out", cfg.out))
    cfg.extra_dirs = [str(p) for p in paths.get("extra_dirs", [])]
    levels = paths.get("inbox_levels", ["character", "set"])
    if (not isinstance(levels, list) or len(levels) > 2 or len(set(levels)) != len(levels)
            or any(l not in ("character", "set") for l in levels)):
        raise ConfigError('paths.inbox_levels 는 "character" 와 "set" 으로 이루어진 목록이어야 합니다. 예: ["set"]')
    cfg.inbox_levels = list(levels)
    cfg.exclude = [str(p) for p in paths.get("exclude", [])]
    for label, rel in (("inbox", cfg.inbox), ("library", cfg.library), ("hosting", cfg.hosting), ("out", cfg.out)):
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ConfigError(f"paths.{label} 는 프로젝트 폴더 안의 상대 경로여야 합니다: {rel}")
    rels = [Path(cfg.inbox), Path(cfg.library), Path(cfg.hosting)]
    for i, a in enumerate(rels):
        for b in rels[i + 1:]:
            if a == b or a in b.parents or b in a.parents:
                raise ConfigError("paths 의 inbox, library, hosting 은 서로 겹치지 않는 폴더여야 합니다.")

    defaults = section("defaults")
    cfg.default_character = str(defaults.get("character", cfg.name))
    cfg.default_set = str(defaults.get("set", cfg.default_set))

    tagger = section("tagger")
    cfg.tagger_backend = _choice(tagger.get("backend", "wd"), ("wd", "sidecar"), "tagger.backend")
    cfg.tagger_repo = str(tagger.get("repo", cfg.tagger_repo))
    cfg.tagger_model_dir = str(tagger.get("model_dir", ""))
    cfg.batch_size = max(1, int(tagger.get("batch_size", 4)))
    cfg.providers = _choice(tagger.get("providers", "auto"), ("auto", "cpu"), "tagger.providers")
    cfg.focus = _choice(tagger.get("focus", "face"), ("face", "full"), "tagger.focus")
    cfg.face_repo = str(tagger.get("face_repo", cfg.face_repo))
    cfg.face_model = str(tagger.get("face_model", cfg.face_model))
    cfg.face_model_dir = str(tagger.get("face_model_dir", ""))

    classify = section("classify")
    cfg.fallback_label = str(classify.get("fallback_label", cfg.fallback_label))
    cfg.min_score = float(classify.get("min_score", cfg.min_score))
    cfg.review_below = float(classify.get("review_below", cfg.review_below))
    cfg.review_margin = float(classify.get("review_margin", cfg.review_margin))
    cfg.knn_k = max(1, int(classify.get("knn_k", cfg.knn_k)))
    cfg.knn_min_examples = max(1, int(classify.get("knn_min_examples", cfg.knn_min_examples)))
    cfg.use_prompt = bool(classify.get("use_prompt", True))

    organize = section("organize")
    cfg.organize_mode = _choice(organize.get("mode", "copy"), ("copy", "move"), "organize.mode")

    codes = section("codes")
    cfg.codes_scheme = _choice(codes.get("scheme", "positional"), ("positional", "sequential"), "codes.scheme")
    cfg.emotion_width = int(codes.get("emotion_width", 0))
    cfg.set_width = int(codes.get("set_width", 0))
    cfg.character_width = int(codes.get("character_width", 0))
    for key, val in (("emotion_width", cfg.emotion_width), ("set_width", cfg.set_width), ("character_width", cfg.character_width)):
        if not 0 <= val <= 4:
            raise ConfigError(f"codes.{key} 는 0~4 사이여야 합니다: {val}")

    export = section("export")
    cfg.export_format = _choice(export.get("format", "auto"), ("auto", "keep", "png", "webp", "jpg"), "export.format")
    cfg.max_side = max(0, int(export.get("max_side", 0)))
    cfg.quality = min(100, max(1, int(export.get("quality", 90))))
    cfg.strip_metadata = bool(export.get("strip_metadata", False))

    hosting = section("hosting")
    cfg.hosting_provider = str(hosting.get("provider", "github"))
    cfg.hosting_user = str(hosting.get("user", ""))
    cfg.hosting_repo = str(hosting.get("repo", ""))
    cfg.hosting_branch = str(hosting.get("branch", ""))
    cfg.hosting_dir = str(hosting.get("dir", "")).strip("/")
    cfg.hosting_cdn = _choice(hosting.get("cdn", "jsdelivr"), ("jsdelivr", "raw", "pages"), "hosting.cdn")
    cfg.base_url = str(hosting.get("base_url", "")).rstrip("/")

    prompt = section("prompt")
    cfg.image_syntax = str(prompt.get("image_syntax", cfg.image_syntax))
    if "{url}" not in cfg.image_syntax:
        raise ConfigError("prompt.image_syntax 에는 {url} 이 들어 있어야 합니다.")
    cfg.prompt_style = _choice(prompt.get("style", "auto"), ("auto", "table", "rule"), "prompt.style")

    sheet = section("sheet")
    cfg.sheet_max_rating = _choice(
        sheet.get("max_rating", "sensitive"), ("general", "sensitive", "questionable", "explicit"), "sheet.max_rating")

    routes = data.get("route", [])
    if not isinstance(routes, list):
        raise ConfigError("[[route]] 형식이 올바르지 않습니다.")
    for r in routes:
        if not isinstance(r, dict) or "match" not in r or "to" not in r:
            raise ConfigError("[[route]] 에는 match 와 to 가 모두 있어야 합니다.")
        dest = str(r["to"])
        if Path(dest).is_absolute() or ".." in Path(dest).parts:
            raise ConfigError(f"route.to 는 프로젝트 폴더 안의 상대 경로여야 합니다: {dest}")
        cfg.routes.append((str(r["match"]), dest))

    labels = data.get("labels", {})
    if not isinstance(labels, dict):
        raise ConfigError("[labels] 형식이 올바르지 않습니다.")
    for name, raw in labels.items():
        if not isinstance(raw, dict):
            raise ConfigError(f'[labels."{name}"] 형식이 올바르지 않습니다.')
        kind = raw.get("kind", "emotion")
        if kind not in LABEL_KINDS:
            raise ConfigError(f'labels."{name}".kind 는 "emotion"(감정 표정) 또는 "scene"(장면 컷)이어야 합니다: {kind!r}')
        description = raw.get("description", "")
        if not isinstance(description, str):
            raise ConfigError(f'labels."{name}".description 은 글자여야 합니다.')
        description = " ".join(description.split())
        if len(description) > DESCRIPTION_MAX:
            raise ConfigError(f'labels."{name}".description 은 {DESCRIPTION_MAX}자 이하로 적어 주세요.')
        hidden = raw.get("hidden", False)
        if not isinstance(hidden, bool):
            raise ConfigError(f'labels."{name}".hidden 은 true 또는 false 여야 합니다.')
        cfg.labels[str(name)] = LabelRule(
            name=str(name),
            any=_weights(raw.get("any"), f'labels."{name}".any'),
            not_=_weights(raw.get("not"), f'labels."{name}".not'),
            words=_weights(raw.get("words"), f'labels."{name}".words'),
            kind=kind, description=description, hidden=hidden,
        )
    return cfg


def load_config(root: Path) -> Config:
    path = root / CONFIG_NAME
    if not path.is_file():
        raise ConfigError(f"설정 파일이 없습니다: {path}\n먼저 `emokit init` 을 실행하세요.")
    try:
        # utf-8-sig: 메모장 등이 파일 앞에 BOM 을 붙여 저장해도 읽을 수 있게
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError:
        raise ConfigError(f"{path} 는 UTF-8 로 저장해야 합니다.") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} 문법 오류: {exc}") from None
    return parse_config(root, data)


def find_root(start: Path) -> Path | None:
    """start 에서 위로 올라가며 emokit.toml 이 있는 폴더를 찾는다."""
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / CONFIG_NAME).is_file():
            return candidate
    return None
