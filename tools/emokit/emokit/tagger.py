"""이미지 태거. 기본은 PC 에서 도는 WD 태거(ONNX) 모델 + 얼굴 검출 모델.

판별 순서
  1. 그림 전체를 태거에 넣어 태그를 얻는다.
  2. 얼굴 검출 모델로 얼굴 위치를 찾고, 얼굴 주변만 잘라 태거에 한 번 더 넣는다.
     (전신·반신 스탠딩 그림은 얼굴이 작아서, 전체만 보면 표정 태그가 약하게 잡힌다.)
  3. 표정 태그는 얼굴 쪽 값을 우선하고, 전체 쪽 값은 깎아서 보탠다.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from PIL import Image

from .config import Config
from .scan import source_path
from .state import STATUS_EXCLUDED, State

Log = Callable[[str], None]

MODEL_FILE = "model.onnx"
TAGS_FILE = "selected_tags.csv"

# 얼굴 표정과 직접 관련된 태그. '확정한 이미지에서 배우기'의 비교 기준으로도 쓰인다.
# (머리색·옷 같은 외형 태그가 섞이면 같은 캐릭터끼리만 가깝게 나오기 때문에 따로 추린다.)
EXPRESSION_TAGS = frozenset("""
blush smile open_mouth closed_mouth closed_eyes sweat parted_lips teeth one_eye_closed tongue tongue_out
tears grin sweatdrop v-shaped_eyebrows upper_teeth_only nose_blush expressionless frown embarrassed
blush_stickers half-closed_eyes heart-shaped_pupils happy flying_sweatdrops wavy_mouth trembling crying
sleeping light_smile clenched_teeth shaded_face surprised light_blush anger_vein angry tearing_up
crying_with_eyes_open empty_eyes raised_eyebrows jitome naughty_face furrowed_brow wide-eyed serious smirk
pout full-face_blush licking_lips smug wince chestnut_mouth triangle_mouth laughing drunk evil_smile scared
annoyed constricted_pupils sad light_frown nervous seductive_smile zzz ear_blush nervous_sweating shouting
sleepy yawning shy glaring lower_teeth_only teardrop turn_pale yandere streaming_tears raised_eyebrow
crazy_eyes half-closed_eye sideways_mouth evil_grin nervous_smile gloom_(expression) thinking scowl
puckered_lips dot_mouth jealous screaming sigh grimace false_smile confused worried happy_tears crazy_smile
doyagao pain flustered wiping_tears disgust excited aroused blank_stare bored pursed_lips rectangular_mouth
crazy panicking determined flying_teardrops depressed forced_smile symbol-shaped_pupils star-shaped_pupils
spoken_ellipsis spoken_anger_vein spoken_sweatdrop spoken_blush
:d :o :3 ^_^ ;d >_< ? ... :< :p ! @_@ :q +_+ =_= o_o :t ;) !? :> >:) :/ !! 0_0 ;o d: :| 3: xd ;p >:( :>=
;q ?? :i >_o o3o ;3 u_u :x x_x ._. c: >o< x3 ...? ;(
""".split())

KEEP_EXPRESSION_MIN = 0.02   # 표정 태그는 약하게 잡혀도 남긴다
KEEP_GENERAL_MIN = 0.20      # 그 밖의 태그는 참고용으로 뚜렷한 것만
KEEP_GENERAL_TOP = 40
FULL_IMAGE_DISCOUNT = 0.6    # 얼굴을 찾았을 때, 전체 그림에서 나온 표정 태그를 얼마나 믿을지
FACE_CROP_SCALE = 1.5        # 얼굴 상자 대비 잘라낼 정사각형의 크기 (머리카락·눈썹·턱 포함)
FACE_INPUT = 640
FACE_DEFAULT_THRESHOLD = 0.307


class TaggerError(Exception):
    pass


@dataclass
class TagResult:
    tags: dict[str, float]
    face: list[float] | None = None   # [x0, y0, x1, y1] 원본 픽셀 기준
    rating: str = ""                  # general | sensitive | questionable | explicit


class Tagger(Protocol):
    name: str

    def tag_images(self, paths: list[Path]) -> list[TagResult | Exception]: ...


def model_home() -> Path:
    env = os.environ.get("EMOKIT_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "emokit"
    return Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "emokit"


def _download(url: str, dest: Path, log: Log) -> None:
    """이어받기를 지원하는 단순 다운로드."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "emokit"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have:  # 이미 다 받은 상태
            os.replace(part, dest)
            return
        raise TaggerError(f"다운로드 실패 ({exc.code}): {url}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise TaggerError(f"다운로드 실패: {url}\n  {exc}") from None
    with resp:
        resumed = resp.status == 206
        if not resumed:
            have = 0
        length = resp.headers.get("Content-Length")
        total = have + int(length) if length else 0
        done = have
        last_pct = -1
        with part.open("ab" if resumed else "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total > (8 << 20):
                    pct = done * 100 // total
                    if pct >= last_pct + 5:
                        last_pct = pct
                        log(f"  {dest.name}: {pct}% ({done // (1 << 20)}MB / {total // (1 << 20)}MB)")
    if total and done != total:
        raise TaggerError(f"다운로드가 중간에 끊겼습니다. 다시 실행하면 이어서 받습니다: {dest.name}")
    os.replace(part, dest)


def _endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _local_dir(cfg: Config, value: str) -> Path:
    base = Path(value).expanduser()
    return base if base.is_absolute() else cfg.root / base


def ensure_model(cfg: Config, log: Log = print) -> tuple[Path, Path]:
    """태거의 model.onnx 와 selected_tags.csv 경로. 없으면 내려받는다."""
    if cfg.tagger_model_dir:
        base = _local_dir(cfg, cfg.tagger_model_dir)
        onnx, tags = base / MODEL_FILE, base / TAGS_FILE
        if not onnx.is_file() or not tags.is_file():
            raise TaggerError(f"tagger.model_dir 에 {MODEL_FILE} 와 {TAGS_FILE} 가 있어야 합니다: {base}")
        return onnx, tags
    base = model_home() / "models" / cfg.tagger_repo.replace("/", "__")
    onnx, tags = base / MODEL_FILE, base / TAGS_FILE
    for path in (tags, onnx):
        if not path.is_file():
            log(f"모델 파일을 내려받습니다: {cfg.tagger_repo}/{path.name}")
            _download(f"{_endpoint()}/{cfg.tagger_repo}/resolve/main/{path.name}", path, log)
    return onnx, tags


def ensure_face_model(cfg: Config, log: Log = print) -> tuple[Path, float]:
    """얼굴 검출 모델 경로와 권장 임계값."""
    if cfg.face_model_dir:
        base = _local_dir(cfg, cfg.face_model_dir)
        if not (base / MODEL_FILE).is_file():
            raise TaggerError(f"tagger.face_model_dir 에 {MODEL_FILE} 가 있어야 합니다: {base}")
    else:
        base = model_home() / "models" / cfg.face_repo.replace("/", "__") / cfg.face_model
        for name in ("threshold.json", MODEL_FILE):
            path = base / name
            if not path.is_file():
                log(f"모델 파일을 내려받습니다: {cfg.face_repo}/{cfg.face_model}/{name}")
                _download(f"{_endpoint()}/{cfg.face_repo}/resolve/main/{cfg.face_model}/{name}", path, log)
    threshold = FACE_DEFAULT_THRESHOLD
    try:
        threshold = float(json.loads((base / "threshold.json").read_text(encoding="utf-8"))["threshold"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return base / MODEL_FILE, threshold


def load_tag_table(csv_path: Path) -> tuple[list[str], list[int], list[int]]:
    """(태그 이름 목록, 일반 태그의 인덱스 목록, 수위 태그의 인덱스 목록)"""
    names: list[str] = []
    general: list[int] = []
    rating: list[int] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            names.append(row["name"])
            if row.get("category") == "0":
                general.append(i)
            elif row.get("category") == "9":
                rating.append(i)
    if not names:
        raise TaggerError(f"태그 목록이 비어 있습니다: {csv_path}")
    return names, general, rating


def merge_tags(full: dict[str, float], face: dict[str, float] | None) -> dict[str, float]:
    """전체 그림과 얼굴 확대의 결과를 합친다. 표정 태그는 얼굴 쪽을 우선한다."""
    if face is None:
        return dict(full)
    out = {t: p for t, p in full.items() if t not in EXPRESSION_TAGS}
    for tag in EXPRESSION_TAGS:
        p = max(face.get(tag, 0.0), FULL_IMAGE_DISCOUNT * full.get(tag, 0.0))
        if p > 0:
            out[tag] = p
    return out


def select_tags(probs: dict[str, float]) -> dict[str, float]:
    """상태 파일에 남길 태그만 고른다."""
    kept = {t: p for t, p in probs.items() if t in EXPRESSION_TAGS and p >= KEEP_EXPRESSION_MIN}
    others = sorted(
        ((t, p) for t, p in probs.items() if t not in EXPRESSION_TAGS and p >= KEEP_GENERAL_MIN),
        key=lambda tp: -tp[1],
    )[:KEEP_GENERAL_TOP]
    kept.update(others)
    return {t: round(float(p), 4) for t, p in kept.items()}


def open_first_frame(path: Path) -> Image.Image:
    """첫 프레임을 RGBA 로 읽는다. 파일 핸들은 바로 닫는다(Windows 에서 파일이 잠기지 않게)."""
    with Image.open(path) as im:
        try:
            im.seek(0)
        except (EOFError, AttributeError):
            pass
        return im.convert("RGBA")


def on_white(rgba: Image.Image) -> Image.Image:
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")


def face_crop_box(face: list[float], scale: float) -> tuple[int, int, int, int]:
    """얼굴 상자를 중심으로 한 정사각형. 그림 밖으로 나가도 된다(빈 곳은 투명)."""
    x0, y0, x1, y1 = face
    side = max(x1 - x0, y1 - y0) * scale
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)


def _providers(ort, cfg: Config) -> list[str]:
    if cfg.providers == "cpu":
        return ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    return [
        p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider")
        if p in available
    ] + ["CPUExecutionProvider"]


def _session(ort, path: Path, cfg: Config):
    try:
        return ort.InferenceSession(str(path), providers=_providers(ort, cfg))
    except Exception:
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


class FaceDetector:
    """deepghs/anime_face_detection 의 YOLOv8 계열 ONNX 모델. 출력은 (1, 5, N): cx, cy, w, h, 확신도."""

    def __init__(self, ort, np, path: Path, threshold: float, cfg: Config):
        self._np = np
        self.threshold = threshold
        self.session = _session(ort, path, cfg)
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, rgba: Image.Image) -> list[float] | None:
        """가장 확실한 얼굴 하나의 [x0, y0, x1, y1]. 없으면 None."""
        np = self._np
        rgb = on_white(rgba)
        w, h = rgb.size
        ratio = min(FACE_INPUT / w, FACE_INPUT / h)
        nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
        board = Image.new("RGB", (FACE_INPUT, FACE_INPUT), (114, 114, 114))
        ox, oy = (FACE_INPUT - nw) // 2, (FACE_INPUT - nh) // 2
        board.paste(rgb.resize((nw, nh), Image.BILINEAR), (ox, oy))
        x = (np.asarray(board, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0][0]
        if out.shape[0] < out.shape[1]:
            out = out.T                                   # (N, 5)
        best = int(out[:, 4].argmax())
        cx, cy, bw, bh, conf = (float(v) for v in out[best, :5])
        if conf < self.threshold or bw <= 1 or bh <= 1:
            return None
        return [
            round((cx - bw / 2 - ox) / ratio, 1), round((cy - bh / 2 - oy) / ratio, 1),
            round((cx + bw / 2 - ox) / ratio, 1), round((cy + bh / 2 - oy) / ratio, 1),
        ]


class WDTagger:
    """SmilingWolf 의 WD 태거 v3 계열 ONNX 모델."""

    def __init__(self, cfg: Config, log: Log = print):
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise TaggerError(
                "로컬 모델을 돌리려면 onnxruntime 이 필요합니다.\n"
                "  설치:  py -m pip install onnxruntime"
            ) from exc
        self._np = np
        onnx_path, tags_path = ensure_model(cfg, log)
        self.tag_names, self.general_idx, self.rating_idx = load_tag_table(tags_path)
        self.session = _session(ort, onnx_path, cfg)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        batch, height, _width, _ = inp.shape
        self.size = int(height)
        self.fixed_batch = isinstance(batch, int) and batch == 1
        self.batch_size = 1 if self.fixed_batch else cfg.batch_size
        self.name = f"wd:{cfg.tagger_repo}"
        self.detector: FaceDetector | None = None
        if cfg.focus == "face":
            try:
                face_path, threshold = ensure_face_model(cfg, log)
                self.detector = FaceDetector(ort, np, face_path, threshold, cfg)
                self.name += f"+face:{cfg.face_model}"
            except TaggerError as exc:
                log(f"주의: 얼굴 검출 모델을 쓸 수 없어 전체 그림만으로 판별합니다.\n  {exc}")

    def _prepare(self, rgba: Image.Image):
        """모델 제작자의 참조 구현과 같은 전처리: 흰 바탕 합성 → 정사각 패딩 → 리사이즈 → BGR."""
        np = self._np
        rgb = on_white(rgba)
        side = max(rgb.size)
        padded = Image.new("RGB", (side, side), (255, 255, 255))
        padded.paste(rgb, ((side - rgb.size[0]) // 2, (side - rgb.size[1]) // 2))
        if side != self.size:
            padded = padded.resize((self.size, self.size), Image.BICUBIC)
        return np.asarray(padded, dtype=np.float32)[:, :, ::-1]

    def _infer(self, arrays: list) -> list[tuple[dict[str, float], str]]:
        """배열마다 (태그 → 세기, 수위)."""
        np = self._np
        if not arrays:
            return []
        batch = np.ascontiguousarray(np.stack(arrays, axis=0))
        if self.fixed_batch:
            preds = np.concatenate(
                [self.session.run([self.output_name], {self.input_name: batch[j:j + 1]})[0] for j in range(len(arrays))],
                axis=0,
            )
        else:
            preds = self.session.run([self.output_name], {self.input_name: batch})[0]
        out = []
        for row in preds:
            tags = {self.tag_names[k]: float(row[k]) for k in self.general_idx if row[k] >= KEEP_EXPRESSION_MIN}
            rating = self.tag_names[max(self.rating_idx, key=lambda k: row[k])] if self.rating_idx else ""
            out.append((tags, rating))
        return out

    def tag_images(self, paths: list[Path]) -> list[TagResult | Exception]:
        results: list[TagResult | Exception] = [TaggerError("처리되지 않음")] * len(paths)
        full_arrays, face_arrays = [], []
        index: list[int] = []
        faces: list[list[float] | None] = []
        for i, path in enumerate(paths):
            try:
                rgba = open_first_frame(path)
                full = self._prepare(rgba)
                face = self.detector.detect(rgba) if self.detector else None
                if face is not None:
                    face_arrays.append(self._prepare(rgba.crop(face_crop_box(face, FACE_CROP_SCALE))))
                full_arrays.append(full)
                faces.append(face)
                index.append(i)
            except Exception as exc:
                results[i] = exc
        full_tags = self._infer(full_arrays)
        face_tags = iter(self._infer(face_arrays))
        for i, (full_one, rating), face in zip(index, full_tags, faces):
            merged = merge_tags(full_one, next(face_tags)[0] if face is not None else None)
            results[i] = TagResult(select_tags(merged), face, rating)   # 수위는 그림 전체를 보고 정한다
        return results


class SidecarTagger:
    """이미지 옆의 <파일명>.tags.json ({"smile": 0.9, ...}) 을 읽는다. 다른 도구의 결과를 가져올 때 쓴다."""

    name = "sidecar"
    batch_size = 64

    def tag_images(self, paths: list[Path]) -> list[TagResult | Exception]:
        out: list[TagResult | Exception] = []
        for path in paths:
            candidates = [path.with_name(path.name + ".tags.json"), path.with_suffix(".tags.json")]
            side = next((c for c in candidates if c.is_file()), None)
            if side is None:
                out.append(TaggerError(f"태그 파일이 없습니다: {candidates[0].name}"))
                continue
            try:
                raw = json.loads(side.read_text(encoding="utf-8"))
                rating = str(raw.pop("_rating", ""))
                out.append(TagResult({str(k): round(float(v), 4) for k, v in raw.items()}, None, rating))
            except Exception as exc:
                out.append(exc)
        return out


def expected_name(cfg: Config) -> str:
    """이 설정으로 만든 태거가 가질 이름. 모델을 불러오지 않고도 '다시 판별해야 하는가'를 알 수 있다."""
    if cfg.tagger_backend == "sidecar":
        return SidecarTagger.name
    name = f"wd:{cfg.tagger_repo}"
    return name + (f"+face:{cfg.face_model}" if cfg.focus == "face" else "")


def make_tagger(cfg: Config, log: Log = print) -> Tagger:
    if cfg.tagger_backend == "sidecar":
        return SidecarTagger()
    return WDTagger(cfg, log)


def tag_all(cfg: Config, state: State, tagger: Tagger, force: bool = False, log: Log = print,
            progress: Callable[[int, int], None] | None = None,
            stop: Callable[[], bool] | None = None) -> dict[str, int]:
    """아직 태그가 없는 항목(또는 다른 모델로 태그한 항목)에 태그를 붙인다.

    progress(끝낸 장수, 전체 장수) 는 묶음마다 불린다. stop() 이 True 를 돌려주면
    다음 묶음 전에 멈추고(지금까지 한 것은 저장), stats["stopped"] = 1 로 알린다.
    """
    todo = []
    for item in state.live():
        if item.status == STATUS_EXCLUDED:
            continue
        if item.tagged and item.tagger == tagger.name and not force:
            continue
        path = source_path(cfg, item)
        if path is None:
            continue
        todo.append((item, path))
    stats = {"tagged": 0, "failed": 0, "no_face": 0, "stopped": 0}
    size = max(1, getattr(tagger, "batch_size", 16))
    wants_face = getattr(tagger, "detector", None) is not None
    if progress:
        progress(0, len(todo))
    for start in range(0, len(todo), size):
        if stop is not None and stop():
            stats["stopped"] = 1
            state.save()
            break
        chunk = todo[start:start + size]
        results = tagger.tag_images([p for _, p in chunk])
        for (item, path), res in zip(chunk, results):
            if isinstance(res, Exception):
                stats["failed"] += 1
                log(f"  태그 실패: {path.name}: {res}")
                continue
            if item.face != res.face:   # 얼굴 위치가 바뀌면 검수 화면의 얼굴 썸네일도 다시 만들어야 한다
                (cfg.cache_dir / "thumbs" / f"{item.id}.face.webp").unlink(missing_ok=True)
            item.tags = res.tags
            item.face = res.face
            item.rating = res.rating
            item.tagger = tagger.name
            stats["tagged"] += 1
            if wants_face and res.face is None:
                stats["no_face"] += 1
        done = min(start + size, len(todo))
        if progress:
            progress(done, len(todo))
        if (start // size) % 5 == 4 or done == len(todo):
            log(f"  판별 {done}/{len(todo)}")
            state.save()
    return stats
