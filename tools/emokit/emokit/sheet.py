"""모아 보기 그림(contact sheet)과 미리 보기 표.

브라우저 검수 화면을 띄울 수 없는 곳(예: GitHub 의 자동 실행)에서, 추천 결과를 한눈에 확인하기 위한 것이다.
표정별로 얼굴을 모아 번호를 붙인 그림을 만들고, 같은 번호로 표를 만든다.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .classify import PromptContext, all_labels, needs_review, tokens_of
from .config import Config
from .scan import source_path
from .state import STATUS_CONFIRMED, STATUS_EXCLUDED, Item, State
from .tagger import face_crop_box, open_first_frame

RATING_ORDER = ["general", "sensitive", "questionable", "explicit"]
# 프롬프트에 이런 말이 있으면, 모델이 수위를 읽지 못했더라도 모아 보기 그림과 표에서 가린다
EXPLICIT_WORDS = frozenset(
    "nsfw sex nude naked nudity topless bottomless nipple pussy penis cum vaginal anal fellatio paizuri handjob genital guro".split()
)
TILE = 168
CAPTION = 36
GAP = 8
HEADER = 34
COLUMNS = 8
PER_SHEET = 96
FACE_SCALE = 1.9

BG = (52, 55, 60)
WELL = (31, 33, 36)
INK = (241, 239, 233)
DIM = (169, 172, 179)
COLORS = {"confirmed": (95, 201, 168), "auto": (143, 180, 255), "review": (242, 184, 75)}

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/gulim.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/Library/Fonts/AppleGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
_FONT_GLOBS = ["/usr/share/fonts/**/*CJK*.tt[cf]", "/usr/share/fonts/**/Nanum*.ttf", "/usr/share/fonts/**/*CJK*.otf"]


def find_korean_font() -> str | None:
    """한글을 그릴 수 있는 글꼴 파일. EMOKIT_FONT 환경 변수가 있으면 그것을 쓴다."""
    env = os.environ.get("EMOKIT_FONT")
    if env and Path(env).is_file():
        return env
    for cand in _FONT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    for pattern in _FONT_GLOBS:
        found = sorted(glob.glob(pattern, recursive=True))
        if found:
            return found[0]
    return None


@dataclass
class PreviewRow:
    n: int
    file: str
    character: str
    set_name: str
    label: str
    score: float
    state: str          # confirmed | auto | review
    hidden: bool        # 수위 때문에 그림에서 가렸는가
    rating: str
    words: str = ""     # 프롬프트에서 그 그림만의 말 (가린 그림은 비움)


def _state_of(cfg: Config, item: Item) -> str:
    if item.status == STATUS_CONFIRMED:
        return "confirmed"
    return "review" if needs_review(cfg, item) else "auto"


def is_hidden(cfg: Config, item: Item) -> bool:
    """수위 상한을 넘는 그림인가. 모델이 읽은 수위와 프롬프트의 말을 함께 본다."""
    limit = RATING_ORDER.index(cfg.sheet_max_rating)
    if item.rating in RATING_ORDER and RATING_ORDER.index(item.rating) > limit:
        return True
    if limit < RATING_ORDER.index("explicit") and item.prompt_tags:
        return any(tokens_of(tag) & EXPLICIT_WORDS for tag in item.prompt_tags)
    return False


def preview_rows(cfg: Config, state: State, only: str = "all") -> list[tuple[PreviewRow, Item]]:
    """표정 순서 → 점수 높은 순으로 번호를 붙인다. only: all | pending | review"""
    order = {label: i for i, label in enumerate(all_labels(cfg, state))}
    picked = []
    for item in state.live():
        if item.status == STATUS_EXCLUDED or not item.effective_label:
            continue
        st = _state_of(cfg, item)
        if only == "review" and st != "review":
            continue
        if only == "pending" and st == "confirmed":
            continue
        picked.append((item, st))
    picked.sort(key=lambda p: (
        order.get(p[0].effective_label, 10 ** 6), p[0].character, p[0].set_name,
        -(1.0 if p[1] == "confirmed" else p[0].auto_score), p[0].id,
    ))
    ctx = PromptContext(state) if cfg.use_prompt and any(i.prompt_tags for i, _ in picked) else None
    rows = []
    for n, (item, st) in enumerate(picked, start=1):
        name = Path(item.sources[0]).name if item.sources else Path(item.library_rel or item.id).name
        hidden = is_hidden(cfg, item)
        words = "" if hidden or ctx is None else ", ".join(t.replace("_", " ") for t, _ in ctx.distinct(item, top=5))
        rows.append((PreviewRow(
            n=n, file=name, character=item.character, set_name=item.set_name,
            label=item.effective_label or "", score=1.0 if st == "confirmed" else item.auto_score,
            state=st, hidden=hidden, rating=item.rating, words=words,
        ), item))
    return rows


def _tile_image(cfg: Config, item: Item) -> Image.Image | None:
    src = source_path(cfg, item)
    if src is None:
        return None
    im = open_first_frame(src)
    if item.face:
        im = im.crop(face_crop_box(item.face, FACE_SCALE))
    im.thumbnail((TILE, TILE), Image.LANCZOS)
    return im


def _fit(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def make_sheets(cfg: Config, rows: list[tuple[PreviewRow, Item]], out_dir: Path, stem: str = "sheet") -> list[Path]:
    """번호가 붙은 모아 보기 그림을 만든다. 한글 글꼴이 없으면 표정 이름 대신 번호(L1, L2…)를 쓴다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{stem}-*.jpg"):
        old.unlink()
    font_path = find_korean_font()
    if font_path:
        font = ImageFont.truetype(font_path, 15)
        head_font = ImageFont.truetype(font_path, 19)
    else:
        font = head_font = ImageFont.load_default()
    label_ids: dict[str, str] = {}
    for row, _ in rows:
        label_ids.setdefault(row.label, f"L{len(label_ids) + 1}")
    shown = (lambda label: label) if font_path else (lambda label: label_ids[label])

    paths: list[Path] = []
    width = GAP + COLUMNS * (TILE + GAP)
    for page, start in enumerate(range(0, len(rows), PER_SHEET), start=1):
        chunk = rows[start:start + PER_SHEET]
        # 배치 계산: 표정이 바뀔 때마다 머리띠를 넣고 줄을 바꾼다
        layout = []          # ("head", label, y) | ("tile", row, item, x, y)
        y, col, current = GAP, 0, None
        for row, item in chunk:
            if row.label != current:
                if col:
                    y += TILE + CAPTION + GAP
                layout.append(("head", row.label, y))
                y += HEADER
                col, current = 0, row.label
            elif col == COLUMNS:
                y += TILE + CAPTION + GAP
                col = 0
            layout.append(("tile", row, item, GAP + col * (TILE + GAP), y))
            col += 1
        height = y + TILE + CAPTION + GAP
        sheet = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(sheet)
        counts: dict[str, int] = {}
        for row, _ in chunk:
            counts[row.label] = counts.get(row.label, 0) + 1
        for entry in layout:
            if entry[0] == "head":
                _, label, hy = entry
                draw.text((GAP, hy + 4), f"{shown(label)}  ({counts[label]})", font=head_font, fill=INK)
                continue
            _, row, item, x, ty = entry
            draw.rectangle([x, ty, x + TILE - 1, ty + TILE - 1], fill=WELL)
            if row.hidden:
                draw.text((x + 10, ty + TILE // 2 - 8), "hidden", font=font, fill=DIM)
            else:
                try:
                    im = _tile_image(cfg, item)
                except Exception:
                    im = None
                if im is not None:
                    sheet.paste(im, (x + (TILE - im.width) // 2, ty + (TILE - im.height) // 2), im)
            color = COLORS[row.state]
            draw.rectangle([x, ty + TILE, x + TILE - 1, ty + TILE + CAPTION - 1], fill=(42, 44, 48))
            draw.rectangle([x, ty + TILE, x + 3, ty + TILE + CAPTION - 1], fill=color)
            mark = "" if row.state == "confirmed" else ("? " if row.state == "review" else "")
            pct = "" if row.state == "confirmed" else f" {round(row.score * 100)}%"
            text = _fit(draw, f"#{row.n} {mark}{shown(row.label)}{pct}", font, TILE - 14)
            draw.text((x + 9, ty + TILE + 9), text, font=font, fill=INK if row.state != "review" else color)
        path = out_dir / f"{stem}-{page}.jpg"
        sheet.save(path, "JPEG", quality=88)
        paths.append(path)
    return paths


def preview_markdown(cfg: Config, rows: list[tuple[PreviewRow, Item]], sheets: list[Path]) -> str:
    n = len(rows)
    by_state = {"confirmed": 0, "auto": 0, "review": 0}
    for row, _ in rows:
        by_state[row.state] += 1
    hidden = sum(1 for row, _ in rows if row.hidden)
    names = {"confirmed": "확정", "auto": "추천", "review": "검수 필요"}
    out = [
        f"이미지 {n}장: 확정 {by_state['confirmed']}, 추천 {by_state['auto']}, 검수 필요 {by_state['review']}",
        "",
    ]
    if sheets:
        out.append("모아 보기 그림: " + ", ".join(p.name for p in sheets) + " (그림의 번호가 아래 표의 번호입니다)")
    if hidden:
        out.append(f"수위 설정(`sheet.max_rating = \"{cfg.sheet_max_rating}\"`) 때문에 그림에서 가린 이미지: {hidden}장")
    multi_char = len({row.character for row, _ in rows}) > 1
    with_words = any(row.words for row, _ in rows)
    head = "| # | 파일 | " + ("캐릭터 | " if multi_char else "") + "세트 | 표정 | 점수 | 상태 |" + (" 프롬프트에서 이 그림만의 말 |" if with_words else "")
    out += ["", head, "|---:|---|" + ("---|" if multi_char else "") + "---|---|---:|---|" + ("---|" if with_words else "")]
    for row, _ in rows:
        score = "" if row.state == "confirmed" else f"{row.score:.2f}"
        out.append(
            f"| {row.n} | {row.file} | " + (f"{row.character} | " if multi_char else "")
            + f"{row.set_name} | {row.label} | {score} | {names[row.state]} |"
            + (f" {row.words.replace('|', '/')} |" if with_words else "")
        )
    return "\n".join(out) + "\n"
