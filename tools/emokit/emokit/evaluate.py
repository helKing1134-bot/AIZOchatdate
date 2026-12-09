"""이미 이름을 붙여 둔 이미지를 정답으로 삼아, 판별이 얼마나 맞는지 잰다.

파일 이름(확장자 제외)이 표정 이름과 같으면 그 이름을 정답으로 본다.
`웃음2.png`, `웃음_2.png` 처럼 뒤에 숫자가 붙은 것도 `웃음` 으로 본다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .classify import rule_scores
from .config import Config
from .naming import normalize_label
from .state import STATUS_EXCLUDED, Item, State

_TRAILING_NUMBER = re.compile(r"[ _\-]*\d+$")


@dataclass
class EvalRow:
    file: str
    set_name: str
    truth: str
    predicted: str
    score: float
    rank: int | None      # 정답 표정이 점수 순으로 몇 번째였나. 규칙이 없는 표정이면 None
    ok: bool


def truth_from_name(stem: str, labels: set[str]) -> str | None:
    name = normalize_label(stem)
    if name in labels:
        return name
    base = _TRAILING_NUMBER.sub("", name)
    return base if base and base in labels else None


def _file_stem(item: Item) -> str:
    rel = item.sources[0] if item.sources else (item.library_rel or item.id)
    return Path(rel).stem


def evaluate(cfg: Config, state: State, extra_labels: set[str] | None = None) -> tuple[list[EvalRow], int]:
    """(평가한 줄, 이름이 표정과 맞지 않아 평가하지 못한 장수). 규칙 점수만 쓴다."""
    labels = set(cfg.label_names) | (extra_labels or set())
    rows: list[EvalRow] = []
    skipped = 0
    for item in sorted(state.live(), key=lambda i: (i.set_name, _file_stem(i))):
        if item.status == STATUS_EXCLUDED or not item.tags:
            continue
        truth = truth_from_name(_file_stem(item), labels)
        if truth is None:
            skipped += 1
            continue
        ranked = sorted(rule_scores(cfg, item.tags).items(), key=lambda kv: (-kv[1], kv[0]))
        if ranked and ranked[0][1] >= cfg.min_score:
            predicted, score = ranked[0]
        else:
            predicted, score = cfg.fallback_label, (ranked[0][1] if ranked else 0.0)
        order = [label for label, _ in ranked]
        rank = order.index(truth) + 1 if truth in order else None
        rows.append(EvalRow(
            file=Path(item.sources[0]).name if item.sources else _file_stem(item),
            set_name=item.set_name, truth=truth, predicted=predicted, score=score,
            rank=rank, ok=predicted == truth,
        ))
    return rows, skipped


def eval_markdown(rows: list[EvalRow], skipped: int) -> str:
    if not rows:
        return "이름이 표정과 같은 이미지가 없어 평가하지 않았습니다.\n"
    n = len(rows)
    top1 = sum(r.ok for r in rows)
    top3 = sum(1 for r in rows if r.rank is not None and r.rank <= 3)
    no_rule = sorted({r.truth for r in rows if r.rank is None})
    out = [
        f"이름이 붙어 있던 이미지 {n}장을 정답으로 삼았습니다.",
        "",
        f"- 추천 1순위가 정답: **{top1}/{n}**",
        f"- 정답이 3순위 안: **{top3}/{n}**",
    ]
    if no_rule:
        out.append(f"- 규칙이 없어 추천될 수 없는 표정: {', '.join(no_rule)}")
    if skipped:
        out.append(f"- 이름이 표정과 달라 평가에서 빠진 이미지: {skipped}장")
    out += ["", "| 파일 | 세트 | 붙여 둔 이름 | 추천 | 점수 | 정답 순위 | 일치 |", "|---|---|---|---|---:|---:|:---:|"]
    for r in rows:
        rank = "규칙 없음" if r.rank is None else str(r.rank)
        out.append(f"| {r.file} | {r.set_name} | {r.truth} | {r.predicted} | {r.score:.2f} | {rank} | {'O' if r.ok else 'X'} |")
    return "\n".join(out) + "\n"
