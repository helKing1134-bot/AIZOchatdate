"""이미 이름을 붙여 둔 이미지를 정답으로 삼아, 판별이 얼마나 맞는지 잰다.

파일 이름(확장자 제외)이 표정 이름과 같으면 그 이름을 정답으로 본다.
`웃음2.png`, `웃음_2.png` 처럼 뒤에 숫자가 붙은 것도 `웃음` 으로 본다.
PeroPix 가 지은 이름(`001_웃음_0000001.png`)은 가운데의 슬롯 이름으로 본다.

이미지에 생성 프롬프트가 들어 있으면 '그림만 본 결과'와 '프롬프트까지 쓴 결과'를 나란히 잰다.
어느 쪽도 확정한 본보기는 쓰지 않는다(정답을 미리 알려 주는 셈이 되므로).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .classify import Classifier, all_labels
from .config import Config
from .naming import normalize_label
from .peropix import match_label, slot_of
from .state import STATUS_AUTO, STATUS_CONFIRMED, STATUS_EXCLUDED, STATUS_NEW, Item, State

_TRAILING_NUMBER = re.compile(r"[ _\-]*\d+$")
_HAS_DIGIT = re.compile(r"\d")
MAX_NAME_AS_LABEL = 20


@dataclass
class EvalRow:
    file: str
    set_name: str
    truth: str
    predicted: str          # 지금 설정으로 판별한 결과 (프롬프트가 있으면 프롬프트까지 쓴 결과)
    score: float
    rank: int | None        # 정답 표정이 점수 순으로 몇 번째였나. 점수를 받을 수 없는 표정이면 None
    ok: bool
    plain_predicted: str = ""   # 그림만 본 결과
    plain_score: float = 0.0
    plain_rank: int | None = None
    plain_ok: bool = False
    has_prompt: bool = False    # 이 이미지에 생성 프롬프트가 있었나


def truth_from_name(stem: str, labels: set[str]) -> str | None:
    name = normalize_label(stem)
    if name in labels:
        return name
    slot = slot_of(stem)
    if slot is not None:
        return match_label(slot[1], sorted(labels))
    base = _TRAILING_NUMBER.sub("", name)
    return base if base and base in labels else None


def name_as_new_label(stem: str) -> str | None:
    """표정 목록에 없더라도 사람이 지은 이름으로 보이면 그 이름. 숫자가 섞인 자동 생성 이름은 None."""
    base = _TRAILING_NUMBER.sub("", normalize_label(stem))
    if not base or len(base) > MAX_NAME_AS_LABEL or _HAS_DIGIT.search(base):
        return None
    return base


def _file_stem(item: Item) -> str:
    rel = item.sources[0] if item.sources else (item.library_rel or item.id)
    return Path(rel).stem


def _judge(cfg: Config, clf: Classifier, item: Item, truth: str) -> tuple[str, float, int | None]:
    ranked = clf.rank(item)
    if ranked and ranked[0][1] >= cfg.min_score:
        predicted, score = ranked[0]
    else:
        predicted, score = cfg.fallback_label, (ranked[0][1] if ranked else 0.0)
    order = [label for label, _ in ranked]
    return predicted, score, (order.index(truth) + 1 if truth in order else None)


def evaluate(cfg: Config, state: State) -> tuple[list[EvalRow], int]:
    """(평가한 줄, 이름이 표정과 맞지 않아 평가하지 못한 장수)."""
    labels = set(cfg.label_names)
    plain = Classifier(cfg, state, use_prompt=False, learn=False)
    with_prompt = Classifier(cfg, state, use_prompt=True, learn=False) if cfg.use_prompt else plain
    rows: list[EvalRow] = []
    skipped = 0
    for item in sorted(state.live(), key=lambda i: (i.set_name, _file_stem(i))):
        if item.status == STATUS_EXCLUDED or not (item.tags or item.prompt_tags):
            continue
        truth = truth_from_name(_file_stem(item), labels)
        if truth is None:
            skipped += 1
            continue
        p_pred, p_score, p_rank = _judge(cfg, plain, item, truth)
        pred, score, rank = _judge(cfg, with_prompt, item, truth)
        rows.append(EvalRow(
            file=Path(item.sources[0]).name if item.sources else _file_stem(item),
            set_name=item.set_name, truth=truth, predicted=pred, score=score, rank=rank, ok=pred == truth,
            plain_predicted=p_pred, plain_score=p_score, plain_rank=p_rank, plain_ok=p_pred == truth,
            has_prompt=bool(item.prompt_tags) and cfg.use_prompt,
        ))
    return rows, skipped


def _summary(rows: list[EvalRow], plain: bool) -> tuple[int, int]:
    ok = sum((r.plain_ok if plain else r.ok) for r in rows)
    top3 = sum(1 for r in rows if (r.plain_rank if plain else r.rank) is not None and (r.plain_rank if plain else r.rank) <= 3)
    return ok, top3


def eval_markdown(rows: list[EvalRow], skipped: int) -> str:
    if not rows:
        return "이름이 표정과 같은 이미지가 없어 평가하지 않았습니다.\n"
    n = len(rows)
    compare = any(r.has_prompt for r in rows)
    ok, top3 = _summary(rows, plain=False)
    out = [f"이름이 붙어 있던 이미지 {n}장을 정답으로 삼았습니다. 확정한 본보기는 쓰지 않고 규칙만으로 잰 결과입니다.", ""]
    if compare:
        p_ok, p_top3 = _summary(rows, plain=True)
        out += [
            "| | 추천 1순위가 정답 | 정답이 3순위 안 |",
            "|---|---:|---:|",
            f"| 그림만 보고 | {p_ok}/{n} | {p_top3}/{n} |",
            f"| 프롬프트까지 쓰고 | **{ok}/{n}** | **{top3}/{n}** |",
        ]
    else:
        out += [f"- 추천 1순위가 정답: **{ok}/{n}**", f"- 정답이 3순위 안: **{top3}/{n}**"]
    no_rule = sorted({r.truth for r in rows if r.rank is None})
    if no_rule:
        out.append(f"- 규칙이 없어 추천될 수 없는 표정: {', '.join(no_rule)}")
    if skipped:
        out += ["", f"이름이 표정과 달라 평가에서 빠진 이미지: {skipped}장"]
    rank = lambda r: "규칙 없음" if r is None else str(r)   # noqa: E731
    mark = lambda ok: "O" if ok else "X"                   # noqa: E731
    out.append("")
    if compare:
        out += ["| 파일 | 세트 | 붙여 둔 이름 | 그림만: 추천 (점수) | 일치 | 프롬프트까지: 추천 (점수) | 정답 순위 | 일치 |",
                "|---|---|---|---|:---:|---|---:|:---:|"]
        for r in rows:
            out.append(
                f"| {r.file} | {r.set_name} | {r.truth} | {r.plain_predicted} ({r.plain_score:.2f}) | {mark(r.plain_ok)} "
                f"| {r.predicted} ({r.score:.2f}) | {rank(r.rank)} | {mark(r.ok)} |")
    else:
        out += ["| 파일 | 세트 | 붙여 둔 이름 | 추천 | 점수 | 정답 순위 | 일치 |", "|---|---|---|---|---:|---:|:---:|"]
        for r in rows:
            out.append(f"| {r.file} | {r.set_name} | {r.truth} | {r.predicted} | {r.score:.2f} | {rank(r.rank)} | {mark(r.ok)} |")
    return "\n".join(out) + "\n"


def adopt_names(cfg: Config, state: State, any_name: bool = False) -> list[Item]:
    """파일 이름이 표정 이름인 이미지를 그 표정으로 확정한다.

    any_name 이면 표정 목록에 없는 이름도, 사람이 지은 이름으로 보이면 새 표정으로 받아들인다.
    이미 확정했거나 제외한 이미지는 건드리지 않는다.
    """
    labels = set(all_labels(cfg, state))
    adopted: list[Item] = []
    for item in state.live():
        if item.status not in (STATUS_NEW, STATUS_AUTO):
            continue
        stem = _file_stem(item)
        label = truth_from_name(stem, labels)
        if label is None and any_name:
            label = name_as_new_label(stem)
            if label and label not in labels:
                state.custom_labels.append(label)
                labels.add(label)
        if label:
            item.label, item.status = label, STATUS_CONFIRMED
            adopted.append(item)
    return adopted
