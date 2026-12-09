"""태그 → 표정 이름 판별. 규칙 점수와 '확정한 이미지에서 배운 점수'를 섞는다."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import Config, LabelRule
from .state import STATUS_AUTO, STATUS_CONFIRMED, STATUS_NEW, Item, State
from .tagger import EXPRESSION_TAGS

_VOCAB = sorted(EXPRESSION_TAGS)
_VOCAB_INDEX = {t: i for i, t in enumerate(_VOCAB)}
KNN_TEMPERATURE = 0.05
KNN_MAX_WEIGHT = 0.75
KNN_HALF = 12  # 확정 이미지가 이만큼이면 규칙과 반반으로 섞는다


def rule_score(rule: LabelRule, tags: dict[str, float]) -> float:
    """any 는 noisy-OR 로 합치고, not 은 곱해서 깎는다. 결과는 0~1."""
    miss = 1.0
    for tag, weight in rule.any.items():
        miss *= 1.0 - weight * tags.get(tag, 0.0)
    score = 1.0 - miss
    for tag, weight in rule.not_.items():
        score *= 1.0 - weight * tags.get(tag, 0.0)
    return max(0.0, min(1.0, score))


def rule_scores(cfg: Config, tags: dict[str, float]) -> dict[str, float]:
    return {name: rule_score(rule, tags) for name, rule in cfg.labels.items()}


def unknown_rule_tags(cfg: Config, known: Iterable[str]) -> dict[str, list[str]]:
    """규칙에 적힌 태그 중 모델이 모르는 것. {표정: [태그...]}"""
    known_set = set(known)
    out: dict[str, list[str]] = {}
    for name, rule in cfg.labels.items():
        bad = [t for t in list(rule.any) + list(rule.not_) if t not in known_set]
        if bad:
            out[name] = bad
    return out


def feature_vector(tags: dict[str, float]) -> np.ndarray:
    vec = np.zeros(len(_VOCAB), dtype=np.float32)
    for tag, p in tags.items():
        idx = _VOCAB_INDEX.get(tag)
        if idx is not None:
            vec[idx] = p
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class Learner:
    """사람이 확정한 이미지를 본보기로 삼아, 비슷한 태그 분포의 이미지에 같은 표정을 추천한다."""

    def __init__(self, cfg: Config, state: State):
        self.cfg = cfg
        examples = [
            i for i in state.live()
            if i.status == STATUS_CONFIRMED and i.label and i.tags
        ]
        self.ids = [i.id for i in examples]
        self.labels = [i.label for i in examples]
        self.characters = [i.character for i in examples]
        self.matrix = (
            np.stack([feature_vector(i.tags) for i in examples])
            if examples else np.zeros((0, len(_VOCAB)), dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.ids)

    def scores(self, item: Item) -> tuple[dict[str, float], float]:
        """({표정: 점수}, 섞는 비율). 본보기가 모자라면 비율은 0."""
        n_all = len(self.ids)
        if n_all < self.cfg.knn_min_examples:
            return {}, 0.0
        mask = np.array([iid != item.id for iid in self.ids])
        same = np.array([c == item.character for c in self.characters]) & mask
        pool = same if int(same.sum()) >= self.cfg.knn_min_examples else mask
        n = int(pool.sum())
        if n == 0:
            return {}, 0.0
        vec = feature_vector(item.tags)
        if not vec.any():
            return {}, 0.0
        idx = np.nonzero(pool)[0]
        sims = self.matrix[idx] @ vec
        order = np.argsort(-sims)[: self.cfg.knn_k]
        top = float(sims[order[0]])
        if top <= 0:
            return {}, 0.0
        weights = np.exp((sims[order] - top) / KNN_TEMPERATURE)
        total = float(weights.sum())
        out: dict[str, float] = {}
        for w, j in zip(weights, order):
            label = self.labels[idx[j]]
            out[label] = out.get(label, 0.0) + float(w) / total * top
        beta = min(KNN_MAX_WEIGHT, n / (n + KNN_HALF))
        return out, beta


def combined_scores(cfg: Config, item: Item, learner: Learner | None) -> dict[str, float]:
    rules = rule_scores(cfg, item.tags)
    if learner is None:
        return rules
    knn, beta = learner.scores(item)
    if beta <= 0:
        return rules
    labels = set(rules) | set(knn)
    return {l: (1 - beta) * rules.get(l, 0.0) + beta * knn.get(l, 0.0) for l in labels}


def classify_item(cfg: Config, item: Item, learner: Learner | None = None) -> None:
    """item.auto_* 를 채운다. 확정·제외 상태는 건드리지 않는다."""
    if not item.tags:
        item.auto_label, item.auto_score, item.auto_margin, item.alts = None, 0.0, 0.0, []
        return
    scores = combined_scores(cfg, item, learner)
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    item.alts = [[l, round(s, 4)] for l, s in ranked[:5] if s > 0.01]
    if not ranked or ranked[0][1] < cfg.min_score:
        item.auto_label = cfg.fallback_label or (ranked[0][0] if ranked else None)
        item.auto_score = round(ranked[0][1], 4) if ranked else 0.0
        item.auto_margin = 0.0
    else:
        item.auto_label = ranked[0][0]
        item.auto_score = round(ranked[0][1], 4)
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        item.auto_margin = round(ranked[0][1] - second, 4)
    if item.status == STATUS_NEW:
        item.status = STATUS_AUTO


def needs_review(cfg: Config, item: Item) -> bool:
    if item.status not in (STATUS_NEW, STATUS_AUTO):
        return False
    if not item.auto_label:
        return True
    return item.auto_score < cfg.review_below or item.auto_margin < cfg.review_margin


def relabel(cfg: Config, state: State) -> dict[str, int]:
    """확정되지 않은 모든 항목의 자동 판별을 다시 계산한다."""
    learner = Learner(cfg, state)
    stats = {"classified": 0, "untagged": 0, "needs_review": 0, "examples": len(learner)}
    for item in state.live():
        if item.status not in (STATUS_NEW, STATUS_AUTO):
            continue
        if not item.tags:
            stats["untagged"] += 1
            continue
        classify_item(cfg, item, learner)
        stats["classified"] += 1
        if needs_review(cfg, item):
            stats["needs_review"] += 1
    return stats


def all_labels(cfg: Config, state: State) -> list[str]:
    """설정에 있는 표정 + 사람이 새로 만든 표정."""
    names = list(cfg.label_names)
    for name in state.custom_labels:
        if name not in names:
            names.append(name)
    seen = set(names)
    extra = sorted({i.label for i in state.items.values() if i.label and i.label not in seen})
    return names + extra
