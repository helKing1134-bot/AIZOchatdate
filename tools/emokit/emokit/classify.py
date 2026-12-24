"""태그 → 표정 이름 판별.

근거는 네 가지다.
  1. 규칙 점수: 설정의 [labels] 규칙에, 그림에서 읽은 태그와 생성 프롬프트의 태그를 넣어 계산한다.
  2. 그림이 비슷한 본보기: 확정한 이미지와 표정 태그 분포가 비슷하면 같은 표정을 추천한다.
  3. 프롬프트가 비슷한 본보기: 확정한 이미지와 '그 그림만의 프롬프트 태그'가 비슷하면 같은 표정을 추천한다.
     프롬프트는 세트가 달라도 같은 말을 다시 쓰는 경우가 많아서, 한 세트만 확정해도 다른 세트로 퍼진다.
  4. 장면이 비슷한 본보기: 장면 컷(kind = "scene")으로 확정한 이미지와 전체 그림의 장면 태그(얼굴 표정 태그를 뺀 것)가
     비슷하면 그 장면 컷을 추천한다. 장면 컷은 얼굴 표정이 아니라 무엇을 하는 그림인지가 중요하기 때문이다.

숨긴 표정(hidden = true)은 어느 근거로도 추천하지 않는다.

프롬프트의 태그 가운데 그 세트의 그림 대부분에 들어 있는 것(캐릭터 생김새, 화풍 등)은 표정을 가리지 못한다.
그래서 세트 안에서 얼마나 흔한지(df)를 세어, 흔한 태그일수록 근거로 덜 쓴다.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np

from .config import Config, LabelRule
from .state import STATUS_AUTO, STATUS_CONFIRMED, STATUS_NEW, Item, State
from .tagger import EXPRESSION_TAGS

_VOCAB = sorted(EXPRESSION_TAGS)
_VOCAB_INDEX = {t: i for i, t in enumerate(_VOCAB)}
KNN_TEMPERATURE = 0.05
KNN_MAX_WEIGHT = 0.75
KNN_HALF = 12             # 확정 이미지가 이만큼이면 규칙과 반반으로 섞는다

MIN_SET_FOR_DF = 4        # 세트에 프롬프트 있는 그림이 이만큼은 있어야 '흔한 태그'를 가린다
EXACT_PROMPT = 0.95       # 규칙의 태그가 프롬프트에 그대로 있을 때의 근거
WORD_PROMPT = 0.70        # 규칙의 낱말이 프롬프트 태그 안에 들어 있을 때 (sad → sad_expression)
DESIGN_DISCOUNT = 0.7     # 프롬프트에 늘 적혀 있는 생김새 태그를, 그림에서 읽은 값에서 깎는 정도
NEGATED_DISCOUNT = 0.3    # 프롬프트가 'no_blush' 처럼 부정한 태그를 그림에서 읽었을 때 남기는 비율
PROMPT_MATCH_MIN = 0.35   # 프롬프트 유사도가 이보다 낮으면 본보기로 치지 않는다
SCENE_FACE_DISCOUNT = 0.6 # 장면 컷 규칙에서, 얼굴을 우선해 읽은 표정 태그를 전체 그림 수준으로 낮춰 믿는 정도
SCENE_MATCH_MIN = 0.5     # 장면 유사도(세트 평균을 뺀 코사인)가 이보다 낮으면 본보기로 치지 않는다
SCENE_WEIGHT = 0.85       # 장면 유사도를 점수로 바꿀 때 곱하는 값
SCENE_DOMINANT = 0.6      # 장면 컷 점수가 이 이상이면, 그 그림의 얼굴 표정은 장면의 일부로 보고
EMOTION_UNDER_SCENE = 0.6 #   감정 표정 점수를 이만큼으로 낮춘다 (장면 컷에도 늘 얼굴 표정이 있기 때문)
NEGATIONS = ("no_", "without_", "not_")

_SPLIT = re.compile(r"[_\-\s]+")
_ALIASES = {"eyed": "eye"}

# 프롬프트에 자유롭게 적는 감정 말을 가족으로 묶는다. 규칙의 words 에 가족 이름(왼쪽)을 적으면 오른쪽 말도 찾는다.
WORD_FAMILIES = {
    "scared": "terrified frightened afraid fear fearful horror horrified dread terror",
    "angry": "anger furious fury rage enraged wrath mad",
    "annoyed": "irritated irritation displeased tsk grumpy",
    "sad": "sadness sorrow sorrowful melancholy melancholic grief lonely downcast gloomy miserable mournful",
    "despair": "hopeless hopelessness devastated despairing anguish",
    "happy": "joy joyful cheerful delighted glad happiness",
    "surprised": "surprise shocked shock astonished startled amazed",
    "shy": "bashful timid shyness",
    "contempt": "scorn disdain condescending contemptuous sneer sneering mocking superior haughty",
    "smug": "arrogant cocky",
    "playful": "teasing tease mischievous mischief cheeky impish",
    "relief": "relieved relaxed",
    "bored": "boredom uninterested listless apathetic indifferent",
    "serious": "focused focus concentrating concentration stern solemn",
    "threat": "threatening menacing menace intimidating ominous",
    "pain": "pained hurt agony suffering painful",
    "disgust": "disgusted revulsion repulsed",
    "sleepy": "drowsy tired exhausted",
    "insane": "insanity crazy madness deranged manic psychotic unhinged",
}
LISTED_WORD = 0.90        # 규칙의 words 에 적은 낱말(또는 그 가족)이 프롬프트에 있을 때의 근거


# ── 태그 표기 맞추기 ─────────────────────────────────────────────
def _stem(token: str) -> str:
    token = _ALIASES.get(token, token)
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def canon(tag: str) -> str:
    """'half-closed_eyes' 와 'half_closed_eyes' 를 같은 것으로 본다."""
    return "_".join(_stem(t) for t in _SPLIT.split(tag.lower()) if t)


def tokens_of(tag: str) -> frozenset[str]:
    return frozenset(_stem(t) for t in _SPLIT.split(tag.lower()) if t)


def _wordlike(tokens: frozenset[str]) -> bool:
    return bool(tokens) and all(t.isalpha() and len(t) >= 3 for t in tokens)


_FAMILY_OF = {_stem(w): head for head, words in WORD_FAMILIES.items() for w in (head + " " + words).split()}


def family_of(token: str) -> str:
    """낱말이 속한 가족 이름. 가족이 없으면 낱말 그대로."""
    return _FAMILY_OF.get(token, token)


# ── 세트 안에서 프롬프트 태그가 얼마나 흔한가 ────────────────────
class PromptContext:
    def __init__(self, state: State):
        groups: dict[tuple[str, str], list[Item]] = {}
        everyone: list[Item] = []
        for item in state.live():
            if item.prompt_tags:
                groups.setdefault((item.character, item.set_name), []).append(item)
                everyone.append(item)
        self._set_df = {key: self._df(items) for key, items in groups.items() if len(items) >= MIN_SET_FOR_DF}
        self._all_df = self._df(everyone) if len(everyone) >= MIN_SET_FOR_DF else {}

    @staticmethod
    def _df(items: list[Item]) -> dict[str, float]:
        counts: dict[str, int] = {}
        for item in items:
            for key in {canon(t) for t in item.prompt_tags}:
                counts[key] = counts.get(key, 0) + 1
        return {key: c / len(items) for key, c in counts.items()}

    def df(self, item: Item, key: str) -> float:
        """이 태그가 그 그림의 세트(또는 프로젝트 전체)에서 차지하는 비율. 0~1."""
        in_set = self._set_df.get((item.character, item.set_name), {}).get(key, 0.0)
        return max(in_set, self._all_df.get(key, 0.0))

    def weights(self, item: Item) -> dict[str, float]:
        """그 그림의 프롬프트 태그 → 무게. 흔한 태그와 약하게 적은 태그일수록 가볍다."""
        out: dict[str, float] = {}
        for tag, factor in item.prompt_tags.items():
            key = canon(tag)
            w = (1.0 - self.df(item, key)) ** 2 * min(1.0, factor)
            if w > 0.01:
                out[key] = max(out.get(key, 0.0), w)
        return out

    def distinct(self, item: Item, top: int = 12) -> list[tuple[str, float]]:
        """그 그림만의 프롬프트 태그 (화면에 보여 주기 위한 것)."""
        best: dict[str, tuple[str, float]] = {}
        for tag, factor in item.prompt_tags.items():
            key = canon(tag)
            w = (1.0 - self.df(item, key)) ** 2 * min(1.0, factor)
            if w >= 0.25 and (key not in best or w > best[key][1]):
                best[key] = (tag, w)
        return sorted(best.values(), key=lambda tw: -tw[1])[:top]


# ── 규칙에 넣을 근거 ─────────────────────────────────────────────
class Evidence:
    """규칙이 태그 하나의 세기를 물으면, 그림에서 읽은 값과 프롬프트의 근거 중 큰 쪽을 준다."""

    def __init__(self, item: Item, ctx: PromptContext | None = None):
        self.tags = item.tags
        self._df = (lambda key: ctx.df(item, key)) if ctx is not None else (lambda key: 0.0)
        self.exact: dict[str, float] = {}
        self.phrases: list[tuple[frozenset[str], float]] = []
        self.negated: set[str] = set()
        if ctx is None:
            return
        for tag, factor in item.prompt_tags.items():
            if tag.startswith(NEGATIONS):
                self.negated.add(canon(tag.split("_", 1)[1]))
                continue
            key = canon(tag)
            strength = min(1.0, factor) * (1.0 - self._df(key))
            if strength <= 0.01:
                continue
            self.exact[key] = max(self.exact.get(key, 0.0), strength)
            self.phrases.append((tokens_of(tag), strength))

    def seen(self, tag: str) -> float:
        """그림에서 읽은 세기 (세트에 늘 적힌 생김새 태그와 프롬프트가 부정한 태그는 깎음)."""
        key = canon(tag)
        seen = self.tags.get(tag, 0.0)
        if seen:
            seen *= 1.0 - DESIGN_DISCOUNT * self._df(key)
            if key in self.negated:
                seen *= NEGATED_DISCOUNT
        return seen

    def said(self, tag: str) -> float:
        """생성 프롬프트에 적힌 정도."""
        key = canon(tag)
        said = EXACT_PROMPT * self.exact.get(key, 0.0)
        if not said and self.phrases:
            want = tokens_of(tag)
            if _wordlike(want):
                said = max((WORD_PROMPT * s for toks, s in self.phrases if want <= toks), default=0.0)
        return said

    def get(self, tag: str, default: float = 0.0) -> float:
        return max(self.seen(tag), self.said(tag), default)

    def scene(self) -> "SceneEvidence":
        return SceneEvidence(self)

    def word(self, word: str) -> float:
        """규칙의 words 에 적힌 낱말이 프롬프트에 얼마나 뚜렷이 있는가. 비슷한 말(가족)도 찾는다."""
        want = {family_of(t) for t in tokens_of(word)}
        if not want or not self.phrases:
            return 0.0
        return max((LISTED_WORD * s for toks, s in self.phrases if want <= {family_of(t) for t in toks}), default=0.0)


class SceneEvidence:
    """장면 컷 규칙에 주는 근거. 얼굴을 우선해 읽은 표정 태그는 전체 그림 수준으로 낮춰 믿고, 나머지는 같다."""

    def __init__(self, base: Evidence):
        self.base = base

    def get(self, tag: str, default: float = 0.0) -> float:
        seen = self.base.seen(tag)
        if tag in EXPRESSION_TAGS:
            seen *= SCENE_FACE_DISCOUNT
        return max(seen, self.base.said(tag), default)

    def word(self, word: str) -> float:
        return self.base.word(word)


def rule_score(rule: LabelRule, tags) -> float:
    """any 는 noisy-OR 로 합치고, not 은 곱해서 깎는다. 결과는 0~1. tags 는 dict 또는 Evidence."""
    miss = 1.0
    for tag, weight in rule.any.items():
        miss *= 1.0 - weight * tags.get(tag, 0.0)
    word = getattr(tags, "word", None)
    if word is not None:
        for name, weight in rule.words.items():
            miss *= 1.0 - weight * word(name)
    score = 1.0 - miss
    for tag, weight in rule.not_.items():
        score *= 1.0 - weight * tags.get(tag, 0.0)
    return max(0.0, min(1.0, score))


def rule_scores(cfg: Config, tags) -> dict[str, float]:
    """숨긴 표정은 빼고, 장면 컷 규칙에는 장면용 근거를 넣는다."""
    scene = tags.scene() if hasattr(tags, "scene") else tags
    return {name: rule_score(rule, scene if rule.kind == "scene" else tags)
            for name, rule in cfg.labels.items() if not rule.hidden}


def unknown_rule_tags(cfg: Config, known: Iterable[str]) -> dict[str, list[str]]:
    """규칙에 적힌 태그 중 모델이 모르는 것. {표정: [태그...]}"""
    known_set = set(known)
    out: dict[str, list[str]] = {}
    for name, rule in cfg.labels.items():
        bad = [t for t in list(rule.any) + list(rule.not_) if t not in known_set]
        if bad:
            out[name] = bad
    return out


# ── 그림이 비슷한 본보기 ─────────────────────────────────────────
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
        # 장면 컷은 얼굴 표정이 비슷하다고 같은 컷이 아니므로 SceneLearner 가 맡는다
        skip = cfg.hidden_labels | {n for n, r in cfg.labels.items() if r.kind == "scene"}
        examples = [
            i for i in state.live()
            if i.status == STATUS_CONFIRMED and i.label and i.tags and i.label not in skip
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


# ── 프롬프트가 비슷한 본보기 ─────────────────────────────────────
def prompt_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    """무게를 준 자카드 유사도. 같은 태그를 같은 무게로 가졌으면 1."""
    if not a or not b:
        return 0.0
    shared = sum(min(a[k], b[k]) for k in a.keys() & b.keys())
    total = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in a.keys() | b.keys())
    return shared / total if total > 0 else 0.0


class PromptLearner:
    """확정한 이미지와 '그 그림만의 프롬프트 태그'가 비슷한 이미지에 같은 표정을 추천한다."""

    def __init__(self, state: State, ctx: PromptContext, skip: Iterable[str] = ()):
        self.ctx = ctx
        skip = set(skip)
        self.examples: list[tuple[str, str, dict[str, float]]] = []
        for item in state.live():
            if item.status == STATUS_CONFIRMED and item.label and item.prompt_tags and item.label not in skip:
                weights = ctx.weights(item)
                if weights:
                    self.examples.append((item.id, item.label, weights))

    def __len__(self) -> int:
        return len(self.examples)

    def scores(self, item: Item) -> dict[str, float]:
        if not self.examples or not item.prompt_tags:
            return {}
        mine = self.ctx.weights(item)
        out: dict[str, float] = {}
        for example_id, label, weights in self.examples:
            if example_id == item.id:
                continue
            sim = prompt_similarity(mine, weights)
            if sim >= PROMPT_MATCH_MIN and sim > out.get(label, 0.0):
                out[label] = sim
        return out


# ── 장면이 비슷한 본보기 ─────────────────────────────────────────
class SceneLearner:
    """장면 컷으로 확정한 이미지와 전체 그림의 장면 태그가 비슷한 이미지에 그 장면 컷을 추천한다.

    얼굴 표정 태그는 빼고(무엇을 하는 그림인지만 본다), 세트 그림 모두에 있는 특징(캐릭터 생김새, 화풍)이
    유사도를 덮지 않도록 세트 평균을 빼고 비교한다. 본보기가 한 장이어도 작동한다.
    """

    def __init__(self, cfg: Config, state: State):
        scene = {n for n, r in cfg.labels.items() if r.kind == "scene" and not r.hidden}
        self.examples: list[tuple[str, str, np.ndarray]] = []
        if not scene:
            return
        tagged = [i for i in state.live() if i.tags]
        words = sorted({t for i in tagged for t in i.tags if t not in EXPRESSION_TAGS})
        self.index = {t: k for k, t in enumerate(words)}
        groups: dict[tuple[str, str], list[np.ndarray]] = {}
        for i in tagged:
            groups.setdefault((i.character, i.set_name), []).append(self._raw(i))
        everyone = [v for vs in groups.values() for v in vs]
        self.all_mean = np.mean(everyone, axis=0) if len(everyone) >= MIN_SET_FOR_DF else None
        self.means = {k: np.mean(vs, axis=0) for k, vs in groups.items() if len(vs) >= MIN_SET_FOR_DF}
        for i in tagged:
            if i.status == STATUS_CONFIRMED and i.label in scene:
                vec = self.vector(i)
                if vec.any():
                    self.examples.append((i.id, i.label, vec))

    def __len__(self) -> int:
        return len(self.examples)

    def _raw(self, item: Item) -> np.ndarray:
        vec = np.zeros(len(self.index), dtype=np.float32)
        for tag, p in item.tags.items():
            k = self.index.get(tag)
            if k is not None:
                vec[k] = p
        return vec

    def vector(self, item: Item) -> np.ndarray:
        vec = self._raw(item)
        mean = self.means.get((item.character, item.set_name), self.all_mean)
        if mean is not None:
            vec = vec - mean
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def scores(self, item: Item) -> dict[str, float]:
        if not self.examples or not item.tags:
            return {}
        vec = self.vector(item)
        if not vec.any():
            return {}
        out: dict[str, float] = {}
        for example_id, label, example in self.examples:
            if example_id == item.id:
                continue
            sim = float(vec @ example)
            if sim >= SCENE_MATCH_MIN:
                out[label] = max(out.get(label, 0.0), SCENE_WEIGHT * sim)
        return out


# ── 합치기 ───────────────────────────────────────────────────────
class Classifier:
    """판별에 필요한 것을 한 번 준비해 두고 여러 이미지에 쓴다."""

    def __init__(self, cfg: Config, state: State, use_prompt: bool | None = None, learn: bool = True):
        self.cfg = cfg
        prompt_on = cfg.use_prompt if use_prompt is None else use_prompt
        self.ctx = PromptContext(state) if prompt_on else None
        self.learner = Learner(cfg, state) if learn else None
        self.prompt_learner = (PromptLearner(state, self.ctx, skip=cfg.hidden_labels)
                               if (learn and self.ctx is not None) else None)
        self.scene_learner = SceneLearner(cfg, state) if learn else None

    def scores(self, item: Item) -> dict[str, float]:
        scores = rule_scores(self.cfg, Evidence(item, self.ctx))
        if self.learner is not None:
            knn, beta = self.learner.scores(item)
            if beta > 0:
                labels = set(scores) | set(knn)
                scores = {l: (1 - beta) * scores.get(l, 0.0) + beta * knn.get(l, 0.0) for l in labels}
        if self.prompt_learner is not None:
            for label, sim in self.prompt_learner.scores(item).items():
                scores[label] = max(scores.get(label, 0.0), sim)
        if getattr(self, "scene_learner", None) is not None:
            for label, score in self.scene_learner.scores(item).items():
                scores[label] = max(scores.get(label, 0.0), score)
        for hidden in self.cfg.hidden_labels:
            scores.pop(hidden, None)
        scene_best = max((v for l, v in scores.items() if self.cfg.label_kind(l) == "scene"), default=0.0)
        if scene_best >= SCENE_DOMINANT:
            scores = {l: (v if self.cfg.label_kind(l) == "scene" else v * EMOTION_UNDER_SCENE) for l, v in scores.items()}
        return scores

    def rank(self, item: Item) -> list[tuple[str, float]]:
        return sorted(self.scores(item).items(), key=lambda kv: (-kv[1], kv[0]))

    def classify(self, item: Item) -> None:
        """item.auto_* 를 채운다. 확정·제외 상태는 건드리지 않는다."""
        if not item.tags and not (self.ctx is not None and item.prompt_tags):
            item.auto_label, item.auto_score, item.auto_margin, item.alts = None, 0.0, 0.0, []
            return
        ranked = self.rank(item)
        item.alts = [[l, round(s, 4)] for l, s in ranked[:5] if s > 0.01]
        if not ranked or ranked[0][1] < self.cfg.min_score:
            item.auto_label = self.cfg.effective_fallback or (ranked[0][0] if ranked else None)
            item.auto_score = round(ranked[0][1], 4) if ranked else 0.0
            item.auto_margin = 0.0
        else:
            item.auto_label = ranked[0][0]
            item.auto_score = round(ranked[0][1], 4)
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            item.auto_margin = round(ranked[0][1] - second, 4)
        if item.status == STATUS_NEW:
            item.status = STATUS_AUTO


def classify_item(cfg: Config, item: Item, learner: Learner | None = None) -> None:
    """이미지 하나를 규칙(과 주어진 본보기)만으로 판별한다. 프롬프트 근거는 쓰지 않는다."""
    solo = Classifier.__new__(Classifier)
    solo.cfg, solo.ctx, solo.learner, solo.prompt_learner, solo.scene_learner = cfg, None, learner, None, None
    solo.classify(item)


def needs_review(cfg: Config, item: Item) -> bool:
    if item.status not in (STATUS_NEW, STATUS_AUTO):
        return False
    if not item.auto_label:
        return True
    return item.auto_score < cfg.review_below or item.auto_margin < cfg.review_margin


def relabel(cfg: Config, state: State) -> dict[str, int]:
    """확정되지 않은 모든 항목의 자동 판별을 다시 계산한다."""
    clf = Classifier(cfg, state)
    stats = {
        "classified": 0, "untagged": 0, "needs_review": 0,
        "examples": len(clf.learner) if clf.learner else 0,
        "prompt_examples": len(clf.prompt_learner) if clf.prompt_learner else 0,
    }
    for item in state.live():
        if item.status not in (STATUS_NEW, STATUS_AUTO):
            continue
        if not item.tags and not (clf.ctx is not None and item.prompt_tags):
            stats["untagged"] += 1
            continue
        clf.classify(item)
        stats["classified"] += 1
        if needs_review(cfg, item):
            stats["needs_review"] += 1
    return stats


def visible_labels(cfg: Config, state: State) -> list[str]:
    """숨기지 않은 표정 (검수 화면의 표정 자판, 숫자 키는 이 순서로 붙는다)."""
    hidden = cfg.hidden_labels
    return [name for name in all_labels(cfg, state) if name not in hidden]


def all_labels(cfg: Config, state: State) -> list[str]:
    """설정에 있는 표정 + 사람이 새로 만든 표정."""
    names = list(cfg.label_names)
    for name in state.custom_labels:
        if name not in names:
            names.append(name)
    seen = set(names)
    extra = sorted({i.label for i in state.items.values() if i.label and i.label not in seen})
    return names + extra
