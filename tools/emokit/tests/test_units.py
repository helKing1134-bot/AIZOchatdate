"""작은 단위 검사: 설정, 이름, 판별 규칙, 번호 체계, 주소."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from emokit.classify import Learner, classify_item, needs_review, rule_scores
from emokit.codes import CodeError, CodeLock
from emokit.config import ConfigError, default_config_text, parse_config
from emokit.hosting import detect_git, resolve_base_url
from emokit.naming import normalize_ext, sanitize_component, variant_filename
from emokit.state import Item, State
from emokit.tagger import EXPRESSION_TAGS, face_crop_box, merge_tags, select_tags

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def default_cfg(tmp_path: Path, **override):
    data = tomllib.loads(default_config_text("테스트"))
    for section, values in override.items():
        data.setdefault(section, {}).update(values)
    return parse_config(tmp_path, data)


# ── 설정 ──
def test_default_config_parses(tmp_path):
    cfg = default_cfg(tmp_path)
    assert cfg.name == "테스트"
    assert "웃음" in cfg.labels and cfg.fallback_label == "무표정"
    assert cfg.label_names[0] == "무표정"
    assert not cfg.warnings


def test_default_rule_tags_exist_in_model_vocabulary(tmp_path):
    """기본 규칙에 적힌 태그가 실제 모델의 태그 목록에 있는지. 목록 파일이 있을 때만 검사한다."""
    csv_path = Path(os.environ.get("EMOKIT_TEST_TAGS_CSV", "/tmp/wdprobe/selected_tags.csv"))
    if not csv_path.is_file():
        pytest.skip("모델 태그 목록 파일이 없음")
    import csv
    with csv_path.open(encoding="utf-8", newline="") as fh:
        known = {row["name"] for row in csv.DictReader(fh) if row["category"] == "0"}
    cfg = default_cfg(tmp_path)
    used = {t for rule in cfg.labels.values() for t in list(rule.any) + list(rule.not_)}
    assert used - known == set()
    assert EXPRESSION_TAGS - known == set()


@pytest.mark.parametrize("section,values", [
    ("tagger", {"backend": "gpt"}),
    ("codes", {"scheme": "random"}),
    ("codes", {"emotion_width": 9}),
    ("paths", {"library": "../밖"}),
    ("paths", {"hosting": "assets/00_inbox/안"}),
    ("prompt", {"image_syntax": "주소 없음"}),
])
def test_bad_config_is_rejected(tmp_path, section, values):
    with pytest.raises(ConfigError):
        default_cfg(tmp_path, **{section: values})


def test_rule_weight_must_be_between_0_and_1(tmp_path):
    with pytest.raises(ConfigError):
        default_cfg(tmp_path, labels={"이상": {"any": {"smile": 1.5}}})


# ── 이름 ──
@pytest.mark.parametrize("raw,expected", [
    ("웃음", "웃음"), ("a/b:c*?", "a_b_c__"), ("끝에 점. ", "끝에 점"), ("CON", "_CON"),
    ("nul.txt", "_nul.txt"), ("  ", "_"), ("탭\t문자", "탭_문자"),
])
def test_sanitize_component(raw, expected):
    assert sanitize_component(raw) == expected


def test_variant_filename_and_ext():
    assert variant_filename("웃음", 0, "png") == "웃음.png"
    assert variant_filename("웃음", 1, "png") == "웃음_2.png"
    assert normalize_ext(".JPEG") == "jpg"


# ── 판별 규칙 ──
@pytest.mark.parametrize("tags,expected", [
    ({"smile": 0.92, "closed_mouth": 0.6}, "미소"),
    ({"smile": 0.9, "open_mouth": 0.85, ":d": 0.7}, "웃음"),
    ({"smile": 0.95, "closed_eyes": 0.9, "grin": 0.65, "^_^": 0.6}, "웃음"),
    ({"angry": 0.8, "anger_vein": 0.5}, "분노"),
    ({"crying": 0.85, "tears": 0.9, "open_mouth": 0.5}, "울음"),
    ({":o": 0.82, "open_mouth": 0.73, "blush": 0.47}, "놀람"),
    ({"pout": 0.8, ":t": 0.5}, "삐짐"),
    ({"smirk": 0.7, "smile": 0.6}, "조소"),
    ({"expressionless": 0.6, "closed_mouth": 0.5}, "무표정"),
    ({"one_eye_closed": 0.9, "smile": 0.5, ";)": 0.4}, "윙크"),
    ({"embarrassed": 0.7, "blush": 0.9, "full-face_blush": 0.4}, "부끄러움"),
])
def test_rules_pick_expected_label(tmp_path, tags, expected):
    cfg = default_cfg(tmp_path)
    scores = rule_scores(cfg, tags)
    assert max(scores, key=scores.get) == expected


def test_weak_evidence_falls_back_and_asks_for_review(tmp_path):
    cfg = default_cfg(tmp_path)
    item = Item(id="a", sha256="a", ext="png", tags={"1girl": 0.99, "smile": 0.1})
    classify_item(cfg, item)
    assert item.auto_label == "무표정"
    assert item.status == "auto"
    assert needs_review(cfg, item)


def test_confident_item_does_not_need_review(tmp_path):
    cfg = default_cfg(tmp_path)
    item = Item(id="a", sha256="a", ext="png", tags={"smile": 0.95, "open_mouth": 0.9, ":d": 0.8, "laughing": 0.5})
    classify_item(cfg, item)
    assert item.auto_label == "웃음" and not needs_review(cfg, item)


def test_classify_keeps_confirmed_items(tmp_path):
    cfg = default_cfg(tmp_path)
    item = Item(id="a", sha256="a", ext="png", tags={"smile": 0.95}, status="confirmed", label="내가정함")
    classify_item(cfg, item)
    assert item.status == "confirmed" and item.label == "내가정함"


def test_learner_teaches_a_label_no_rule_knows(tmp_path):
    """규칙에 없는 '멍함'을 사람이 몇 장 확정하면, 비슷한 태그의 새 이미지에 '멍함'을 추천한다."""
    cfg = default_cfg(tmp_path)
    state = State(tmp_path / "state.json")
    dazed = {"parted_lips": 0.7, "empty_eyes": 0.3, "half-closed_eyes": 0.6}
    smile = {"smile": 0.9, "closed_mouth": 0.5}
    for i in range(4):
        state.items[f"d{i}"] = Item(id=f"d{i}", sha256=f"d{i}", ext="png", character="c", tags={k: v - 0.02 * i for k, v in dazed.items()}, status="confirmed", label="멍함")
        state.items[f"s{i}"] = Item(id=f"s{i}", sha256=f"s{i}", ext="png", character="c", tags={k: v - 0.02 * i for k, v in smile.items()}, status="confirmed", label="미소")
    learner = Learner(cfg, state)
    assert len(learner) == 8
    new = Item(id="n", sha256="n", ext="png", character="c", tags={"parted_lips": 0.66, "half-closed_eyes": 0.58, "empty_eyes": 0.25})
    classify_item(cfg, new, learner)
    assert new.auto_label == "멍함"
    other = Item(id="m", sha256="m", ext="png", character="c", tags={"smile": 0.88, "closed_mouth": 0.4})
    classify_item(cfg, other, learner)
    assert other.auto_label == "미소"


def test_learner_is_silent_with_too_few_examples(tmp_path):
    cfg = default_cfg(tmp_path)
    state = State(tmp_path / "state.json")
    state.items["a"] = Item(id="a", sha256="a", ext="png", tags={"smile": 0.9}, status="confirmed", label="이상한이름")
    scores, beta = Learner(cfg, state).scores(Item(id="b", sha256="b", ext="png", tags={"smile": 0.9}))
    assert scores == {} and beta == 0.0


# ── 태그 합치기 ──
def test_merge_prefers_face_for_expression_tags():
    full = {"smile": 0.5, "zzz": 0.5, "long_hair": 0.9}
    face = {"smile": 0.1, "angry": 0.8}
    merged = merge_tags(full, face)
    assert merged["angry"] == 0.8
    assert merged["smile"] == pytest.approx(0.3)      # 전체 그림 값은 깎여서 들어간다
    assert merged["zzz"] == pytest.approx(0.3)
    assert merged["long_hair"] == 0.9                 # 표정 아닌 태그는 전체 그림 값 그대로
    assert merge_tags(full, None) == full


def test_select_tags_keeps_weak_expression_and_strong_general():
    kept = select_tags({"smile": 0.03, "long_hair": 0.1, "1girl": 0.9, "angry": 0.01})
    assert kept == {"smile": 0.03, "1girl": 0.9}


def test_face_crop_box_is_square_and_centered():
    x0, y0, x1, y1 = face_crop_box([100, 50, 200, 170], 1.5)
    assert x1 - x0 == y1 - y0 == 180
    assert (x0 + x1) / 2 == 150 and (y0 + y1) / 2 == 110


# ── 번호 체계 ──
def lock_for(tmp_path, **codes):
    cfg = default_cfg(tmp_path, codes=codes) if codes else default_cfg(tmp_path)
    return cfg, CodeLock(tmp_path / "lock.json")


def test_single_set_codes_are_plain_1_2_3(tmp_path):
    cfg, lock = lock_for(tmp_path)
    lock.ensure_scheme(cfg, 3, 1, 1)
    codes = [lock.code_for("하루", "기본", label, 0) for label in ("웃음", "분노", "슬픔")]
    assert codes == ["1", "2", "3"]


def test_new_set_character_and_variant_never_change_old_codes(tmp_path):
    cfg, lock = lock_for(tmp_path)
    lock.ensure_scheme(cfg, 2, 1, 1)
    before = {l: lock.code_for("하루", "기본", l, 0) for l in ("웃음", "분노")}
    assert lock.code_for("하루", "도윤", "분노", 0) == "102"
    assert lock.code_for("유나", "기본", "웃음", 0) == "1001"
    assert lock.code_for("유나", "도윤", "분노", 0) == "1102"
    assert lock.code_for("하루", "기본", "웃음", 1) == "10001"
    assert lock.code_for("하루", "기본", "놀람", 0) == "3"
    assert {l: lock.code_for("하루", "기본", l, 0) for l in ("웃음", "분노")} == before


def test_all_codes_are_unique_across_axes(tmp_path):
    cfg, lock = lock_for(tmp_path)
    lock.ensure_scheme(cfg, 5, 3, 2)
    seen = set()
    for c in ("a", "b"):
        for s in ("s0", "s1", "s2"):
            for l in ("l1", "l2", "l3", "l4", "l5"):
                for v in (0, 1):
                    code = lock.code_for(c, s, l, v)
                    assert code not in seen
                    seen.add(code)
    assert len(seen) == 60


def test_lock_survives_save_and_load(tmp_path):
    cfg, lock = lock_for(tmp_path)
    lock.ensure_scheme(cfg, 2, 2, 1)
    a = lock.code_for("c", "기본", "웃음", 0)
    b = lock.code_for("c", "밤", "웃음", 0)
    lock.save()
    again = CodeLock.load(tmp_path / "lock.json")
    assert again.code_for("c", "밤", "웃음", 0) == b and again.code_for("c", "기본", "웃음", 0) == a
    assert again.code_for("c", "밤", "분노", 0) == "102"


def test_width_overflow_is_an_error_not_a_silent_renumber(tmp_path):
    cfg, lock = lock_for(tmp_path, set_width=1)
    lock.ensure_scheme(cfg, 1, 1, 1)
    for i in range(10):
        lock.code_for("c", f"s{i}", "웃음", 0)
    with pytest.raises(CodeError):
        lock.code_for("c", "s10", "웃음", 0)


def test_auto_width_grows_with_many_sets(tmp_path):
    cfg, lock = lock_for(tmp_path)
    scheme = lock.ensure_scheme(cfg, 70, 12, 1)
    assert scheme["emotion_width"] == 3 and scheme["set_width"] == 2 and scheme["character_width"] == 1


def test_tampered_lock_is_detected(tmp_path):
    cfg, lock = lock_for(tmp_path)
    lock.ensure_scheme(cfg, 1, 1, 1)
    lock.code_for("c", "기본", "웃음", 0)
    lock.data["codes"]["c/기본/웃음#0"] = "77"
    with pytest.raises(CodeError):
        lock.code_for("c", "기본", "웃음", 0)


def test_variants_keep_numbers_and_replacement_inherits(tmp_path):
    _, lock = lock_for(tmp_path)
    assert lock.assign_variants("c/s/웃음", ["a", "b"]) == {"a": 0, "b": 1}
    assert lock.assign_variants("c/s/웃음", ["b", "c", "a"]) == {"a": 0, "b": 1, "c": 2}
    # a 가 빠지고 새 이미지 z 가 들어오면 z 가 a 의 번호(0)를 물려받는다 → 주소가 유지된다
    assert lock.assign_variants("c/s/웃음", ["b", "c", "z"]) == {"b": 1, "c": 2, "z": 0}


def test_sequential_scheme(tmp_path):
    cfg, lock = lock_for(tmp_path, scheme="sequential")
    lock.ensure_scheme(cfg, 2, 2, 1)
    assert lock.code_for("c", "기본", "웃음", 0) == "1"
    assert lock.code_for("c", "밤", "웃음", 0) == "2"
    assert lock.code_for("c", "기본", "웃음", 0) == "1"


def test_rename_label_keeps_its_number(tmp_path):
    cfg, lock = lock_for(tmp_path)
    lock.ensure_scheme(cfg, 2, 1, 1)
    lock.code_for("c", "기본", "웃음", 0)
    code = lock.code_for("c", "기본", "분노", 0)
    assert lock.rename("emotion", "분노", "격노") is True
    assert lock.code_for("c", "기본", "격노", 0) == code
    assert "분노" not in lock.data["index"]["emotion"]


# ── 주소 ──
def fake_repo(root: Path, url="https://github.com/someone/mybot-assets.git", branch="main"):
    git = root / ".git"
    git.mkdir(parents=True)
    (git / "config").write_text(
        '[core]\n\trepositoryformatversion = 0\n\tbare = false\n[remote "origin"]\n'
        f"\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n", encoding="utf-8")
    (git / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="utf-8")


@pytest.mark.parametrize("url", [
    "https://github.com/someone/mybot-assets.git", "https://github.com/someone/mybot-assets",
    "git@github.com:someone/mybot-assets.git", "ssh://git@github.com/someone/mybot-assets.git",
])
def test_detect_git_reads_origin(tmp_path, url):
    fake_repo(tmp_path, url, "work")
    (tmp_path / "sub").mkdir()
    info = detect_git(tmp_path / "sub")
    assert (info.user, info.repo, info.branch) == ("someone", "mybot-assets", "work")


def test_base_url_from_repo_location(tmp_path):
    fake_repo(tmp_path)
    root = tmp_path / "bot"
    root.mkdir()
    cfg = default_cfg(root)
    base = resolve_base_url(cfg)
    assert base.resolved
    assert base.url == "https://cdn.jsdelivr.net/gh/someone/mybot-assets@main/bot/assets/20_hosting"
    assert resolve_base_url(default_cfg(root, hosting={"cdn": "raw"})).url == \
        "https://raw.githubusercontent.com/someone/mybot-assets/main/bot/assets/20_hosting"
    assert resolve_base_url(default_cfg(root, hosting={"cdn": "pages"})).url == \
        "https://someone.github.io/mybot-assets/bot/assets/20_hosting"
    assert resolve_base_url(default_cfg(root, hosting={"base_url": "https://x.test/img/"})).url == "https://x.test/img"


def test_base_url_placeholder_when_unknown(tmp_path):
    base = resolve_base_url(default_cfg(tmp_path))
    assert not base.resolved and base.notes


def test_korean_hosting_path_is_percent_encoded(tmp_path):
    fake_repo(tmp_path)
    root = tmp_path / "하루"
    root.mkdir()
    base = resolve_base_url(default_cfg(root))
    assert "%ED%95%98" in base.url and base.notes
