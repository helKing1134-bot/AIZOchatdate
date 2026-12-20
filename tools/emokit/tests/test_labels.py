"""0.5.0: 표정 목록 정리(숨기기·순서·숫자 키)와 감정 표정 / 장면 컷 구분, 표정 설명."""

from __future__ import annotations

import pytest

from conftest import ANGRY, BLANK, CRY, LAUGH, SMILE, make_image
from emokit.app import tomledit
from emokit.app.core import AppCore
from emokit.build import make_plan
from emokit.classify import Classifier, Learner, SceneLearner, relabel, visible_labels
from emokit.codes import CodeLock
from emokit.config import ConfigError, LabelRule, default_config_text, parse_config
from emokit.hosting import resolve_base_url
from emokit.review.server import ApiError
from emokit.snippets import prompt_block

import sys
if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("EMOKIT_HOME", str(tmp_path / "emokit-home"))


# 장면 태그(얼굴 표정 태그가 아닌 것)로 장면을 흉내 낸다. 모든 그림에 있는 1girl, long_hair 는 '캐릭터 생김새'
LOOK = {"1girl": 0.99, "long_hair": 0.95, "red_eyes": 0.9}
HUG = {**LOOK, "hug": 0.9, "arms_around_neck": 0.8, "close-up": 0.6, "smile": 0.5}
HUG2 = {**LOOK, "hug": 0.85, "arms_around_neck": 0.7, "close-up": 0.5, "crying": 0.8, "tears": 0.7}
STARE = {**LOOK, "looking_at_viewer": 0.95, "staring": 0.9, "upper_body": 0.8}
SIT = {**LOOK, "sitting": 0.9, "chair": 0.8, "indoors": 0.7, "smile": 0.9, "closed_mouth": 0.6}


def cfg_with(tmp_path, extra: str):
    text = default_config_text("하루") + extra
    return parse_config(tmp_path, tomllib.loads(text))


# ── 설정 ──────────────────────────────────────────────────────────
def test_label_meta_parses_and_validates(tmp_path):
    cfg = cfg_with(tmp_path, '\n[labels."스킨십"]\nkind = "scene"\ndescription = "  손이   닿을 때 "\nany = {}\nnot = {}\n')
    rule = cfg.labels["스킨십"]
    assert rule.kind == "scene" and rule.description == "손이 닿을 때" and not rule.hidden
    assert cfg.label_kind("스킨십") == "scene" and cfg.label_kind("없는표정") == "emotion"
    for bad in ('kind = "scenery"', 'hidden = "yes"', 'description = 3', f'description = "{"가" * 201}"'):
        with pytest.raises(ConfigError):
            cfg_with(tmp_path, f'\n[labels."x"]\n{bad}\n')


def test_hidden_fallback_is_not_used(tmp_path):
    cfg = cfg_with(tmp_path, "")
    assert cfg.effective_fallback == "무표정"
    text = default_config_text("하루").replace('[labels."무표정"]\n', '[labels."무표정"]\nhidden = true\n')
    cfg = parse_config(tmp_path, tomllib.loads(text))
    assert cfg.hidden_labels == {"무표정"} and cfg.effective_fallback == ""


# ── 설정 편집기 ───────────────────────────────────────────────────
def test_label_block_writes_meta_and_round_trips(tmp_path):
    rule = LabelRule("시선", any={"staring": 0.9}, kind="scene", description='빤히 "보는" 때', hidden=True)
    text = tomledit.set_label_rule(default_config_text("하루"), rule)
    back = tomledit.validate(tmp_path, text).labels["시선"]
    assert back == rule


def test_reorder_labels_moves_blocks_verbatim(tmp_path):
    text = default_config_text("하루").replace('[labels."진지"]\n', '[labels."진지"]\n# 내 메모\n')
    text += '\n[[route]]\nmatch = "*.json"\nto = "docs/lorebook"\n'   # 표정 블록 뒤에 다른 표가 있어도
    rules = {"위협": LabelRule("위협", kind="scene")}
    out = tomledit.reorder_labels(text, ["혐오", "위협", "진지"], rules)
    cfg = tomledit.validate(tmp_path, out)
    assert list(cfg.labels)[:3] == ["혐오", "위협", "진지"] and cfg.labels["위협"].kind == "scene"
    assert '[labels."진지"]\n# 내 메모\n' in out                  # 블록 안 주석이 따라 옴
    assert cfg.routes == [("*.json", "docs/lorebook")]             # 다른 표는 그대로
    assert len(cfg.labels) == 20
    assert tomledit.reorder_labels(out, list(cfg.labels), {}) == out   # 같은 순서로 다시 하면 그대로


# ── 추천 ──────────────────────────────────────────────────────────
def test_hidden_label_is_never_recommended(proj):
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.png", LAUGH)
    proj.run("scan"); proj.run("tag")
    assert proj.by_name("a.png").auto_label == "미소"
    proj.set_config('[labels."미소"]\n', '[labels."미소"]\nhidden = true\n')
    proj.run("relabel")
    item = proj.by_name("a.png")
    assert item.auto_label != "미소" and all(l != "미소" for l, _ in item.alts)
    assert "미소" not in visible_labels(proj.cfg, proj.state) and "미소" in Classifier(proj.cfg, proj.state).cfg.labels


def _scene_project(proj):
    """세트 하나에 그림 6장. 스킨십(장면)과 미소(감정)를 한 장씩 확정해 둔다."""
    files = {"hug.png": HUG, "hug_again.png": HUG2, "stare.png": STARE, "sit.png": SIT, "sit2.png": SIT | {"sitting": 0.8}, "blank.png": {**LOOK, **BLANK}}
    for name, tags in files.items():
        make_image(proj.inbox / name, tags)
    proj.run("scan"); proj.run("tag")
    proj.set_config("# ── 표정 규칙", '[labels."스킨십"]\nkind = "scene"\nany = {}\nnot = {}\n\n# ── 표정 규칙')
    state = proj.state
    for name, label in (("hug.png", "스킨십"), ("sit.png", "미소")):
        item = next(i for i in state.live() if i.sources[0] == name)
        item.label, item.status = label, "confirmed"
    state.save()
    return proj


def test_scene_example_found_by_whole_picture(proj):
    _scene_project(proj)
    cfg, state = proj.cfg, proj.state
    scene = SceneLearner(cfg, state)
    assert len(scene) == 1
    again = next(i for i in state.live() if i.sources[0] == "hug_again.png")
    stare = next(i for i in state.live() if i.sources[0] == "stare.png")
    assert scene.scores(again).get("스킨십", 0) > 0.6          # 우는 얼굴이어도 같은 장면
    assert scene.scores(stare) == {}                           # 다른 장면은 아님
    relabel(cfg, state)
    assert again.auto_label == "스킨십"                         # 장면 근거가 강하면 '울음' 같은 얼굴 표정보다 앞선다


def test_scene_examples_stay_out_of_face_learner(proj):
    _scene_project(proj)
    cfg, state = proj.cfg, proj.state
    assert "스킨십" not in Learner(cfg, state).labels


def test_scene_rule_trusts_face_tags_less(proj):
    make_image(proj.inbox / "c.png", CRY)
    proj.run("scan"); proj.run("tag")
    extra = '[labels."우는장면"]\nkind = "scene"\nany = { crying = 1.0 }\nnot = {}\n\n[labels."우는얼굴"]\nany = { crying = 1.0 }\nnot = {}\n\n'
    proj.set_config("# ── 표정 규칙", extra + "# ── 표정 규칙")
    cfg, state = proj.cfg, proj.state
    scores = Classifier(cfg, state).scores(state.live()[0])
    assert scores["우는장면"] < scores["우는얼굴"]


# ── 프롬프트 문구 ─────────────────────────────────────────────────
def test_prompt_block_splits_emotion_and_scene_with_descriptions(proj):
    for name, tags in (("a.png", SMILE), ("b.png", ANGRY), ("c.png", HUG)):
        make_image(proj.inbox / name, tags)
    proj.run("scan"); proj.run("tag")
    state = proj.state
    for item, label in zip(sorted(state.live(), key=lambda i: i.sources[0]), ("미소", "분노", "스킨십")):
        item.label, item.status = label, "confirmed"
    state.save()
    proj.run("build")
    before = prompt_block(proj.cfg, make_plan(proj.cfg, proj.state, CodeLock.load(proj.cfg.lock_path)), resolve_base_url(proj.cfg))
    assert "지금 감정에 가장 가까운 표정 하나를 고르고" in before and "장면 컷" not in before   # 종류를 안 적으면 예전 그대로
    proj.set_config("# ── 표정 규칙", '[labels."스킨십"]\nkind = "scene"\ndescription = "손이 닿거나 끌어안을 때"\nany = {}\nnot = {}\n\n# ── 표정 규칙')
    proj.set_config('[labels."분노"]\n', '[labels."분노"]\ndescription = "화가 났을 때"\n')
    cfg = proj.cfg
    plan = make_plan(cfg, proj.state, CodeLock.load(cfg.lock_path))
    text = prompt_block(cfg, plan, resolve_base_url(cfg))
    codes = {e.label: e.code for e in plan.entries}
    assert f"감정 표정 번호:\n분노={codes['분노']}, 미소={codes['미소']}" in text or f"감정 표정 번호:\n미소={codes['미소']}, 분노={codes['분노']}" in text
    assert f"장면 컷 번호:\n스킨십={codes['스킨십']}" in text
    assert "- 스킨십: 손이 닿거나 끌어안을 때" in text and "- 분노: 화가 났을 때" in text
    assert "'장면 컷'에 해당하는 장면을 그리면" in text
    assert not plan.new_codes                                    # 종류·설명을 바꿔도 번호는 그대로


def test_prompt_rule_style_splits_too(proj):
    for set_name in ("기본", "교복"):
        make_image(proj.inbox / "하루" / set_name / "a.png", SMILE)
        make_image(proj.inbox / "하루" / set_name / "b.png", HUG)
    proj.run("scan"); proj.run("tag")
    state = proj.state
    for item in state.live():
        item.label, item.status = ("미소" if item.sources[0].endswith("a.png") else "스킨십"), "confirmed"
    state.save()
    proj.set_config("# ── 표정 규칙", '[labels."스킨십"]\nkind = "scene"\nany = {}\nnot = {}\n\n# ── 표정 규칙')
    proj.set_config('style = "auto"', 'style = "rule"')
    proj.run("build")
    cfg = proj.cfg
    text = prompt_block(cfg, make_plan(cfg, proj.state, CodeLock.load(cfg.lock_path)), resolve_base_url(cfg))
    assert "감정 표정 번호: 미소=" in text and "장면 컷 번호: 스킨십=" in text and "세트 번호 ×" in text


# ── 번호 순서 ─────────────────────────────────────────────────────
def test_label_order_decides_new_codes_only(proj):
    make_image(proj.inbox / "a.png", SMILE)
    proj.run("scan"); proj.run("tag")
    proj.confirm_all(); proj.run("build")
    smile_code = proj.codes()[("하루", "기본", "미소", "0")]
    core = AppCore()
    core.open_project(str(proj.root))
    names = [l["name"] for l in core.labels()["labels"]]
    core.set_label_order({"names": ["분노", "울음"] + [n for n in names if n not in ("분노", "울음")]})
    make_image(proj.inbox / "c.png", CRY)
    make_image(proj.inbox / "b.png", ANGRY)
    proj.run("scan"); proj.run("tag"); proj.confirm_all(); proj.run("build")
    codes = proj.codes()
    assert codes[("하루", "기본", "미소", "0")] == smile_code                 # 이미 매긴 번호는 그대로
    assert int(codes[("하루", "기본", "분노", "0")]) < int(codes[("하루", "기본", "울음", "0")])   # 새 번호는 바꾼 순서대로


# ── 앱 ────────────────────────────────────────────────────────────
@pytest.fixture
def core(proj):
    for name, tags in (("a.png", SMILE), ("b.png", ANGRY), ("hug.png", HUG)):
        make_image(proj.inbox / name, tags)
    c = AppCore(opener=lambda p: None)
    c.open_project(str(proj.root))
    c.start_job({"kind": "prepare"}); c.jobs.wait()
    snap = c.session.review.snapshot()
    by_file = {i["sources"][0]: i["id"] for i in snap["items"]}
    c.review_post("/api/label", {"ids": [by_file["a.png"]], "label": "미소"})
    c.review_post("/api/label", {"ids": [by_file["hug.png"]], "label": "스킨십"})   # 검수에서 새로 만든 표정
    c.start_job({"kind": "build"}); c.jobs.wait()
    return c


def test_hide_unused_keeps_used_and_numbered(core, proj):
    r = core.hide_unused()
    assert "미소" not in r["hidden_now"] and "스킨십" not in r["hidden_now"]
    assert "무표정" in r["hidden_now"] and "진지" in r["hidden_now"]
    assert r["notes"] and "무표정" in r["notes"][0]                  # 기본값 표정을 숨기면 그 설정을 비웠다고 알린다
    cfg = proj.cfg
    assert cfg.fallback_label == "" and cfg.labels["진지"].hidden
    keys = {l["name"]: l["key"] for l in r["labels"]}
    assert keys["미소"] == "1" and keys["무표정"] is None
    snap = core.session.review.snapshot()
    assert "진지" not in snap["dock"] and "진지" in snap["labels"]      # 자판에서만 빠지고 묶음·거르기에는 남는다
    assert core.hide_unused()["hidden_now"] == []
    text = (proj.root / "emokit.toml").read_text(encoding="utf-8")
    assert "# 최고 점수가 이보다 낮으면 '검수 필요'" in text             # 주석 그대로


def test_label_meta_and_order_from_app(core, proj):
    core.set_label_meta({"name": "스킨십", "kind": "scene", "description": "끌어안을 때"})
    rule = proj.cfg.labels["스킨십"]                                   # 검수에서 만든 표정에도 블록이 생긴다
    assert rule.kind == "scene" and rule.description == "끌어안을 때"
    labs = {l["name"]: l for l in core.labels()["labels"]}
    assert labs["스킨십"]["kind"] == "scene" and labs["스킨십"]["confirmed"] == 1
    for bad in ({"name": "없는표정", "kind": "scene"}, {"name": "미소", "kind": "풍경"}, {"name": "미소", "description": "가" * 201}):
        with pytest.raises(ApiError):
            core.set_label_meta(bad)
    names = [l["name"] for l in core.labels()["labels"]]
    core.set_label_order({"names": ["스킨십", "미소"] + [n for n in names if n not in ("스킨십", "미소")]})
    keys = {l["name"]: l["key"] for l in core.labels()["labels"]}
    assert keys["스킨십"] == "1" and keys["미소"] == "2"
    with pytest.raises(ApiError):
        core.set_label_order({"names": ["없는표정"]})
    # 규칙을 저장해도 종류·설명은 남고, 규칙을 지워도 블록(종류·설명)은 남는다
    core.save_rule({"name": "스킨십", "any": {"hug": 0.9}, "words": {"hug": 0.9}})
    rule = proj.cfg.labels["스킨십"]
    assert rule.any == {"hug": 0.9} and rule.kind == "scene" and rule.description == "끌어안을 때"
    core.remove_rule({"name": "스킨십"})
    rule = proj.cfg.labels["스킨십"]
    assert rule.any == {} and rule.words == {} and rule.kind == "scene"
    # 숨겼다가 다시 보이기
    core.set_label_meta({"name": "스킨십", "hidden": True})
    assert "스킨십" not in core.session.review.snapshot()["dock"]
    core.set_label_meta({"name": "스킨십", "hidden": False})
    snap = core.session.review.snapshot()
    assert snap["dock"][0] == "스킨십" and snap["label_info"]["스킨십"] == {"kind": "scene", "description": "끌어안을 때"}
    # 번호는 그대로
    core.start_job({"kind": "build"}); core.jobs.wait()
    assert core.plan()["entries"] and not any(e["new"] for e in core.plan()["entries"])
    assert {e["label"]: e["kind"] for e in core.plan()["entries"]}["스킨십"] == "scene"
