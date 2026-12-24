"""NovelAI 생성 정보 읽기와, 프롬프트를 이용한 판별 검사."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from PIL import Image

from conftest import BLANK, SMILE, embed_stealth, make_image, make_nai_image, nai_fields
from emokit.classify import Classifier, Evidence, PromptContext, canon, prompt_similarity, tokens_of
from emokit.evaluate import adopt_names, evaluate, name_as_new_label
from emokit.naimeta import parse_prompt_tags, read_metadata, read_stealth, scrub_stealth
from emokit.review.server import ReviewApp

DESIGN = "1girl, adult, white hair, parted lips, red eyeshadow, facial shading"


# ── 읽기 ──
def test_reads_text_chunks(tmp_path):
    path = make_nai_image(tmp_path / "a.png", "best quality, solo", [DESIGN + ", 2::smile, grin::"], seed=42)
    meta = read_metadata(path)
    assert meta.found_in == "text" and meta.is_novelai
    assert meta.model == "NovelAI Diffusion V4.5 TEST"
    assert (meta.seed, meta.steps, meta.scale, meta.sampler) == (42, 28, 5.0, "k_euler_ancestral")
    assert meta.prompt == "best quality, solo" and len(meta.char_prompts) == 1
    assert meta.negative == "lowres, bad quality"
    assert meta.summary() == {"found_in": "text", "model": "NovelAI Diffusion V4.5 TEST", "seed": 42, "steps": 28, "scale": 5.0, "sampler": "k_euler_ancestral"}


def test_reads_hidden_copy_when_text_is_gone(tmp_path):
    path = make_nai_image(tmp_path / "a.png", "solo", ["smile"], text=False, stealth=True)
    with Image.open(path) as im:
        assert "Comment" not in im.info
    meta = read_metadata(path)
    assert meta is not None and meta.found_in == "alpha"
    assert meta.char_prompts == ["smile"] and meta.seed == 1234


def test_plain_images_have_no_metadata(tmp_path):
    assert read_metadata(make_image(tmp_path / "a.png")) is None
    assert read_metadata(make_image(tmp_path / "b.png", mode="RGBA")) is None
    assert read_metadata(make_image(tmp_path / "c.jpg")) is None
    (tmp_path / "broken.png").write_bytes(b"nope")
    assert read_metadata(tmp_path / "broken.png") is None


def test_scrub_removes_hidden_copy_without_visible_change():
    im = Image.new("RGBA", (96, 96), (10, 200, 30, 255))
    hidden = embed_stealth(im, nai_fields("secret prompt"))
    assert read_stealth(hidden)["Description"] == "secret prompt"
    clean = scrub_stealth(hidden)
    assert read_stealth(clean) is None
    a, b = np.array(hidden), np.array(clean)
    assert np.array_equal(a[:, :, :3], b[:, :, :3])                       # 색은 그대로
    assert int(np.abs(a[:, :, 3].astype(int) - b[:, :, 3].astype(int)).max()) <= 1
    assert b[:, :, 3].min() == 255                                        # 불투명은 완전 불투명으로
    assert scrub_stealth(im) is im                                        # 숨은 사본이 없으면 그대로


# ── 프롬프트 → 태그 ──
def test_parse_prompt_handles_emphasis_syntax():
    tags = parse_prompt_tags("1girl, {{smile, open mouth}}, [blush], 1.3::bored, half-closed eyes::, -1::hat::, gloom \\(expression\\), Looking At Viewer, , ")
    assert tags["smile"] == pytest.approx(1.05 ** 2) and tags["open_mouth"] == pytest.approx(1.05 ** 2)
    assert tags["blush"] == pytest.approx(1 / 1.05)
    assert tags["bored"] == 1.3 and tags["half-closed_eyes"] == 1.3
    assert "hat" not in tags                                              # 빼 달라고 적은 태그는 버린다
    assert tags["gloom_(expression)"] == 1.0 and tags["looking_at_viewer"] == 1.0 and tags["1girl"] == 1.0
    assert "" not in tags


def test_canon_treats_spelling_variants_as_same():
    assert canon("half-closed_eyes") == canon("half_closed_eyes") == canon("Half Closed Eyes")
    assert canon("furrowed_brows") == canon("furrowed_brow")
    assert tokens_of("wide-eyed") == tokens_of("wide_eyes")
    assert canon("glass") == "glass"


# ── 근거 계산 ──
def project_with(proj, files: dict[str, tuple[str, dict]]):
    """{inbox 기준 경로: (캐릭터 프롬프트, 태거 태그)}"""
    for rel, (char_prompt, tags) in files.items():
        make_nai_image(proj.inbox / rel, "best quality, solo", [char_prompt], tags=tags)
    proj.run("scan"); proj.run("tag")


def test_evidence_exact_word_negation_and_design_discount(proj):
    project_with(proj, {
        "a.png": (DESIGN + ", sad expression, tears on cheeks", BLANK),
        "b.png": (DESIGN + ", 2::smile::", BLANK),
        "c.png": (DESIGN + ", no blush, bored", {"blush": 0.8, "parted_lips": 0.9}),
        "d.png": (DESIGN + ", 0.4::angry::", BLANK),
        "e.png": (DESIGN + ", o-ring, evil smile", BLANK),
    })
    state = proj.state
    ctx = PromptContext(state)
    ev = {name: Evidence(proj.by_name(name), ctx) for name in ("a.png", "b.png", "c.png", "d.png", "e.png")}
    assert ev["b.png"].get("smile") == pytest.approx(0.95 * 0.8)         # 그대로 적혀 있음 (5장 중 1장에만 있는 말)
    assert ev["a.png"].get("sad") == pytest.approx(0.70 * 0.8)           # 'sad expression' 안의 낱말
    assert ev["a.png"].get("tears") == pytest.approx(0.70 * 0.8)         # 'tears on cheeks'
    assert ev["d.png"].get("angry") == pytest.approx(0.95 * 0.4 * 0.8)   # 약하게 적은 태그는 약한 근거
    assert ev["c.png"].get("blush") == pytest.approx(0.8 * 0.3)          # 'no blush' 라고 적었으면 그림에서 읽은 값도 깎는다
    assert ev["c.png"].get("parted_lips") == pytest.approx(0.9 * 0.3)    # 모든 그림의 프롬프트에 있는 생김새 태그
    assert ev["a.png"].get("parted_lips") == 0.0                         # 생김새 태그는 프롬프트 근거가 되지 않는다
    assert ev["e.png"].get("o_o") == 0.0                                 # 기호 태그는 낱말 맞추기를 하지 않는다
    assert ev["e.png"].get("evil_smile") > ev["e.png"].get("smile") > 0  # evil smile 은 smile 의 약한 근거이기도 하다
    plain = Evidence(proj.by_name("b.png"), None)
    assert plain.get("smile") == 0.0


def test_prompt_makes_rules_work_when_the_picture_is_unreadable(proj):
    """태거가 아무것도 못 읽어도(BLANK), 프롬프트에 적힌 말로 판별한다."""
    project_with(proj, {
        "1.png": (DESIGN + ", 2::laughing, open mouth::", BLANK),
        "2.png": (DESIGN + ", angry, anger vein", BLANK),
        "3.png": (DESIGN + ", crying, streaming tears", BLANK),
        "4.png": (DESIGN + ", embarrassed, full-face blush", BLANK),
        "5.png": (DESIGN, BLANK),
    })
    got = {name: proj.by_name(name).auto_label for name in ("1.png", "2.png", "3.png", "4.png", "5.png")}
    assert got == {"1.png": "웃음", "2.png": "분노", "3.png": "울음", "4.png": "부끄러움", "5.png": "무표정"}
    proj.set_config("use_prompt = true", "use_prompt = false")
    proj.run("relabel")
    assert {proj.by_name(n).auto_label for n in got} == {"무표정"}


def test_eval_compares_picture_only_with_prompt(proj):
    project_with(proj, {
        "웃음.png": (DESIGN + ", laughing, open mouth", BLANK),
        "분노.png": (DESIGN + ", angry", BLANK),
        "슬픔.png": (DESIGN + ", sad expression", BLANK),
        "x1.png": (DESIGN, BLANK),
    })
    rows, skipped = evaluate(proj.cfg, proj.state)
    assert skipped == 1 and all(r.has_prompt for r in rows)
    assert sum(r.plain_ok for r in rows) == 0 and sum(r.ok for r in rows) == 3
    from emokit.evaluate import eval_markdown
    text = eval_markdown(rows, skipped)
    assert "| 그림만 보고 | 0/3 |" in text and "| 프롬프트까지 쓰고 | **3/3** |" in text


# ── 프롬프트가 비슷한 본보기 ──
def test_prompt_similarity():
    a = {"soft_gaze": 0.9, "eye_contact": 0.9, "white_hair": 0.01}
    assert prompt_similarity(a, dict(a)) == pytest.approx(1.0)
    assert prompt_similarity(a, {"soft_gaze": 0.9, "eye_contact": 0.9, "red_hair": 0.01}) > 0.95
    assert prompt_similarity(a, {"bored": 0.9}) == 0.0
    assert prompt_similarity(a, {}) == 0.0


def test_name_as_new_label():
    assert name_as_new_label("시선") == "시선" and name_as_new_label("시선2") == "시선"
    assert name_as_new_label("20261130_025606_003_0000899") is None
    assert name_as_new_label("cdf9cb3f-b7a0-4c52") is None
    assert name_as_new_label("7") is None


def test_named_set_teaches_unnamed_sets_through_prompts(proj):
    """한 세트에만 이름을 붙여 두면, 프롬프트가 같은 다른 세트의 그림에 그 이름이 추천된다.

    표정 말은 규칙에 없는 자유로운 문장이고, 세트마다 옷(생김새 태그)이 다르다.
    """
    proj.set_config('inbox_levels = ["character", "set"]', 'inbox_levels = ["set"]')
    expressions = {
        "시선": "eye contact, soft gaze, gentle eyes",
        "안도": "relaxed, head back, comforting",
        "권태로움": "looking to the side, clicking tongue, slouching",
        "절망": "despair, hopelessness, give way to despair",
    }
    outfit_a = DESIGN + ", black jacket, red sash"
    outfit_b = DESIGN + ", detective coat, deerstalker, magnifying glass"
    for label, words in expressions.items():
        make_nai_image(proj.inbox / "가" / f"{label}.png", "best quality", [f"{outfit_a}, 2::{words}::"], tags=BLANK)
    for n, words in enumerate(expressions.values()):
        make_nai_image(proj.inbox / "나" / f"20261130_00{n}.png", "best quality", [f"{outfit_b}, 2::{words}::"], tags=BLANK)
    make_nai_image(proj.inbox / "나" / "20261130_009.png", "best quality", [f"{outfit_b}, dancing, jumping"], tags=BLANK)
    proj.run("scan"); proj.run("tag")
    # 본보기가 없을 때는 규칙에 없는 말이라 아무것도 맞히지 못한다
    assert {i.auto_label for i in proj.state.live()} == {"무표정"}

    assert proj.run("adopt-names", "--all") == 0
    state = proj.state
    named = {i.label for i in state.live() if i.set_name == "가"}
    assert named == set(expressions) and all(i.status == "confirmed" for i in state.live() if i.set_name == "가")
    cfg = proj.cfg
    from emokit.classify import needs_review
    for n, label in enumerate(expressions):
        item = proj.by_name(f"20261130_00{n}.png")
        assert item.auto_label == label, (label, item.alts)
        assert item.auto_score > 0.85 and not needs_review(cfg, item)
    stray = proj.by_name("20261130_009.png")                              # 어느 본보기와도 다른 그림
    assert stray.auto_label == "무표정" and needs_review(cfg, stray)


def test_adopt_names_only_known_labels_by_default(proj):
    make_image(proj.inbox / "웃음.png", SMILE)
    make_image(proj.inbox / "시선.png", SMILE)
    make_image(proj.inbox / "20261130_1.png", SMILE)
    proj.run("scan"); proj.run("tag")
    state = proj.state
    assert [i.label for i in adopt_names(proj.cfg, state)] == ["웃음"]
    assert sorted(i.label for i in adopt_names(proj.cfg, state, any_name=True)) == ["시선"]
    assert "시선" in state.custom_labels
    assert adopt_names(proj.cfg, state, any_name=True) == []              # 이미 확정한 것은 다시 건드리지 않는다


# ── 내보내기와 명령 ──
def test_strip_metadata_removes_text_and_hidden_copy_from_hosting(proj, capsys):
    make_nai_image(proj.inbox / "a.png", "secret prompt words", ["smile"], tags=SMILE, stealth=True)
    proj.run("scan"); proj.run("tag"); proj.confirm_all()
    assert proj.run("build") == 0
    hosted = proj.cfg.hosting_path / "1.png"
    assert read_metadata(hosted) is not None                              # 기본값: 그대로 복사하므로 남아 있다
    assert proj.run("meta", "--hosting") == 1
    assert "1장에 생성 정보" in capsys.readouterr().out

    proj.set_config("strip_metadata = false", "strip_metadata = true")
    assert proj.run("build") == 0
    assert read_metadata(hosted) is None
    with Image.open(hosted) as im:
        assert "Comment" not in im.info
    assert b"secret prompt" not in hosted.read_bytes()
    assert proj.run("meta", "--hosting") == 0
    library = proj.cfg.library_dir / "하루" / "기본" / "미소.png"
    assert read_metadata(library) is not None                             # 정리본은 원본 그대로


def test_strip_metadata_keeps_transparency_but_clears_hidden_copy(proj):
    """반투명한 그림은 투명도를 지킨 채로 숨은 사본만 지워야 한다."""
    path = proj.inbox / "a.png"
    im = Image.new("RGBA", (96, 96), (200, 30, 30, 128))
    embed_stealth(im, nai_fields("secret prompt words", ["smile"])).save(path, "PNG")
    (proj.inbox / "a.png.tags.json").write_text('{"smile": 0.92, "closed_mouth": 0.6}', encoding="utf-8")
    proj.set_config("strip_metadata = false", "strip_metadata = true")
    proj.run("scan"); proj.run("tag"); proj.confirm_all()
    assert proj.by_name("a.png").meta["found_in"] == "alpha"
    assert proj.run("build") == 0
    with Image.open(proj.cfg.hosting_path / "1.png") as out:
        assert out.mode == "RGBA" and read_stealth(out) is None
        alpha = np.array(out)[:, :, 3]
        assert 128 <= int(alpha.min()) and int(alpha.max()) <= 129       # 투명도는 사실상 그대로


def test_meta_command_for_files_and_project(proj, tmp_path, capsys):
    a = make_nai_image(proj.inbox / "a.png", "best quality, solo", [DESIGN + ", grin"], tags=SMILE, seed=77)
    make_nai_image(proj.inbox / "b.png", "best quality, solo", [DESIGN + ", bored"], tags=SMILE, text=False, stealth=True)
    make_image(proj.inbox / "c.png", SMILE)
    from emokit.cli import main
    assert main(["meta", str(a), str(proj.inbox / "c.png")]) == 0          # 프로젝트 밖에서도 파일만으로 동작
    out = capsys.readouterr().out
    assert "시드 77" in out and "NovelAI Diffusion V4.5 TEST" in out and "캐릭터 1:" in out and "생성 정보가 없습니다" in out
    proj.run("scan"); proj.run("tag")
    assert proj.run("meta") == 0
    out = capsys.readouterr().out
    assert "이미지 3장 중 생성 정보가 있는 것: 2장" in out and "알파 채널" in out and "텍스트 칸" in out
    with (proj.cfg.out_dir / "metadata.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["file"]: r["seed"] for r in rows} == {"a.png": "77", "b.png": "1234"}
    assert rows[0]["model"] == "NovelAI Diffusion V4.5 TEST"


def test_review_screen_gets_distinct_prompt_tags(proj):
    project_with(proj, {
        "a.png": (DESIGN + ", 2::despair, hopelessness::", BLANK),
        "b.png": (DESIGN + ", grin", BLANK),
        "c.png": (DESIGN, BLANK), "d.png": (DESIGN, BLANK),
    })
    make_image(proj.inbox / "plain.png", SMILE)
    proj.run("scan"); proj.run("tag")
    app = ReviewApp(proj.cfg, proj.state)
    items = {i["name"]: i for i in app.snapshot()["items"]}
    shown = [t for t, _ in items["a.png"]["prompt"]]
    assert shown[:2] == ["despair", "hopelessness"] and "white_hair" not in shown and "best_quality" not in shown
    assert items["a.png"]["meta"]["model"] == "NovelAI Diffusion V4.5 TEST"
    assert items["plain.png"]["prompt"] == [] and items["plain.png"]["meta"] == {}
    changed = app.set_label({"ids": [items["a.png"]["id"]], "label": "절망"})
    assert [t for t, _ in changed["items"][0]["prompt"]][:1] == ["despair"]


def test_images_without_tags_but_with_prompt_are_still_classified(proj):
    """태거를 돌리지 않아도(태그 없음) 프롬프트만으로 추천이 나온다."""
    make_nai_image(proj.inbox / "a.png", "solo", ["laughing, open mouth"])
    for n in range(3):
        make_nai_image(proj.inbox / f"p{n}.png", "solo", ["standing"])
    proj.run("scan"); proj.run("relabel")
    assert proj.by_name("a.png").auto_label == "웃음"


def test_words_rules_match_families_of_similar_words(proj):
    """규칙의 words 는 프롬프트에서만 찾고, 비슷한 말(가족)도 함께 찾는다."""
    from emokit.classify import family_of
    assert family_of("terrified") == "scared" and family_of("hopelessness") == "despair" and family_of("zzz") == "zzz"
    project_with(proj, {
        "1.png": (DESIGN + ", 2::terrified expression::", BLANK),         # scared 가족
        "2.png": (DESIGN + ", sorrowful eyes, lonely", BLANK),           # sad 가족
        "3.png": (DESIGN + ", condescending look", BLANK),                # contempt 가족
        "4.png": (DESIGN + ", no fear, standing", BLANK),                 # 부정한 말은 근거가 아니다
        "5.png": (DESIGN, {"scared": 0.0}),
    })
    got = {n: proj.by_name(n).auto_label for n in ("1.png", "2.png", "3.png", "4.png", "5.png")}
    assert got == {"1.png": "공포", "2.png": "슬픔", "3.png": "조소", "4.png": "무표정", "5.png": "무표정"}
    ctx = PromptContext(proj.state)
    ev = Evidence(proj.by_name("1.png"), ctx)
    assert ev.word("scared") == pytest.approx(0.9 * 0.8) and ev.word("sad") == 0.0
    assert Evidence(proj.by_name("1.png"), None).word("scared") == 0.0    # 프롬프트를 쓰지 않으면 0


def test_user_can_put_own_prompt_words_in_rules(proj):
    proj.set_config('[labels."분노"]', '[labels."위협"]\nany = {}\nnot = {}\nwords = { pointing = 0.9 }\n\n[labels."분노"]')
    project_with(proj, {
        "a.png": (DESIGN + ", pointing at viewer", BLANK),
        "b.png": (DESIGN, BLANK), "c.png": (DESIGN, BLANK), "d.png": (DESIGN, BLANK),
    })
    assert proj.by_name("a.png").auto_label == "위협"


def test_preview_table_shows_prompt_words_but_hides_explicit_ones(proj, tmp_path):
    project_with(proj, {
        "a.png": (DESIGN + ", despair, hopelessness", BLANK),
        "b.png": (DESIGN + ", grin", BLANK),
        "c.png": (DESIGN + ", nsfw, sex", BLANK),
        "d.png": (DESIGN, BLANK),
    })
    out = tmp_path / "pv"
    assert proj.run("sheet", "--out", str(out)) == 0
    text = (out / "preview.md").read_text(encoding="utf-8")
    assert "프롬프트에서 이 그림만의 말" in text and "despair, hopelessness" in text
    assert "nsfw" not in text and "sex" not in text                       # 수위 높은 그림의 말은 표에 싣지 않는다
    assert "가린 이미지: 1장" in text
    from emokit.sheet import is_hidden
    assert is_hidden(proj.cfg, proj.by_name("c.png")) and not is_hidden(proj.cfg, proj.by_name("a.png"))
    proj.set_config('max_rating = "sensitive"', 'max_rating = "explicit"')
    assert not is_hidden(proj.cfg, proj.by_name("c.png"))
