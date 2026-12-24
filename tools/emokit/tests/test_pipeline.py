"""전체 흐름 검사: 스캔 → 판별 → 확정 → 정리 → 표·문구 → 점검."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from conftest import ANGRY, BLANK, CRY, LAUGH, SMILE, SURPRISED, make_image
from emokit.build import make_plan
from emokit.check import check
from emokit.codes import CodeLock
from emokit.scan import scan


def fill_basic(proj):
    """캐릭터 1명, 세트 1개, 표정 3장."""
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.png", LAUGH)
    make_image(proj.inbox / "c.png", ANGRY)


def go(proj, *build_args):
    """scan → tag → 전부 확정 → build"""
    assert proj.run("scan") == 0
    assert proj.run("tag") == 0
    proj.confirm_all()
    return proj.run("build", *build_args)


# ── 스캔 ──
def test_scan_infers_character_and_set_from_folders(proj):
    make_image(proj.inbox / "root.png", SMILE)
    make_image(proj.inbox / "유나" / "one.png", SMILE)
    make_image(proj.inbox / "유나" / "실험복" / "two.png", SMILE)
    make_image(proj.inbox / "유나" / "실험복" / "깊은" / "three.png", SMILE)
    proj.run("scan")
    assert (proj.by_name("root.png").character, proj.by_name("root.png").set_name) == ("하루", "기본")
    assert (proj.by_name("one.png").character, proj.by_name("one.png").set_name) == ("유나", "기본")
    assert (proj.by_name("two.png").character, proj.by_name("two.png").set_name) == ("유나", "실험복")
    assert proj.by_name("three.png").set_name == "실험복"


def test_scan_handles_duplicates_broken_files_and_wrong_extensions(proj):
    a = make_image(proj.inbox / "a.png", SMILE)
    shutil.copy(a, proj.inbox / "a_copy.png")
    (proj.inbox / "broken.png").write_bytes(b"not an image")
    make_image(proj.inbox / "really_jpeg.png", SMILE, fmt="JPEG")
    (proj.inbox / "notes.txt").write_text("메모", encoding="utf-8")
    (proj.inbox / "_skip").mkdir()
    make_image(proj.inbox / "_skip" / "hidden.png", SMILE)
    cfg, state = proj.cfg, proj.state
    report = scan(cfg, state)
    assert report.total_images == 3 and len(state.items) == 2
    assert len(report.duplicates) == 1 and sorted(report.duplicates[0][1]) == ["a.png", "a_copy.png"]
    assert [rel for rel, _ in report.unreadable] == ["broken.png"]
    assert report.misc == ["notes.txt"]
    jpeg = next(i for i in state.items.values() if "really_jpeg.png" in i.sources)
    assert jpeg.ext == "jpg"


def test_rescan_is_stable_and_tracks_moves(proj):
    make_image(proj.inbox / "a.png", SMILE)
    proj.run("scan")
    first = proj.by_name("a.png")
    (proj.inbox / "유나").mkdir()
    (proj.inbox / "a.png").rename(proj.inbox / "유나" / "renamed.png")
    proj.run("scan")
    state = proj.state
    assert len(state.items) == 1
    moved = state.items[first.id]
    assert moved.sources == ["유나/renamed.png"] and moved.character == "유나" and not moved.missing


def test_route_rules_sort_non_image_files(proj):
    proj.set_config("# [[route]]\n# match = \"*.json\"\n# to = \"docs/lorebook\"",
                    "[[route]]\nmatch = \"*.json\"\nto = \"docs/lorebook\"")
    (proj.inbox / "lore.json").write_text("{}", encoding="utf-8")
    make_image(proj.inbox / "a.png", SMILE)           # a.png.tags.json 은 태그 파일이라 옮기지 않는다
    proj.run("scan")
    assert (proj.root / "docs" / "lorebook" / "lore.json").is_file()
    assert (proj.inbox / "lore.json").is_file()        # copy 모드에서는 원본 유지
    assert (proj.inbox / "a.png.tags.json").is_file()
    assert not (proj.root / "docs" / "lorebook" / "a.png.tags.json").exists()


# ── 정리 ──
def test_build_creates_library_hosting_and_outputs(proj):
    fill_basic(proj)
    assert go(proj) == 0
    cfg = proj.cfg
    lib = cfg.library_dir / "하루" / "기본"
    assert sorted(p.name for p in lib.iterdir()) == ["미소.png", "분노.png", "웃음.png"]
    assert sorted(p.name for p in cfg.hosting_path.iterdir()) == ["1.png", "2.png", "3.png"]
    # 번호는 실제로 쓰인 표정만, 설정 파일에 적힌 순서(… 미소, 웃음, 분노 …)대로 1부터 받는다
    assert proj.codes() == {
        ("하루", "기본", "미소", "0"): "1", ("하루", "기본", "웃음", "0"): "2", ("하루", "기본", "분노", "0"): "3",
    }
    # 호스팅 사본은 정리본과 내용이 같다
    assert (cfg.hosting_path / "1.png").read_bytes() == (lib / "미소.png").read_bytes()
    # 원본은 그대로
    assert (proj.inbox / "a.png").is_file()
    snippet = (cfg.out_dir / "prompt_snippet.md").read_text(encoding="utf-8")
    assert "미소=1, 웃음=2, 분노=3" in snippet
    assert "{번호}.png" in snippet
    for name in ("mapping.csv", "mapping.md", "report.md", "codes.json"):
        assert (cfg.out_dir / name).is_file()
    assert json.loads((cfg.out_dir / "codes.json").read_text(encoding="utf-8"))["entries"][0]["code"] == "1"
    errors, warnings = check(cfg.out_dir / "mapping.csv", cfg.hosting_path, strict=True)
    assert errors == [] and warnings == []


def test_first_label_gets_1_when_only_that_label_order_is_used(proj):
    """사용자의 예시처럼 '웃음 = 1' 로 시작하고 싶으면 설정에서 표정 순서를 바꾸면 된다."""
    make_image(proj.inbox / "a.png", {"expressionless": 0.9})
    make_image(proj.inbox / "b.png", LAUGH)
    go(proj)
    assert proj.codes()[("하루", "기본", "무표정", "0")] == "1"
    assert proj.codes()[("하루", "기본", "웃음", "0")] == "2"


def test_second_build_changes_nothing(proj):
    fill_basic(proj)
    go(proj)
    cfg = proj.cfg
    plan = make_plan(cfg, proj.state, CodeLock.load(cfg.lock_path))
    assert plan.ok and not plan.library_write and not plan.hosting_write
    assert not plan.library_remove and not plan.hosting_remove and not plan.new_codes
    stamp = (cfg.hosting_path / "2.png").stat().st_mtime_ns
    assert proj.run("build") == 0
    assert (cfg.hosting_path / "2.png").stat().st_mtime_ns == stamp


def test_dry_run_touches_nothing(proj):
    fill_basic(proj)
    assert go(proj, "--dry-run") == 0
    cfg = proj.cfg
    assert not any(cfg.library_dir.rglob("*.png")) and not any(cfg.hosting_path.iterdir())
    assert not cfg.lock_path.exists()


def test_unconfirmed_images_are_skipped_unless_include_auto(proj):
    fill_basic(proj)
    make_image(proj.inbox / "weak.png", BLANK)
    proj.run("scan"); proj.run("tag")
    assert proj.run("build") == 0
    assert not any(proj.cfg.hosting_path.iterdir())
    assert proj.run("build", "--include-auto") == 0
    # 확신 높은 3장만 들어가고, '검수 필요'인 weak.png 는 빠진다
    assert len(proj.mapping()) == 3


def test_adding_images_never_moves_existing_codes(proj):
    fill_basic(proj)
    go(proj)
    before = proj.codes()
    make_image(proj.inbox / "d.png", CRY)
    make_image(proj.inbox / "도윤" / "e.png", ANGRY)                # 새 캐릭터
    make_image(proj.inbox / "하루" / "밤" / "f.png", SMILE)        # 새 세트
    make_image(proj.inbox / "g.png", SMILE)                          # 같은 표정 두 번째 장
    go(proj)
    after = proj.codes()
    for key, code in before.items():
        assert after[key] == code
    assert after[("하루", "기본", "울음", "0")] == "4"
    assert after[("하루", "밤", "미소", "0")] == "101"
    assert after[("도윤", "기본", "분노", "0")] == "1003"
    assert after[("하루", "기본", "미소", "1")] == "10001"
    assert (proj.cfg.library_dir / "하루" / "기본" / "미소_2.png").is_file()
    assert len(set(after.values())) == len(after)


def test_relabel_renames_files_and_cleans_up(proj):
    fill_basic(proj)
    go(proj)
    cfg = proj.cfg
    state = proj.state
    item = next(i for i in state.items.values() if i.label == "분노")
    item.label = "짜증"
    state.save()
    (cfg.hosting_path / "README.txt").write_text("내가 둔 파일", encoding="utf-8")
    assert proj.run("build") == 0
    lib = cfg.library_dir / "하루" / "기본"
    assert sorted(p.name for p in lib.iterdir()) == ["미소.png", "웃음.png", "짜증.png"]
    names = sorted(p.name for p in cfg.hosting_path.iterdir())
    assert names == ["1.png", "2.png", "4.png", "README.txt"]     # 3.png 는 지워지고, 내가 둔 파일은 그대로
    assert check(cfg.out_dir / "mapping.csv", cfg.hosting_path, strict=True)[0] == []


def test_replacing_an_image_keeps_its_code(proj):
    fill_basic(proj)
    go(proj)
    cfg = proj.cfg
    old_bytes = (cfg.hosting_path / "1.png").read_bytes()
    (proj.inbox / "a.png").unlink()
    (proj.inbox / "a.png.tags.json").unlink()
    # 정리본만 남은 옛 이미지를 제외하고, 더 나은 새 '미소' 이미지를 넣는다
    state = proj.state
    old = next(i for i in state.items.values() if i.label == "미소")
    old.status = "excluded"
    state.save()
    make_image(proj.inbox / "better.png", SMILE, size=(60, 60))
    go(proj)
    assert proj.codes()[("하루", "기본", "미소", "0")] == "1"
    assert (cfg.hosting_path / "1.png").read_bytes() != old_bytes
    assert sorted(p.name for p in cfg.hosting_path.iterdir()) == ["1.png", "2.png", "3.png"]


def test_move_mode_empties_inbox_and_survives_label_swap(proj):
    proj.set_config('mode = "copy"', 'mode = "move"')
    fill_basic(proj)
    go(proj)
    cfg = proj.cfg
    assert not list(proj.inbox.glob("*.png"))
    lib = cfg.library_dir / "하루" / "기본"
    smile_bytes, laugh_bytes = (lib / "미소.png").read_bytes(), (lib / "웃음.png").read_bytes()
    # 두 이미지의 표정을 서로 맞바꾼다: 원본이 정리본뿐이라 서로의 자리를 덮어쓰면 안 된다
    state = proj.state
    for item in state.items.values():
        if item.label == "미소":
            item.label = "웃음"
        elif item.label == "웃음":
            item.label = "미소"
    state.save()
    assert proj.run("scan") == 0 and proj.run("build") == 0
    assert (lib / "미소.png").read_bytes() == laugh_bytes
    assert (lib / "웃음.png").read_bytes() == smile_bytes
    assert (cfg.hosting_path / "1.png").read_bytes() == laugh_bytes
    assert not list(lib.glob("*.emokit-tmp"))
    assert len(proj.state.live()) == 3


def test_mixed_extensions_are_unified_to_png(proj):
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.jpg", LAUGH)
    make_image(proj.inbox / "c.webp", ANGRY, mode="RGBA")
    go(proj)
    cfg = proj.cfg
    hosted = sorted(cfg.hosting_path.iterdir())
    assert [p.suffix for p in hosted] == [".png", ".png", ".png"]
    for p in hosted:
        with Image.open(p) as im:
            assert im.format == "PNG"
    with Image.open(cfg.hosting_path / "3.png") as im:
        assert im.mode == "RGBA"                         # 투명도 유지
    # 정리본은 원래 형식 그대로
    assert (cfg.library_dir / "하루" / "기본" / "웃음.jpg").is_file()
    assert check(cfg.out_dir / "mapping.csv", cfg.hosting_path, strict=True)[0] == []


def test_keep_format_lists_file_names_in_prompt(proj):
    proj.set_config('format = "auto"', 'format = "keep"')
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.jpg", LAUGH)
    go(proj)
    snippet = (proj.cfg.out_dir / "prompt_snippet.md").read_text(encoding="utf-8")
    assert "미소=1.png, 웃음=2.jpg" in snippet and "{파일}" in snippet


def test_webp_export_with_resize(proj):
    proj.set_config('format = "auto"', 'format = "webp"')
    proj.set_config("max_side = 0", "max_side = 32")
    make_image(proj.inbox / "a.png", SMILE, size=(64, 128), mode="RGBA")
    go(proj)
    with Image.open(proj.cfg.hosting_path / "1.webp") as im:
        assert im.format == "WEBP" and im.size == (16, 32)


def test_strip_metadata_removes_png_text(proj):
    proj.set_config("strip_metadata = false", "strip_metadata = true")
    info = PngInfo()
    info.add_text("parameters", "secret prompt, masterpiece")
    make_image(proj.inbox / "a.png", SMILE, pnginfo=info)
    go(proj)
    cfg = proj.cfg
    with Image.open(cfg.library_dir / "하루" / "기본" / "미소.png") as im:
        assert "parameters" in im.info                   # 정리본은 원본 그대로
    hosted = cfg.hosting_path / "1.png"
    with Image.open(hosted) as im:
        assert "parameters" not in im.info
    assert b"secret prompt" not in hosted.read_bytes()


def test_label_names_that_collide_are_reported(proj):
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.png", SMILE)
    make_image(proj.inbox / "c.png", LAUGH)
    proj.run("scan"); proj.run("tag")
    state = proj.state
    items = sorted(state.live(), key=lambda i: i.sources[0])
    items[0].label = items[1].label = "웃음"             # 웃음.png, 웃음_2.png
    items[2].label = "웃음_2"                             # 두 번째 장의 파일 이름과 겹친다
    for i in items:
        i.status = "confirmed"
    state.save()
    assert proj.run("build") == 1
    assert not any(proj.cfg.hosting_path.iterdir())


# ── 프롬프트 문구 ──
def test_rule_style_when_every_set_has_the_same_expressions(proj):
    for set_name in ("", "밤"):
        base = proj.inbox / "하루" / set_name if set_name else proj.inbox
        make_image(base / "s.png", SMILE)
        make_image(base / "a.png", ANGRY)
    go(proj)
    snippet = (proj.cfg.out_dir / "prompt_snippet.md").read_text(encoding="utf-8")
    assert "{번호} = 세트 번호 × 100 + 표정 번호" in snippet
    assert "세트 번호: 기본=0, 밤=1" in snippet
    assert "표정 번호: 미소=1, 분노=2" in snippet


def test_table_style_when_sets_differ(proj):
    make_image(proj.inbox / "s.png", SMILE)
    make_image(proj.inbox / "a.png", ANGRY)
    make_image(proj.inbox / "하루" / "밤" / "a.png", ANGRY)
    go(proj)
    snippet = (proj.cfg.out_dir / "prompt_snippet.md").read_text(encoding="utf-8")
    assert "- 기본: 미소=1, 분노=2" in snippet and "- 밤: 분노=102" in snippet
    report = (proj.cfg.out_dir / "report.md").read_text(encoding="utf-8")
    assert "| 미소 | 1 | · |" in report


def test_custom_image_syntax(proj):
    proj.set_config('image_syntax = "![]({url})"', "image_syntax = '<img src=\"{url}\">'")
    proj.set_config('base_url = ""', 'base_url = "https://img.example/face"')
    fill_basic(proj)
    go(proj)
    snippet = (proj.cfg.out_dir / "prompt_snippet.md").read_text(encoding="utf-8")
    assert '<img src="https://img.example/face/{번호}.png">' in snippet
    assert proj.mapping()[0]["url"] == "https://img.example/face/1.png"


# ── 점검 ──
def test_check_catches_missing_extra_and_fake_files(proj):
    fill_basic(proj)
    go(proj)
    cfg = proj.cfg
    mapping = cfg.out_dir / "mapping.csv"
    (cfg.hosting_path / "2.png").unlink()
    (cfg.hosting_path / "3.png").write_bytes(b"\xff\xd8\xff" + b"0" * 20)     # 확장자는 png, 내용은 jpg
    make_image(cfg.hosting_path / "999.png")
    errors, warnings = check(mapping, cfg.hosting_path)
    assert any("2.png" in e and "없습니다" in e for e in errors)
    assert any("3.png" in e and "다릅니다" in e for e in errors)
    assert any("999.png" in w for w in warnings)
    assert any("999.png" in e for e in check(mapping, cfg.hosting_path, strict=True)[0])
    assert proj.run("check") == 1


# ── 명령줄 ──
def test_run_skip_review_end_to_end(proj, capsys):
    fill_basic(proj)
    assert proj.run("run", "--skip-review", "--include-auto") == 0
    assert len(proj.mapping()) == 3
    assert proj.run("status") == 0
    out = capsys.readouterr().out
    assert "이미지 3장" in out and "방식: positional" in out


def test_rename_label_keeps_code_and_updates_config(proj):
    fill_basic(proj)
    go(proj)
    code = proj.codes()[("하루", "기본", "분노", "0")]
    assert proj.run("rename-label", "분노", "격노") == 0
    assert proj.run("build") == 0
    assert proj.codes()[("하루", "기본", "격노", "0")] == code
    assert (proj.cfg.library_dir / "하루" / "기본" / "격노.png").is_file()
    assert "격노" in proj.cfg.labels and "분노" not in proj.cfg.labels


def test_export_and_import_labels(proj, tmp_path):
    fill_basic(proj)
    proj.run("scan"); proj.run("tag")
    out = tmp_path / "labels.csv"
    assert proj.run("export-labels", str(out)) == 0
    import csv
    with out.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    rows[0]["label"] = "직접지은이름"
    rows[1]["status"] = "excluded"
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    assert proj.run("import-labels", str(out)) == 0
    state = proj.state
    assert state.items[rows[0]["id"]].label == "직접지은이름" and state.items[rows[0]["id"]].status == "confirmed"
    assert state.items[rows[1]["id"]].status == "excluded"
    assert "직접지은이름" in state.custom_labels


def test_ci_init_writes_workflow_and_standalone_checker(proj):
    fill_basic(proj)
    go(proj)
    (proj.root / ".git").mkdir()
    (proj.root / ".git" / "config").write_text('[remote "origin"]\n\turl = https://github.com/u/r.git\n', encoding="utf-8")
    (proj.root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    assert proj.run("ci-init") == 0
    wf = (proj.root / ".github" / "workflows" / "emokit-check.yml").read_text(encoding="utf-8")
    assert '--mapping "out/mapping.csv" --hosting "assets/20_hosting" --strict' in wf
    # 저장소에 들어가는 점검 스크립트는 emokit 을 설치하지 않아도 혼자 돌아야 한다
    import subprocess, sys
    script = proj.root / "tools" / "emokit_check.py"
    done = subprocess.run([sys.executable, "-I", str(script), "--strict"], cwd=proj.root, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "점검 통과" in done.stdout
    # 주소도 저장소 정보로 채워진다
    proj.run("build")
    assert proj.mapping()[0]["url"] == "https://cdn.jsdelivr.net/gh/u/r@main/assets/20_hosting/1.png"


def test_commands_outside_a_project_fail_politely(tmp_path, capsys):
    from emokit.cli import main
    assert main(["-C", str(tmp_path), "status"]) == 1
    assert "emokit init" in capsys.readouterr().out


def test_config_saved_with_bom_still_loads(proj):
    path = proj.root / "emokit.toml"
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert proj.cfg.name == "하루"
    fill_basic(proj)
    assert go(proj) == 0


def test_run_skips_review_when_nothing_waits(proj, capsys):
    fill_basic(proj)
    go(proj)
    capsys.readouterr()
    assert proj.run("run", "--no-browser") == 0          # 검수 화면을 띄우고 멈추지 않아야 한다
    assert "건너뜁니다" in capsys.readouterr().out


# ── 폴더 단계, 제외 패턴 ──
def test_inbox_levels_can_map_first_folder_to_set(proj):
    proj.set_config('inbox_levels = ["character", "set"]', 'inbox_levels = ["set"]')
    make_image(proj.inbox / "밤" / "a.png", SMILE)
    make_image(proj.inbox / "b.png", SMILE)
    proj.run("scan")
    assert (proj.by_name("a.png").character, proj.by_name("a.png").set_name) == ("하루", "밤")
    assert (proj.by_name("b.png").character, proj.by_name("b.png").set_name) == ("하루", "기본")


def test_exclude_patterns_skip_files(proj, capsys):
    proj.set_config("exclude = []", 'exclude = ["컷씬*", "*_bg.png"]')
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "컷씬1.png", SMILE)
    make_image(proj.inbox / "room_BG.png", SMILE)
    proj.run("scan")
    assert [Path(i.sources[0]).name for i in proj.state.live()] == ["a.png"]
    assert "2개는 건너뛰었습니다" in capsys.readouterr().out


# ── 화면 없이 확인하기 ──
def test_eval_uses_file_names_as_ground_truth(proj):
    from emokit.evaluate import evaluate, truth_from_name
    labels = set(proj.cfg.label_names)
    assert truth_from_name("웃음", labels) == "웃음"
    assert truth_from_name("웃음2", labels) == "웃음" and truth_from_name("웃음_3", labels) == "웃음"
    assert truth_from_name("20261130_0001", labels) is None and truth_from_name("2", labels) is None
    make_image(proj.inbox / "웃음.png", LAUGH)
    make_image(proj.inbox / "분노.png", ANGRY)
    make_image(proj.inbox / "슬픔.png", SMILE)            # 일부러 틀린 이름
    make_image(proj.inbox / "20261130_001.png", CRY)      # 이름 없는 파일은 평가하지 않는다
    proj.run("scan"); proj.run("tag")
    rows, skipped = evaluate(proj.cfg, proj.state)
    got = {r.truth: (r.predicted, r.ok) for r in rows}
    assert got == {"웃음": ("웃음", True), "분노": ("분노", True), "슬픔": ("미소", False)}
    assert skipped == 1
    assert next(r for r in rows if r.truth == "슬픔").rank > 1


def test_preview_writes_sheet_and_table_without_touching_outputs(proj, tmp_path, capsys):
    make_image(proj.inbox / "웃음.png", LAUGH)
    make_image(proj.inbox / "a.png", ANGRY)
    make_image(proj.inbox / "weak.png", BLANK)
    make_image(proj.inbox / "adult.png", {**SMILE, "_rating": "explicit"})
    out = tmp_path / "pv"
    assert proj.run("preview", "--out", str(out)) == 0
    text = (out / "preview.md").read_text(encoding="utf-8")
    assert "이미지 4장: 확정 0, 추천 3, 검수 필요 1" in text
    assert "가린 이미지: 1장" in text
    assert "추천 1순위가 정답: **1/1**" in text
    sheets = sorted(out.glob("sheet-*.jpg"))
    assert len(sheets) == 1
    with Image.open(sheets[0]) as im:
        assert im.format == "JPEG" and im.width > 1000
    cfg = proj.cfg
    assert not any(cfg.library_dir.rglob("*.png")) and not any(cfg.hosting_path.iterdir())
    assert not cfg.lock_path.exists()
    assert proj.by_name("adult.png").rating == "explicit"
    # 판별을 다시 하지 않고 그림만 다시 만들기
    assert proj.run("sheet", "--out", str(out), "--only", "review") == 0
    assert "이미지 1장" in (out / "preview.md").read_text(encoding="utf-8")
    assert proj.run("eval") == 0
    assert "1/1" in capsys.readouterr().out


def test_sheet_paginates_and_survives_missing_font(proj, tmp_path, monkeypatch):
    import emokit.sheet as sheet
    monkeypatch.setattr(sheet, "find_korean_font", lambda: None)   # 한글 글꼴이 없는 환경
    monkeypatch.setattr(sheet, "PER_SHEET", 5)
    for n in range(12):
        make_image(proj.inbox / f"{n}.png", LAUGH if n % 2 else ANGRY)
    proj.run("scan"); proj.run("tag")
    cfg, state = proj.cfg, proj.state
    rows = sheet.preview_rows(cfg, state)
    assert [r.n for r, _ in rows] == list(range(1, 13))
    paths = sheet.make_sheets(cfg, rows, tmp_path / "s")
    assert [p.name for p in paths] == ["sheet-1.jpg", "sheet-2.jpg", "sheet-3.jpg"]
