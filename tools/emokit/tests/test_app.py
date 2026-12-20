"""앱(창 하나로 쓰는 화면) 검사: 설정 편집, 작업 실행, 검수와의 충돌 방지, 파일 넣기, HTTP 접근 제한, 실행기."""

from __future__ import annotations

import csv
import io
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from conftest import ANGRY, BLANK, LAUGH, SMILE, make_image
from emokit.app import tomledit
from emokit.app.core import REWIDTH_CONFIRM, AppCore, load_recent
from emokit.app.jobs import JobRunner
from emokit.app.server import AppServer
from emokit.config import LabelRule, default_config_text
from emokit.review.server import ApiError

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """최근 프로젝트 목록, 실행 정보 파일이 사용자의 진짜 폴더에 쓰이지 않게."""
    h = tmp_path / "emokit-home"
    monkeypatch.setenv("EMOKIT_HOME", str(h))
    return h


@pytest.fixture
def opened():
    calls: list[Path] = []
    return calls


@pytest.fixture
def core(proj, opened):
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.png", LAUGH)
    make_image(proj.inbox / "c.png", ANGRY)
    make_image(proj.inbox / "weak.png", BLANK)
    c = AppCore(opener=opened.append, picker=lambda initial: "/picked", shortcut_maker=lambda: ["바탕화면/emokit.lnk"])
    c.open_project(str(proj.root))
    return c


def run_job(core: AppCore, kind: str, **params) -> dict:
    core.start_job({"kind": kind, "params": params})
    job = core.jobs.wait(30)
    assert job is not None and not job.running
    view = job.view(0)
    return view


# ── 설정 편집기 ───────────────────────────────────────────────────
def test_set_value_keeps_comments_and_validates(tmp_path):
    text = default_config_text("하루")
    out = tomledit.set_value(text, "classify", "review_below", 0.7)
    assert "review_below = 0.7        # 최고 점수가 이보다 낮으면 '검수 필요'" in out
    out = tomledit.set_value(out, "prompt", "image_syntax", '<img src="{url}">')
    out = tomledit.set_value(out, "paths", "exclude", ["컷씬*", "*_배경.png"])
    out = tomledit.set_value(out, "hosting", "user", 'a"b\\c')
    cfg = tomledit.validate(tmp_path, out)
    assert cfg.review_below == 0.7 and cfg.image_syntax == '<img src="{url}">'
    assert cfg.exclude == ["컷씬*", "*_배경.png"] and cfg.hosting_user == 'a"b\\c'
    # 바뀐 줄 말고는 그대로
    changed = [a for a, b in zip(text.splitlines(), out.splitlines()) if a != b]
    assert len(changed) == 4 and len(text.splitlines()) == len(out.splitlines())


def test_set_value_inserts_missing_key_section_and_multiline_array(tmp_path):
    text = '[project]\nname = "x"\n\n[paths]\nexclude = [\n  "a*",\n  "b*",\n]  # 여러 줄\n\n[labels."웃음"]\nany = { smile = 1.0 }\n'
    out = tomledit.set_value(text, "paths", "exclude", ["c*"])
    out = tomledit.set_value(out, "classify", "min_score", 0.2)        # 없는 표 → 끝에 추가
    out = tomledit.set_value(out, "project", "extra", True)            # 없는 키 → 그 표 안에 추가
    cfg = tomledit.validate(tmp_path, out)
    assert cfg.exclude == ["c*"] and cfg.min_score == 0.2 and "웃음" in cfg.labels
    assert out.index("extra = true") < out.index("[paths]")


def test_label_rule_add_replace_remove(tmp_path):
    text = default_config_text("하루")
    out = tomledit.set_label_rule(text, LabelRule("웃음", any={"laughing": 1.0, ":d": 0.8}, words={"happy": 0.5}))
    out = tomledit.set_label_rule(out, LabelRule("자신만만", any={"smug": 0.9}))
    out = tomledit.remove_label_rule(out, "삐짐")
    cfg = tomledit.validate(tmp_path, out)
    assert cfg.labels["웃음"].any == {"laughing": 1.0, ":d": 0.8} and cfg.labels["웃음"].not_ == {}
    assert list(cfg.labels)[-1] == "자신만만" and "삐짐" not in cfg.labels
    assert list(cfg.labels).index("웃음") == 2          # 바꿔도 순서(번호를 처음 매길 때의 순서)는 그대로
    with pytest.raises(tomledit.EditError):
        tomledit.remove_label_rule(out, "없는표정")
    with pytest.raises(tomledit.EditError):
        tomledit.validate(tmp_path, out + "\n[broken\n")


# ── 프로젝트 열기, 현황 ───────────────────────────────────────────
def test_open_from_subfolder_and_recent(core, proj):
    other = AppCore()
    other.open_project(str(proj.root / "assets" / "00_inbox"))      # 안쪽 폴더를 골라도 프로젝트를 찾는다
    assert other.session.root == proj.root.resolve()
    assert load_recent()[0]["path"] == str(proj.root.resolve())
    with pytest.raises(ApiError) as e:
        other.open_project(str(proj.root.parent))
    assert e.value.status == 404


def test_status_before_and_after_prepare(core):
    st = core.status()
    assert st["inbox"] == {"files": 4, "new": 4} and st["counts"]["total"] == 0
    view = run_job(core, "prepare")
    assert view["ok"] and view["result"]["images"] == 4 and view["result"]["review"] >= 1
    assert any("판별: 4장 완료" in line for line in view["lines"])       # 명령 창에 쓰던 글이 작업 기록으로 들어온다
    st = core.status()
    assert st["inbox"]["new"] == 0 and st["counts"]["untagged"] == 0 and st["counts"]["total"] == 4
    # 작업이 끝나면 검수 쪽 상태도 새로 읽혀 있다
    assert len(core.session.review.snapshot()["items"]) == 4


def test_review_changes_blocked_while_job_runs(core):
    run_job(core, "prepare")
    gate = threading.Event()
    core.jobs.start("test", "느린 작업", lambda job: gate.wait(10) and {})
    ids = [i["id"] for i in core.session.review.snapshot()["items"]]
    with pytest.raises(ApiError) as e:
        core.review_post("/api/accept", {"ids": ids})
    assert e.value.status == 409
    with pytest.raises(ApiError) as e:
        core.start_job({"kind": "build"})
    assert e.value.status == 409
    with pytest.raises(ApiError):
        core.save_settings({"changes": {"classify.review_below": 0.6}})
    gate.set()
    core.jobs.wait()
    out = core.review_post("/api/accept", {"ids": ids})
    assert out["items"]


def test_build_flow_plan_and_outputs(core, proj):
    run_job(core, "prepare")
    snap = core.session.review.snapshot()
    core.review_post("/api/accept", {"ids": [i["id"] for i in snap["items"] if i["auto_label"]]})
    plan = core.plan()
    assert plan["entries"] and all(e["new"] for e in plan["entries"]) and not plan["errors"]
    view = run_job(core, "build")
    assert view["ok"]
    out = core.outputs()
    assert out["built"] and "[표정 이미지 규칙]" in out["snippet"] and len(out["mapping"]) == len(plan["entries"])
    assert not any(e["new"] for e in core.plan()["entries"])          # 다시 보면 모두 잠긴 번호
    st = core.status()
    assert st["built"]["count"] == len(plan["entries"]) and st["coverage"]["rows"]


def test_labels_rules_and_rename_keep_code(core, proj):
    run_job(core, "prepare")
    proj.confirm_all()
    core.session.reload()
    run_job(core, "build")
    before = {r["label"]: r["code"] for r in proj.mapping()}
    data = core.save_rule({"name": "자신만만", "any": {"smug": 0.9}, "not": {}, "words": {"smug": 0.8}})
    assert any(l["name"] == "자신만만" and l["rule"]["any"] == {"smug": 0.9} for l in data["labels"])
    with pytest.raises(ApiError):
        core.save_rule({"name": "엉터리", "any": {"smile": 3}})          # 가중치는 0~1
    with pytest.raises(ApiError):
        core.remove_rule({"name": "무표정"})                             # 기본값 표정은 지울 수 없음
    core.remove_rule({"name": "자신만만"})
    assert "자신만만" not in proj.cfg.labels
    view = run_job(core, "rename_label", old="웃음", new="함박웃음")
    assert view["ok"]
    run_job(core, "build")
    after = {r["label"]: r["code"] for r in proj.mapping()}
    assert after["함박웃음"] == before["웃음"]                            # 번호 유지
    assert '[labels."함박웃음"]' in (proj.root / "emokit.toml").read_text(encoding="utf-8")
    with pytest.raises(ApiError):
        core.start_job({"kind": "rename_label", "params": {"old": "미소", "new": "미소"}})


def test_settings_save_validate_and_backup(core, proj):
    data = core.settings()
    keys = {f["key"]: f for g in data["groups"] for f in g["fields"]}
    assert keys["classify.review_below"]["value"] == 0.55 and keys["paths.inbox_levels"]["value"] == "character/set"
    core.save_settings({"changes": {"classify.review_below": 0.7, "paths.inbox_levels": "set", "export.strip_metadata": True,
                                    "paths.exclude": "컷씬*, *_배경.png"}})
    cfg = proj.cfg
    assert cfg.review_below == 0.7 and cfg.inbox_levels == ["set"] and cfg.strip_metadata and cfg.exclude == ["컷씬*", "*_배경.png"]
    text = (proj.root / "emokit.toml").read_text(encoding="utf-8")
    assert "# 최고 점수가 이보다 낮으면 '검수 필요'" in text                # 주석이 남아 있다
    assert list((proj.root / ".emokit" / "backup").glob("emokit-*.toml"))
    for bad in ({"classify.review_below": 3}, {"organize.mode": "delete"}, {"nope.key": 1}, {"prompt.image_syntax": "주소 없음"}):
        with pytest.raises(ApiError):
            core.save_settings({"changes": bad})
    assert proj.cfg.review_below == 0.7                                   # 실패한 저장은 파일을 바꾸지 않는다
    with pytest.raises(ApiError):
        core.save_raw_settings({"text": "[project\nname = 1"})
    raw = (proj.root / "emokit.toml").read_text(encoding="utf-8").replace("review_below = 0.7", "review_below = 0.65")
    core.save_raw_settings({"text": raw})
    assert proj.cfg.review_below == 0.65


def test_broken_config_opens_with_error_and_can_be_fixed(core, proj):
    path = proj.root / "emokit.toml"
    good = path.read_text(encoding="utf-8")
    path.write_text(good.replace('mode = "copy"', 'mode = "copyy"'), encoding="utf-8")
    other = AppCore()
    other.open_project(str(proj.root))
    assert "organize.mode" in other.status()["error"]
    with pytest.raises(ApiError):
        other.start_job({"kind": "prepare"})
    assert other.settings()["error"]
    other.save_raw_settings({"text": good})
    assert other.session.error is None and other.status()["counts"]["total"] == 0


def test_upload_into_inbox(core, proj):
    data = io.BytesIO()
    from PIL import Image
    Image.new("RGB", (8, 8), (1, 2, 3)).save(data, "PNG")
    raw = data.getvalue()
    r = core.upload("새 그림.png", "하루/교복", io.BytesIO(raw), len(raw))
    assert r == {"status": "added", "file": "하루/교복/새 그림.png"}
    assert core.upload("새 그림.png", "하루/교복", io.BytesIO(raw), len(raw))["status"] == "same"
    other = io.BytesIO()
    Image.new("RGB", (8, 8), (9, 9, 9)).save(other, "PNG")
    r = core.upload("새 그림.png", "하루/교복", io.BytesIO(other.getvalue()), len(other.getvalue()))
    assert r["status"] == "renamed" and r["file"] == "하루/교복/새 그림_2.png"
    r = core.upload("../../밖.png", "../..", io.BytesIO(raw), len(raw))   # 경로 장난은 inbox 안으로
    assert (proj.inbox / r["file"]).is_file() and ".." not in r["file"]
    for name, folder in (("문서.txt", ""), ("a.png", "a/b/c")):
        with pytest.raises(ApiError):
            core.upload(name, folder, io.BytesIO(raw), len(raw))
    assert not list(proj.inbox.rglob(".emokit-upload-*"))
    assert "하루/교복" in core.inbox_folders()["folders"]


def test_open_targets_are_whitelisted(core, opened, proj):
    core.open_target("inbox")
    assert opened[-1] == proj.cfg.inbox_dir
    with pytest.raises(ApiError):
        core.open_target("../../Windows")
    with pytest.raises(ApiError) as e:
        core.open_target("report")                                         # 아직 정리 전
    assert e.value.status == 404
    assert core.pick_folder()["path"] == "/picked"
    assert core.make_shortcuts()["made"] == ["바탕화면/emokit.lnk"]


def test_rewidth_needs_confirmation(core, proj):
    run_job(core, "prepare")
    proj.confirm_all()
    core.session.reload()
    run_job(core, "build")
    with pytest.raises(ApiError):
        core.start_job({"kind": "rewidth", "params": {"emotion": 3, "confirm": "네"}})
    with pytest.raises(ApiError):
        core.start_job({"kind": "rewidth", "params": {"confirm": REWIDTH_CONFIRM}})
    view = run_job(core, "rewidth", emotion=3, confirm=REWIDTH_CONFIRM)
    assert view["ok"] and core.codes()["scheme"]["emotion_width"] == 3


def test_export_and_import_labels(core, proj):
    run_job(core, "prepare")
    view = run_job(core, "export_labels")
    path = proj.root / view["result"]["file"]
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    for row in rows:
        row["label"] = "멍함" if row["file"] == "weak.png" else ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
    core.import_labels_text(buf.getvalue())
    job = core.jobs.wait()
    assert job.ok and job.result["confirmed"] == 1
    assert proj.by_name("weak.png").label == "멍함" and proj.by_name("weak.png").status == "confirmed"


def test_tools_jobs_return_data(core, proj):
    run_job(core, "prepare")
    view = run_job(core, "preview", only="all")
    assert view["ok"] and view["result"]["rows"] and view["result"]["sheets"]
    assert core.preview_image(view["result"]["sheets"][0]).is_file()
    with pytest.raises(ApiError):
        core.preview_image("../emokit.toml")
    assert run_job(core, "eval")["result"]["rows"] == []
    assert run_job(core, "meta")["result"]["with_meta"] == 0
    assert run_job(core, "check")["ok"] is False                         # 아직 번호 표가 없음


def test_create_project(tmp_path):
    c = AppCore()
    c.create_project(str(tmp_path), "새봇", "하루")
    assert c.session.cfg.name == "하루" and (tmp_path / "새봇" / "assets" / "00_inbox").is_dir()
    with pytest.raises(ApiError):
        c.create_project(str(tmp_path), "새봇")                           # 이미 프로젝트
    (tmp_path / "찬폴더").mkdir()
    (tmp_path / "찬폴더" / "x.txt").write_text("x")
    with pytest.raises(ApiError):
        c.create_project(str(tmp_path), "찬폴더")
    with pytest.raises(ApiError):
        c.create_project(str(tmp_path / "없음"), "a")


def test_tagging_can_be_stopped(proj):
    from emokit.tagger import SidecarTagger, tag_all
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.png", LAUGH)
    proj.run("scan")
    cfg, state = proj.cfg, proj.state
    seen = []
    stats = tag_all(cfg, state, SidecarTagger(), log=lambda s: None, progress=lambda d, t: seen.append((d, t)), stop=lambda: True)
    assert stats["stopped"] == 1 and stats["tagged"] == 0 and seen == [(0, 2)]
    stats = tag_all(cfg, state, SidecarTagger(), log=lambda s: None, progress=lambda d, t: seen.append((d, t)))
    assert stats["tagged"] == 2 and seen[-1] == (2, 2)


def test_should_exit_rules():
    c = AppCore()
    now = c.started
    assert not c.should_exit(now + 10)                    # 창이 뜨기를 기다리는 중
    c.ping("w1")
    t = c.clients["w1"]
    assert not c.should_exit(t + 60)
    c.ping("w2")
    c.bye("w1")
    assert not c.should_exit(time.monotonic() + 1)        # 다른 창이 아직 열려 있음
    c.bye("w2")
    assert not c.should_exit(time.monotonic() + 1)        # 새로 고침일 수 있으니 잠깐 기다림
    assert c.should_exit(time.monotonic() + 30)
    gate = threading.Event()
    c.jobs.start("x", "작업", lambda job: gate.wait(5) and {})
    assert not c.should_exit(time.monotonic() + 10_000)  # 작업 중에는 끄지 않음
    gate.set(); c.jobs.wait()


def test_job_runner_basics():
    r = JobRunner()
    job = r.start("x", "실험", lambda job: (job.log("하나\n둘"), job.set_progress("p", 1, 2), {"ok": True, "n": 1})[-1])
    r.wait()
    v = job.view(0)
    assert v["lines"] == ["하나", "둘"] and v["ok"] and v["result"]["n"] == 1 and v["next"] == 2
    assert job.view(1)["lines"] == ["둘"]
    job2 = r.start("y", "터짐", lambda job: 1 / 0)
    r.wait()
    assert job2.ok is False and any("ZeroDivisionError" in l for l in job2.lines)
    job3 = r.start("z", "다운로드", lambda job: job.log("  model.onnx: 35% (130MB / 370MB)") or {})
    r.wait()
    assert job3.progress == {"label": "model.onnx 내려받는 중", "done": 35, "total": 100}


# ── HTTP ──────────────────────────────────────────────────────────
@pytest.fixture
def server(core):
    s = AppServer(core)
    s.start()
    yield s
    s.stop()


def call(server, path, body=None, token=True, raw=None, method=None, host=None):
    url = f"http://127.0.0.1:{server.port}{path}"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Emokit-Token"] = server.token
    if host:
        headers["Host"] = host
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data is not None else "GET"))
    try:
        with OPENER.open(req, timeout=10) as resp:
            ctype = resp.headers.get("Content-Type", "")
            payload = resp.read()
            return resp.status, json.loads(payload) if "json" in ctype else payload
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_http_pages_and_access_rules(server):
    status, page = call(server, f"/?t={server.token}", token=False)
    assert status == 200 and server.token.encode() in page and b"__EMOKIT_TOKEN__" not in page
    status, page = call(server, f"/review/?t={server.token}", token=False)
    assert status == 200 and b'const APP = "1" === "1"' in page and b'fetch("api/state' in page
    assert call(server, "/", token=False)[0] == 403                                   # 토큰 없음
    assert call(server, "/api/status", host="evil.example:80")[0] == 403              # 다른 이름으로 부름
    assert call(server, "/favicon.ico", token=False)[0] == 200                         # 아이콘만 토큰 없이
    # POST 는 머리글의 토큰만 받는다 (다른 사이트가 주소만으로 부를 수 없게)
    assert call(server, f"/api/project/close?t={server.token}", {}, token=False)[0] == 403
    assert call(server, f"/api/bye?t={server.token}&c=x", {}, token=False)[0] == 200  # 창 닫힘 신호만 예외


def test_http_job_review_upload_round_trip(server, core, proj):
    status, data = call(server, "/api/job", {"kind": "prepare"})
    assert status == 200 and data["job"]["running"] in (True, False)
    core.jobs.wait()
    status, data = call(server, "/api/job?since=0")
    assert data["job"]["ok"] and data["job"]["lines"]
    status, snap = call(server, "/review/api/state")
    assert status == 200 and len(snap["items"]) == 4
    first = snap["items"][0]
    status, thumb = call(server, f"/review/thumb/{first['id']}")
    assert status == 200 and thumb[:4] == b"RIFF"
    status, out = call(server, "/review/api/label", {"ids": [first["id"]], "label": "멍함"})
    assert status == 200 and out["items"][0]["label"] == "멍함"
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (6, 6), (5, 5, 5)).save(buf, "PNG")
    status, up = call(server, "/api/inbox/upload?name=%EC%83%88.png&dir=", raw=buf.getvalue())
    assert status == 200 and up["status"] == "added" and (proj.inbox / "새.png").is_file()
    status, err = call(server, "/api/inbox/upload?name=x.exe&dir=", raw=b"MZ")
    assert status == 400 and "x.exe" in err["error"]
    big = buf.getvalue() + b"\0" * (3 << 20)            # 큰 파일을 거절해도 까닭이 화면에 닿는다
    status, err = call(server, "/api/inbox/upload?name=big.png&dir=a/b/c", raw=big)
    assert status == 400 and "폴더 단계" in err["error"]
    for path in ("/api/home", "/api/status", "/api/plan", "/api/labels", "/api/codes", "/api/settings", "/api/inbox", "/api/outputs"):
        assert call(server, path)[0] == 200, path


# ── 실행기 ────────────────────────────────────────────────────────
def test_launcher_single_instance_and_quit(proj, home):
    from emokit.app import desktop, main
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("rc", main([str(proj.root), "--window", "none"])), daemon=True)
    t.start()
    info = None
    for _ in range(100):
        info = desktop.running_instance(timeout=0.5)
        if info:
            break
        time.sleep(0.05)
    assert info and info["version"]
    # 두 번째 실행은 새 서버를 띄우지 않고 떠 있는 것을 쓴다
    assert main(["--window", "none"]) == 0
    status = OPENER.open(urllib.request.Request(f"http://127.0.0.1:{info['port']}/api/home?t={info['token']}"), timeout=5)
    assert json.loads(status.read())["project"]["root"] == str(proj.root.resolve())
    desktop.ask_quit(info)
    t.join(15)
    assert not t.is_alive() and result["rc"] == 0
    assert not desktop.instance_path().exists()


def test_cli_app_subcommand_parses(proj):
    from emokit.cli import build_parser
    args = build_parser().parse_args(["-C", str(proj.root), "app", "--window", "none", "--keep-open"])
    assert args.func.__name__ == "cmd_app" and args.window == "none" and args.keep_open
