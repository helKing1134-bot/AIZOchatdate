"""검수 화면 서버 검사: 동작, 되돌리기, 접근 제한."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest
from PIL import Image

from conftest import ANGRY, BLANK, LAUGH, SMILE, make_image
from emokit.review.server import ApiError, ReviewApp, ReviewServer


@pytest.fixture
def app(proj):
    make_image(proj.inbox / "a.png", SMILE)
    make_image(proj.inbox / "b.png", LAUGH)
    make_image(proj.inbox / "c.png", ANGRY)
    make_image(proj.inbox / "weak.png", BLANK)
    proj.run("scan"); proj.run("tag")
    return ReviewApp(proj.cfg, proj.state)


def ids(app, *names):
    by = {i["name"]: i["id"] for i in app.snapshot()["items"]}
    return [by[n] for n in names]


def item(app, name):
    return next(i for i in app.snapshot()["items"] if i["name"] == name)


def test_snapshot_lists_items_and_flags_review(app):
    snap = app.snapshot()
    assert snap["project"] == "하루" and len(snap["items"]) == 4
    assert snap["labels"][0] == "무표정" and "웃음" in snap["labels"]
    assert item(app, "weak.png")["needs_review"] is True
    assert item(app, "a.png")["needs_review"] is False
    assert item(app, "a.png")["auto_label"] == "미소"


def test_label_accept_exclude_reset_and_persistence(app, proj):
    app.set_label({"ids": ids(app, "weak.png"), "label": "멍함"})
    assert item(app, "weak.png")["status"] == "confirmed" and item(app, "weak.png")["label"] == "멍함"
    assert "멍함" in app.snapshot()["labels"]                       # 새 표정이 자판에 생긴다
    app.accept({"ids": ids(app, "a.png", "b.png")})
    assert item(app, "b.png")["label"] == "웃음"
    app.exclude({"ids": ids(app, "c.png"), "value": True})
    assert item(app, "c.png")["status"] == "excluded"
    app.exclude({"ids": ids(app, "c.png"), "value": False})
    assert item(app, "c.png")["status"] == "auto"
    app.reset({"ids": ids(app, "a.png")})
    assert item(app, "a.png")["status"] == "auto" and item(app, "a.png")["label"] is None
    # 매 동작이 파일에 저장된다: 화면을 그냥 닫아도 잃지 않는다
    saved = proj.state
    assert saved.items[ids(app, "weak.png")[0]].label == "멍함"
    assert "멍함" in saved.custom_labels


def test_accept_confident_skips_items_needing_review(app):
    changed = app.accept_confident({})
    assert sorted(i["name"] for i in changed["items"]) == ["a.png", "b.png", "c.png"]
    assert item(app, "weak.png")["status"] == "auto"


def test_restore_undoes_an_action(app):
    before = [{k: item(app, "a.png")[k] for k in ("id", "status", "label", "character", "set_name", "axes_manual")}]
    app.set_label({"ids": ids(app, "a.png"), "label": "분노"})
    app.set_axes({"ids": ids(app, "a.png"), "character": "유나", "set_name": "밤"})
    assert item(app, "a.png")["character"] == "유나"
    app.restore({"items": before})
    now = item(app, "a.png")
    assert (now["status"], now["label"], now["character"], now["set_name"]) == ("auto", None, "하루", "기본")


def test_axes_change_survives_rescan(app, proj):
    app.set_axes({"ids": ids(app, "a.png"), "character": "유나", "set_name": "실험복"})
    proj.run("scan")
    moved = proj.by_name("a.png")
    assert (moved.character, moved.set_name, moved.axes_manual) == ("유나", "실험복", True)


def test_resuggest_learns_from_confirmed(app, proj):
    """'멍함'을 여러 장 확정하면, 다시 추천할 때 비슷한 미확정 이미지에 '멍함'이 붙는다."""
    dazed = {"parted_lips": 0.7, "half-closed_eyes": 0.6, "empty_eyes": 0.3}
    for n in range(7):
        make_image(proj.inbox / f"d{n}.png", {k: v - 0.01 * n for k, v in dazed.items()})
    proj.run("scan"); proj.run("tag")
    app = ReviewApp(proj.cfg, proj.state)
    app.set_label({"ids": ids(app, *(f"d{n}.png" for n in range(6))), "label": "멍함"})
    assert item(app, "d6.png")["auto_label"] != "멍함"
    snap = app.resuggest({})
    assert snap["stats"]["examples"] == 6
    assert item(app, "d6.png")["auto_label"] == "멍함"
    assert item(app, "d0.png")["label"] == "멍함"                    # 확정한 것은 건드리지 않는다


def test_bad_requests_are_rejected(app):
    with pytest.raises(ApiError):
        app.set_label({"ids": ids(app, "a.png"), "label": "   "})
    with pytest.raises(ApiError):
        app.accept({"ids": "a"})
    with pytest.raises(ApiError):
        app.post("/api/nope", {})
    assert app.set_label({"ids": ["없는아이디"], "label": "웃음"})["items"] == []


def test_label_names_are_made_file_safe(app):
    app.set_label({"ids": ids(app, "a.png"), "label": "웃음/크게:"})
    assert item(app, "a.png")["label"] == "웃음_크게_"


def test_thumbnails_full_and_face(app, proj):
    iid = ids(app, "a.png")[0]
    thumb = app.thumb_path(iid)
    with Image.open(thumb) as im:
        assert im.format == "WEBP" and max(im.size) <= 360
    assert app.thumb_path(iid, face=True) == thumb                  # 얼굴 위치를 모르면 전체 썸네일
    app.state.items[iid].face = [10, 10, 30, 30]
    face = app.thumb_path(iid, face=True)
    assert face != thumb and face.name.endswith(".face.webp")
    with Image.open(face) as im:
        assert im.size[0] == im.size[1]
    path, ctype = app.full_path(iid)
    assert path.name == "a.png" and ctype == "image/png"
    with pytest.raises(ApiError):
        app.thumb_path("../../etc/passwd")


# ── 실제 HTTP ──
@pytest.fixture
def server(proj):
    make_image(proj.inbox / "a.png", SMILE)
    proj.run("scan"); proj.run("tag")
    srv = ReviewServer(proj.cfg, proj.state)
    srv.start()
    yield srv
    srv.stop()


def http(srv, path, body=None, token=True, host=None, method=None):
    url = f"http://127.0.0.1:{srv.port}{path}"
    headers = {}
    if token:
        headers["X-Emokit-Token"] = srv.token
    if host:
        headers["Host"] = host
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 프록시를 거치지 않는다
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


def test_http_round_trip(server):
    status, ctype, body = http(server, "/")
    assert status == 200 and ctype.startswith("text/html")
    html = body.decode("utf-8")
    assert server.token in html and "__EMOKIT_TOKEN__" not in html
    status, _, body = http(server, "/api/state")
    snap = json.loads(body)
    assert status == 200 and len(snap["items"]) == 1
    iid = snap["items"][0]["id"]
    status, ctype, body = http(server, f"/thumb/{iid}")
    assert status == 200 and ctype == "image/webp" and body[:4] == b"RIFF"
    status, ctype, _ = http(server, f"/full/{iid}")
    assert status == 200 and ctype == "image/png"
    status, _, body = http(server, "/api/label", {"ids": [iid], "label": "윙크"})
    assert status == 200 and json.loads(body)["items"][0]["label"] == "윙크"
    status, _, body = http(server, "/api/label", {"ids": [iid], "label": ""})
    assert status == 400 and "비어" in json.loads(body)["error"]
    assert http(server, "/nope")[0] == 404
    assert not server.app.finished.is_set()
    assert http(server, "/api/finish", {})[0] == 200
    assert server.app.finished.is_set()


def test_http_requires_token_and_local_host(server):
    assert http(server, "/", token=False)[0] == 403
    assert http(server, "/api/state", token=False)[0] == 403
    assert http(server, "/api/label", {"ids": [], "label": "x"}, token=False)[0] == 403
    assert http(server, f"/?t={server.token}", token=False)[0] == 200          # 주소에 붙은 토큰도 인정
    # 다른 사이트가 이름만 바꿔 이 서버를 부르는 경우(DNS 리바인딩)
    assert http(server, "/api/state", host="evil.example:80")[0] == 403
    assert http(server, "/api/label", {"ids": [], "label": "x"}, host="evil.example")[0] == 403
    # 거절한 뒤에도 서버는 정상
    assert http(server, "/api/state")[0] == 200


def test_http_rejects_garbage_bodies(server):
    url = f"http://127.0.0.1:{server.port}/api/label"
    req = urllib.request.Request(url, data=b"{not json", headers={"X-Emokit-Token": server.token})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with pytest.raises(urllib.error.HTTPError) as err:
        opener.open(req, timeout=10)
    assert err.value.code == 400
    status, _, _ = http(server, "/api/label", ["목록은", "안 됨"])
    assert status == 400
