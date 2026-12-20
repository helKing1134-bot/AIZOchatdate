"""PeroPix 연결 검사: 파일 이름 읽기, 그림 가져오기, 슬롯 세트 만들기, 앱 화면과 실행기."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import ANGRY, BLANK, SMILE, make_image
from emokit import peropix
from emokit.app import main as app_main
from emokit.app.core import AppCore, load_peropix
from emokit.evaluate import truth_from_name
from emokit.review.server import ApiError


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """이은 폴더 기록이 사용자의 진짜 폴더에 쓰이지 않게."""
    monkeypatch.setenv("EMOKIT_HOME", str(tmp_path / "emokit-home"))


@pytest.fixture
def pero(tmp_path) -> Path:
    root = tmp_path / "PeroPix"
    (root / "presets").mkdir(parents=True)
    for name in ("backend.py", "index.html"):
        (root / name).write_text("", encoding="utf-8")
    make_image(root / "gallery" / "20261221_034304_001_미소_0000001.png", SMILE)
    make_image(root / "gallery" / "20261221_034305_002_분노_0000001.png", ANGRY)
    make_image(root / "gallery" / "20261221_034306_003_테스트_0000001.png", BLANK)
    make_image(root / "gallery" / "20261221_034307_004_0000001.png", BLANK)
    make_image(root / "outputs" / "선동가" / "001_미소_0000001.png", SMILE)
    return root


@pytest.fixture
def core(proj, pero):
    c = AppCore(opener=lambda p: None, picker=lambda initial: None, shortcut_maker=list)
    c.open_project(str(proj.root))
    c.open_peropix(str(pero))
    return c


def take(core: AppCore, **params) -> dict:
    core.start_job({"kind": "peropix", "params": {"folder": "gallery", **params}})
    view = core.jobs.wait(30).view(0)
    assert not view["running"]
    return view


def snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


# ── 파일 이름 ─────────────────────────────────────────────────────
@pytest.mark.parametrize("stem, want", [
    ("001_웃음_0000001", (1, "웃음")),
    ("012_0000003", (12, "")),
    ("웃음_0000001", (None, "웃음")),                       # '슬롯 번호 제외' 를 켠 이름
    ("0000001", (None, "")),
    ("20261221_034304_001_웃음_0000001", (1, "웃음")),       # 갤러리에 담은 이름
    ("20261221_034304_004_0000001", (4, "")),
    ("001_고개_숙임_0000001", (1, "고개_숙임")),
    ("웃음", None), ("웃음_2", None), ("001_웃음_0000001_2", None), ("001_웃음_0000001 - 복사본", None),
])
def test_slot_of(stem, want):
    assert peropix.slot_of(stem) == want


def test_truth_from_peropix_names():
    labels = {"웃음", "스킨십", "스킨십2", "분노 (강)"}
    assert truth_from_name("20261221_034304_001_웃음_0000001", labels) == "웃음"
    assert truth_from_name("001_스킨십2_0000007", labels) == "스킨십2"      # 숫자가 붙은 별개의 표정
    assert truth_from_name("001_분노_강_0000001", labels) == "분노 (강)"    # PeroPix 가 파일 이름에 넣으며 바꾼 모양
    assert truth_from_name("001_스킨십3_0000001", labels) is None          # 없는 이름을 비슷한 표정으로 넘겨짚지 않는다
    assert truth_from_name("001_테스트_0000001", labels) is None
    assert truth_from_name("001_0000001", labels) is None
    assert truth_from_name("웃음_2", labels) == "웃음"                     # 전부터 되던 이름


# ── 폴더 ──────────────────────────────────────────────────────────
def test_folders_and_slots(pero):
    assert peropix.find_root(pero / "gallery") == pero.resolve()
    assert peropix.find_root(pero.parent) is None
    assert [(f["path"], f["title"], f["images"]) for f in peropix.folders(pero)] == [
        ("gallery", "갤러리", 4), ("outputs/선동가", "출력 / 선동가", 1)]
    assert [(s.number, s.name, len(s.files)) for s in peropix.slots(pero / "gallery")] == [
        (1, "미소", 1), (2, "분노", 1), (3, "테스트", 1), (4, "", 1)]


def test_only_peropix_image_folders_can_be_read(core, pero):
    for folder in ("", "..", "gallery/..", "presets", "../하루", str(pero.parent), "gallery/없는폴더"):
        with pytest.raises(ApiError):
            core.start_job({"kind": "peropix", "params": {"folder": folder}})
    with pytest.raises(ApiError) as e:
        core.open_peropix(str(pero.parent))
    assert e.value.status == 404 and load_peropix()["path"] == str(pero.resolve())


# ── 가져오기 ──────────────────────────────────────────────────────
def test_screen_matches_slot_names_to_labels(core):
    view = core.peropix()
    assert view["connected"] and view["folder"] == "gallery"
    assert [(f["path"], f["images"]) for f in view["folders"]] == [("gallery", 4), ("outputs/선동가", 1)]
    assert view["levels"] == ["캐릭터", "세트"] and view["default"] == {"character": "하루", "set": "기본"}
    assert [(s["name"], s["label"], s["new"]) for s in view["slots"]] == [("미소", "미소", 1), ("분노", "분노", 1), ("테스트", "", 1), ("", "", 1)]
    assert core.peropix("outputs/선동가")["folder"] == "outputs/선동가"
    assert core.peropix("../밖")["folder"] == "gallery"           # 목록에 없는 폴더는 무시


def test_take_confirms_labelled_slots_and_keeps_originals(core, proj, pero):
    before = snapshot(pero)
    view = take(core, labels={"1/미소": "미소", "2/분노": "분노", "3/테스트": "새표정"}, set="교복")
    assert view["ok"], view["lines"]
    assert {k: view["result"][k] for k in ("added", "same", "confirmed", "waiting")} == {"added": 4, "same": 0, "confirmed": 3, "waiting": 1}
    by = {Path(i.sources[0]).name: i for i in proj.state.live()}
    assert {n[16:19]: (i.status, i.label) for n, i in by.items()} == {
        "001": ("confirmed", "미소"), "002": ("confirmed", "분노"), "003": ("confirmed", "새표정"),
        "004": ("new", None)}                                      # 시험용 판별기는 그림 옆의 태그 파일이 있어야 추천한다
    assert {(i.character, i.set_name) for i in by.values()} == {("하루", "교복")}
    assert "새표정" in proj.state.custom_labels
    assert snapshot(pero) == before                                # PeroPix 폴더는 읽기만 한다
    assert [s["new"] for s in core.peropix()["slots"]] == [0, 0, 0, 0]

    # 이름을 바꾼 그림은 이미 있는 그림, 크기만 같은 다른 그림은 새 그림으로 센다
    first = next((pero / "gallery").glob("*_001_미소_*.png"))
    first.rename(first.with_name("001_미소_0000009.png"))
    other = next((pero / "gallery").glob("*_002_분노_*.png"))
    data = bytearray(other.read_bytes())
    data[-5] ^= 1
    other.with_name("002_분노_0000002.png").write_bytes(data)
    assert {s["name"]: s["new"] for s in core.peropix()["slots"]} == {"미소": 0, "분노": 1, "테스트": 0, "": 0}


def test_take_again_changes_nothing_a_person_decided(core, proj):
    take(core, labels={"1/미소": "미소"})
    state = proj.state
    items = {Path(i.sources[0]).name[16:19]: i for i in state.live()}
    items["002"].status = "excluded"
    items["001"].label = "분노"                                    # 검수에서 고쳤다
    state.save()
    core.session.reload()
    view = take(core, labels={"1/미소": "미소", "2/분노": "분노", "4/": "미소"})
    assert view["result"]["added"] == 0 and view["result"]["same"] == 4 and view["result"]["confirmed"] == 1
    items = {Path(i.sources[0]).name[16:19]: i for i in proj.state.live()}
    assert (items["001"].label, items["002"].status, items["004"].label) == ("분노", "excluded", "미소")
    assert len(proj.state.items) == 4


def test_skipped_slots_and_name_clash(core, proj, pero):
    view = take(core, skip=["3/테스트", "4/"])
    assert view["result"]["added"] == 2 and len(proj.state.live()) == 2
    make_image(proj.inbox / "001_미소_0000001.png", SMILE)          # 이름은 같고 내용은 다른 그림이 이미 있다
    old = (proj.inbox / "001_미소_0000001.png").read_bytes()
    view = take(core, folder="outputs/선동가", labels={"1/미소": "미소"})
    assert view["result"]["added"] == 1 and view["result"]["confirmed"] == 1
    assert (proj.inbox / "001_미소_0000001.png").read_bytes() == old
    assert proj.by_name("001_미소_0000001_2.png").label == "미소"


def test_set_only_levels(core, proj):
    proj.set_config('inbox_levels = ["character", "set"]', 'inbox_levels = ["set"]')
    core.session.reload()
    take(core, character="무시됨", set="교복")
    assert {(i.character, i.set_name) for i in proj.state.live()} == {("하루", "교복")}


def test_cli_takes_by_slot_name(proj, pero):
    assert proj.run("peropix", str(pero / "gallery"), "--set", "교복") == 0
    assert sorted(i.label for i in proj.state.live() if i.status == "confirmed") == ["미소", "분노"]
    assert proj.run("peropix", str(pero / "없는폴더")) == 1


# ── 슬롯 세트 ─────────────────────────────────────────────────────
def test_slot_set_round_trip(core, proj, pero):
    made = core.make_slot_set()
    path = pero / "presets" / "emokit 하루.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    names = [s["name"] for s in data["slots"]]
    assert made == {"name": "emokit 하루", "added": len(names), "slots": len(names)} and names == core.peropix()["labels"]
    assert set(data) == {"name", "prefix", "slots"} and {tuple(sorted(s)) for s in data["slots"]} == {("content", "locked", "name")}
    assert {s["name"]: s["content"] for s in data["slots"]}["분노"] == "angry"
    for name in names:       # 이 슬롯으로 만든 그림은 파일 이름만으로 표정이 정해진다
        assert truth_from_name(f"001_{peropix.saved_name(name)}_0000001", set(names)) == name

    data["slots"] = [{"name": "분노", "content": "내가 적은 태그", "locked": True}, {"name": "배경", "content": "", "locked": False}]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert core.make_slot_set()["added"] == len(names) - 1
    slots = json.loads(path.read_text(encoding="utf-8"))["slots"]
    assert slots[0] == {"name": "분노", "content": "내가 적은 태그", "locked": True} and slots[1]["name"] == "배경"
    assert core.make_slot_set()["added"] == 0


# ── 실행기 ────────────────────────────────────────────────────────
def test_launcher_opens_the_link_screen(proj, pero, monkeypatch):
    from emokit.app import desktop, server
    opened: list[str] = []
    monkeypatch.setattr(desktop, "open_window", lambda url, mode="auto": opened.append(url) or "app")
    monkeypatch.setattr(server.AppServer, "watch", lambda self, idle_shutdown=True: self.core.ready())
    assert app_main([str(proj.root), "--new", "--peropix", str(pero), "--from", "outputs/선동가"]) == 0
    assert opened[0].endswith("#peropix") and load_peropix() == {"path": str(pero.resolve()), "folder": "outputs/선동가"}
    core = AppCore()
    core.open_project(str(proj.root))
    assert core.peropix()["folder"] == "outputs/선동가"            # PeroPix 에서 보던 폴더가 골라져 있다
