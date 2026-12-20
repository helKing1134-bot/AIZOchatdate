"""예전 판이 남아 있을 때의 설치·실행 (2026-12-13 사용자 PC 에서 난 문제).

옛 0.3.0 이 C:\\Program Files\\Python 의 site-packages 에 복사 설치돼 있고, 새 판은 사용자 폴더에
'바로 반영' 방식으로 설치되면 `emokit` 은 옛 판, `emokit.app` 만 새 판에서 읽혀 앱이 켜지자마자 꺼졌다.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _old_copy(root: Path) -> Path:
    """앱 폴더가 없고 visible_labels 도 없는 옛 판 흉내."""
    pkg = root / "emokit"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('__version__ = "0.3.0"\n', encoding="utf-8")
    (pkg / "classify.py").write_text("def all_labels(*a):\n    return []\n", encoding="utf-8")
    (pkg / "tagger.py").write_text(
        "from pathlib import Path\ndef model_home():\n    return Path(__file__).parent / '_home'\n", encoding="utf-8")
    return root


def test_app_reloads_its_own_source_when_an_old_copy_shadows_it(tmp_path):
    old = _old_copy(tmp_path / "old")
    code = textwrap.dedent(f"""
        import importlib.abc, importlib.util, sys
        from pathlib import Path
        SRC = Path({str(REPO / "emokit")!r})
        OLD = {str(old)!r}

        class Editable(importlib.abc.MetaPathFinder):      # pip 의 '바로 반영' 설치가 넣는 것과 같은 역할
            def find_spec(self, name, path, target=None):
                if name == "emokit.app":
                    return importlib.util.spec_from_file_location(
                        name, SRC / "app" / "__init__.py", submodule_search_locations=[str(SRC / "app")])
                return None

        sys.path = [p for p in sys.path if Path(p or ".").resolve() != SRC.parent]
        sys.path.insert(0, OLD)
        sys.meta_path.insert(0, Editable())               # 이 PC 에 진짜로 설치된 emokit 보다 먼저 찾게 한다
        import emokit
        assert emokit.__file__.startswith(OLD), emokit.__file__
        import emokit.app as app
        try:
            from emokit.classify import visible_labels     # 고치기 전에는 여기서 실패
            raise SystemExit("섞인 상태를 만들지 못함")
        except ImportError:
            pass
        fresh = app.use_own_source()
        assert fresh is not None
        import emokit as again
        assert Path(again.__file__).parent == SRC, again.__file__
        from emokit.classify import visible_labels
        from emokit.app.core import load_recent
        assert fresh.use_own_source() is None             # 두 번째는 할 일이 없음
        print("OK", again.__version__)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp_path),
                         encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})   # 한글판이 아닌 Windows 에서도
    assert out.returncode == 0, out.stdout + out.stderr
    assert "OK" in out.stdout
    assert "예전 emokit" in out.stdout


def test_windowless_run_always_writes_the_log(tmp_path, monkeypatch):
    """PeroPix 버튼처럼 출력을 버리도록 하고 pythonw 로 띄워도, 한글을 쓸 수 있고 app.log 에 남는다."""
    import emokit.app as app
    monkeypatch.setenv("EMOKIT_HOME", str(tmp_path / "home"))
    for name in ("stdout", "stderr"):
        monkeypatch.setattr(sys, name, io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))     # 영어판 Windows
    before = sys.stdout
    app._ensure_streams()
    assert sys.stdout is before                       # 콘솔이 있는 python.exe 는 그대로
    monkeypatch.setattr(sys, "executable", str(tmp_path / "pythonw.exe"))
    app._ensure_streams()
    print("한글 출력")
    sys.stdout.close()
    assert "한글 출력" in (tmp_path / "home" / "app.log").read_text(encoding="utf-8")


def test_app_does_nothing_without_an_old_copy():
    import emokit.app as app
    assert app.use_own_source() is None


# ── 설치 도우미 ──────────────────────────────────────────────────
def _installer(monkeypatch, tmp_path, loaded: Path, system: Path, user: Path):
    spec = importlib.util.spec_from_file_location("emokit_install", REPO / "install.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls: list[list[str]] = []
    answers = iter([loaded, REPO / "emokit"])
    monkeypatch.setattr(mod, "loaded_package", lambda: next(answers))
    monkeypatch.setattr(mod.sysconfig, "get_path", lambda name: str(system))
    monkeypatch.setattr(mod.site, "getusersitepackages", lambda: str(user))

    class Done:
        returncode = 0

    def run(cmd, *a, **k):
        calls.append(list(cmd))
        return Done()

    monkeypatch.setattr(mod.subprocess, "run", run)
    monkeypatch.setattr(mod, "_can_write", lambda folder: True)
    return mod, calls


def _editable_record(site_dir: Path) -> None:
    info = site_dir / "emokit-0.5.1.dist-info"
    info.mkdir(parents=True)
    (info / "direct_url.json").write_text(
        json.dumps({"url": REPO.as_uri(), "dir_info": {"editable": True}}), encoding="utf-8")


def test_installer_removes_old_system_copy_without_touching_user_install(monkeypatch, tmp_path):
    system, user = tmp_path / "system", tmp_path / "user"
    system.mkdir()
    _editable_record(user)
    mod, calls = _installer(monkeypatch, tmp_path, system / "emokit", system, user)
    assert mod.remove_old() is True
    assert calls == [[sys.executable, "-s", "-m", "pip", "uninstall", "-y", "emokit"]]


def test_installer_removes_old_user_copy_when_ours_is_system_wide(monkeypatch, tmp_path):
    system, user = tmp_path / "system", tmp_path / "user"
    user.mkdir()
    _editable_record(system)
    mod, calls = _installer(monkeypatch, tmp_path, user / "emokit", system, user)
    assert mod.remove_old() is True
    assert calls == [[sys.executable, "-m", "pip", "uninstall", "-y", "emokit"]]


def test_installer_leaves_unclear_cases_alone(monkeypatch, tmp_path):
    system, user = tmp_path / "system", tmp_path / "user"
    system.mkdir()
    user.mkdir()                     # 이 폴더를 가리키는 설치 기록이 어디에도 없음
    mod, calls = _installer(monkeypatch, tmp_path, system / "emokit", system, user)
    assert mod.remove_old() is False
    assert calls == []


def test_installer_does_not_try_without_write_permission(monkeypatch, tmp_path):
    system, user = tmp_path / "system", tmp_path / "user"
    system.mkdir()
    _editable_record(user)
    mod, calls = _installer(monkeypatch, tmp_path, system / "emokit", system, user)
    monkeypatch.setattr(mod, "_can_write", lambda folder: False)     # 관리자 권한이 필요한 폴더
    assert mod.remove_old() is False
    assert calls == []


def test_batch_files_are_plain_ascii_with_crlf():
    for name in ("설치.bat", "예전 판 지우기.bat", "emokit 앱 열기.bat"):
        data = (REPO / name).read_bytes()
        data.decode("ascii")                         # 한국어 Windows 의 cmd 가 깨뜨리지 않도록
        assert b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b""), name
