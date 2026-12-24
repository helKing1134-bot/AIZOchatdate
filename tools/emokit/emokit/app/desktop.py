"""PC 쪽 일: 앱 창 띄우기, 폴더 고르기 창, 탐색기로 열기, 바탕화면 바로가기.

Windows 를 기준으로 짰고, 다른 운영체제에서는 할 수 있는 만큼만 한다.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import webbrowser
from pathlib import Path

from ..tagger import model_home

IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008
WINDOW_SIZE = (1380, 900)


class DesktopError(Exception):
    pass


def _no_window() -> dict:
    return {"creationflags": CREATE_NO_WINDOW} if IS_WINDOWS else {}


# ── 탐색기로 열기 ─────────────────────────────────────────────────
def open_path(path: Path) -> None:
    """폴더는 탐색기로, 파일은 연결된 프로그램(엑셀, 메모장 …)으로 연다."""
    if IS_WINDOWS:
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        opener = shutil.which("xdg-open")
        if not opener:
            raise DesktopError("이 PC 에서는 폴더를 열 수 없습니다.")
        subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ── 폴더 고르기 창 ────────────────────────────────────────────────
_PICK_SCRIPT = r'''
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update()
chosen = filedialog.askdirectory(parent=root, initialdir=sys.argv[2] or None, title=sys.argv[3], mustexist=True)
root.destroy()
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    fh.write(chosen or "")
'''


def _python_for_dialog() -> str:
    exe = Path(sys.executable)
    if IS_WINDOWS and exe.name.lower() == "pythonw.exe":
        return str(exe)
    if IS_WINDOWS:
        w = exe.with_name("pythonw.exe")
        if w.is_file():
            return str(w)
    return str(exe)


def pick_folder(initial: str | None = None, title: str = "폴더 고르기") -> str | None:
    """운영체제의 폴더 고르기 창을 띄운다. 고르지 않고 닫으면 None.

    Tk 는 자기를 만든 스레드에서만 돌아야 하므로, 서버와 섞이지 않게 따로 띄운 파이썬에서 연다.
    """
    try:
        import tkinter  # noqa: F401
    except ImportError:
        raise DesktopError("폴더 고르기 창을 쓸 수 없습니다(tkinter 없음). 폴더 경로를 직접 붙여 넣어 주세요.") from None
    fd, out = tempfile.mkstemp(prefix="emokit-pick-", suffix=".txt")
    os.close(fd)
    try:
        start = initial if initial and Path(initial).is_dir() else ""
        proc = subprocess.run(
            [_python_for_dialog(), "-c", _PICK_SCRIPT, out, start, title],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=3600, **_no_window(),
        )
        if proc.returncode != 0:
            raise DesktopError("폴더 고르기 창을 열지 못했습니다. 폴더 경로를 직접 붙여 넣어 주세요.")
        chosen = Path(out).read_text(encoding="utf-8").strip()
    except subprocess.TimeoutExpired:
        return None
    finally:
        Path(out).unlink(missing_ok=True)
    return str(Path(chosen)) if chosen else None


# ── 앱 창 ─────────────────────────────────────────────────────────
def find_browser() -> str | None:
    """앱 창으로 쓸 Edge 나 Chrome. Windows 10/11 에는 Edge 가 늘 있다."""
    env = os.environ.get("EMOKIT_BROWSER_PATH")
    if env and Path(env).is_file():
        return env
    if IS_WINDOWS:
        roots = [os.environ.get(k, "") for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
        rels = [r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"]
        for rel in rels:
            for root in roots:
                if root and (Path(root) / rel).is_file():
                    return str(Path(root) / rel)
        return None
    if sys.platform == "darwin":
        for app in ("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
            if Path(app).is_file():
                return app
        return None
    for name in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def open_window(url: str, mode: str = "auto") -> str:
    """앱 창을 연다. mode: auto = Edge/Chrome 의 앱 창(주소창 없는 창), default = 기본 브라우저, none = 열지 않음.

    돌려주는 값: 'app' | 'browser' | 'none'
    """
    if mode == "none":
        return "none"
    exe = find_browser() if mode == "auto" else None
    if exe:
        profile = model_home() / "app-window"
        profile.mkdir(parents=True, exist_ok=True)
        args = [
            exe, f"--app={url}", f"--user-data-dir={profile}",
            f"--window-size={WINDOW_SIZE[0]},{WINDOW_SIZE[1]}",
            "--no-first-run", "--no-default-browser-check", "--disable-features=Translate",
        ]
        kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                        "close_fds": True}
        if IS_WINDOWS:
            kwargs["creationflags"] = DETACHED_PROCESS
        else:
            kwargs["start_new_session"] = True
        try:
            subprocess.Popen(args, **kwargs)
            return "app"
        except OSError:
            pass
    try:
        webbrowser.open(url)
        return "browser"
    except Exception:
        return "none"


# ── 한 번에 하나만 ────────────────────────────────────────────────
def instance_path() -> Path:
    return model_home() / "app-instance.json"


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    # 회사·학교 PC 의 프록시 설정이 127.0.0.1 요청까지 가로채지 않게
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def running_instance(timeout: float = 1.5) -> dict | None:
    """이미 떠 있는 emokit 앱이 있으면 {port, token, version, url}."""
    path = instance_path()
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        port, token = int(info["port"]), str(info["token"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    url = f"http://127.0.0.1:{port}/api/ping?t={token}"
    try:
        with _no_proxy_opener().open(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not data.get("ok"):
        return None
    return {"port": port, "token": token, "version": data.get("version", ""),
            "url": f"http://127.0.0.1:{port}/?t={token}"}


def ask_quit(info: dict, timeout: float = 3.0) -> None:
    """떠 있는 앱(옛 판)에 꺼 달라고 한다."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{info['port']}/api/quit", data=b"{}", method="POST",
        headers={"X-Emokit-Token": info["token"], "Content-Type": "application/json"},
    )
    try:
        _no_proxy_opener().open(req, timeout=timeout).close()
    except Exception:
        pass


def write_instance(port: int, token: str, version: str) -> None:
    path = instance_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": os.getpid(), "port": port, "token": token, "version": version}), encoding="utf-8")


def clear_instance(port: int) -> None:
    path = instance_path()
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        if int(info.get("port", -1)) == port and int(info.get("pid", -1)) == os.getpid():
            path.unlink()
    except (OSError, ValueError, TypeError):
        pass


# ── 바로가기 ──────────────────────────────────────────────────────
def icon_path() -> Path:
    return Path(__file__).with_name("emokit.ico")


def gui_python() -> str:
    """콘솔 창 없이 도는 파이썬(pythonw.exe)."""
    exe = Path(sys.executable)
    if IS_WINDOWS and exe.name.lower() != "pythonw.exe":
        w = exe.with_name("pythonw.exe")
        if w.is_file():
            return str(w)
    return str(exe)


_SHORTCUT_PS = r'''
$ErrorActionPreference = 'Stop'
$ws = New-Object -ComObject WScript.Shell
$made = @()
foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {
  if (-not $dir) { continue }
  $path = Join-Path $dir 'emokit.lnk'
  $lnk = $ws.CreateShortcut($path)
  $lnk.TargetPath = $env:EMOKIT_TARGET
  $lnk.Arguments = '-m emokit.app'
  $lnk.WorkingDirectory = $env:USERPROFILE
  $lnk.IconLocation = $env:EMOKIT_ICON + ',0'
  $lnk.Description = $env:EMOKIT_DESC
  $lnk.Save()
  $made += $path
}
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$made -join "`n"
'''


def make_shortcuts() -> list[str]:
    """바탕화면과 시작 메뉴에 'emokit' 바로가기를 만든다(Windows). 만든 파일 경로 목록."""
    if not IS_WINDOWS:
        raise DesktopError("바로가기 만들기는 Windows 에서만 됩니다.")
    encoded = base64.b64encode(_SHORTCUT_PS.encode("utf-16-le")).decode("ascii")
    env = dict(os.environ, EMOKIT_TARGET=gui_python(), EMOKIT_ICON=str(icon_path()),
               EMOKIT_DESC="emokit 표정 이미지 정리기")
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
            capture_output=True, env=env, timeout=60, **_no_window(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DesktopError(f"바로가기를 만들지 못했습니다: {exc}") from None
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip() or proc.stderr.decode("cp949", errors="replace")
        raise DesktopError(f"바로가기를 만들지 못했습니다: {err[:400]}")
    return [line.strip() for line in out.splitlines() if line.strip()]
