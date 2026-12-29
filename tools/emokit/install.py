"""emokit 설치 도우미.

'설치.bat' 을 더블클릭하면 이 파일이 실행됩니다.
1. 이 폴더의 emokit 을 설치합니다 (고친 코드가 바로 반영되는 방식).
   다른 곳에 예전 판이 남아 먼저 읽히면 알려 주고, 지울 수 있으면 지웁니다.
2. 바탕화면과 시작 메뉴에 emokit 바로가기를 만듭니다.
3. emokit 앱 창을 엽니다.

`install.py --remove-old` 는 예전 판 지우기만 합니다('예전 판 지우기.bat' 이 관리자 권한으로 부름).
"""

from __future__ import annotations

import json
import os
import site
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def say(text: str = "") -> None:
    print(text, flush=True)


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return False


def loaded_package() -> Path | None:
    """새 파이썬이 'import emokit' 할 때 실제로 읽는 폴더."""
    code = "import emokit, os; print(os.path.dirname(os.path.abspath(emokit.__file__)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path.home()))
    line = out.stdout.strip().splitlines()[-1:] if out.returncode == 0 else []
    return Path(line[0]) if line else None


def _editable_here(site_dir: Path) -> bool:
    """site_dir 에 이 폴더를 가리키는 '바로 반영' 설치 기록이 있나."""
    for info in site_dir.glob("emokit-*.dist-info"):
        try:
            data = json.loads((info / "direct_url.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        url = str(data.get("url", ""))
        if data.get("dir_info", {}).get("editable") and url.startswith("file:"):
            from urllib.parse import unquote, urlparse
            path = unquote(urlparse(url).path)
            if os.name == "nt" and path.startswith("/"):
                path = path[1:]
            if _same(Path(path), HERE):
                return True
    return False


def _can_write(folder: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def remove_old() -> bool:
    """이 폴더 대신 먼저 읽히는 예전 emokit 을 지운다. 지웠거나 지울 것이 없으면 True."""
    loaded = loaded_package()
    if loaded is None or _same(loaded, HERE / "emokit"):
        say("  지울 예전 판이 없습니다. 이 폴더의 emokit 이 읽힙니다.")
        return True
    old_site = loaded.parent
    system_site = Path(sysconfig.get_path("purelib"))
    user_site = Path(site.getusersitepackages())
    say(f"  다른 곳에 예전 emokit 이 남아 먼저 읽힙니다: {loaded}")
    if _same(old_site, system_site) and _editable_here(user_site):
        cmd = [sys.executable, "-s", "-m", "pip", "uninstall", "-y", "emokit"]      # -s: 사용자 폴더 판은 건드리지 않음
    elif _same(old_site, user_site) and _editable_here(system_site):
        cmd = [sys.executable, "-m", "pip", "uninstall", "-y", "emokit"]            # 사용자 폴더 판이 먼저 잡힘
    else:
        say("  어느 설치를 지워야 할지 확실하지 않아 그대로 둡니다. 위 폴더를 Claude 에게 알려 주세요.")
        return False
    if not _can_write(old_site):
        say("  이 폴더는 관리자 권한이 있어야 고칠 수 있습니다.")
        return False
    say("  예전 판을 지웁니다.")
    if subprocess.run(cmd).returncode != 0:
        return False
    after = loaded_package()
    if after is not None and _same(after, HERE / "emokit"):
        say("  예전 판을 지웠습니다.")
        return True
    say(f"  지운 뒤에도 다른 곳이 먼저 읽힙니다: {after}")
    return False


def main() -> int:
    if "--remove-old" in sys.argv[1:]:
        say("예전에 설치한 emokit 을 찾아 지웁니다.")
        return 0 if remove_old() else 1
    say("emokit 설치를 시작합니다.")
    say(f"  파이썬: {sys.executable}  ({sys.version.split()[0]})")
    say(f"  설치할 폴더: {HERE}")
    if sys.version_info < (3, 10):
        say("Python 3.10 이상이 필요합니다. python.org 에서 새 Python 을 설치한 뒤 다시 실행하세요.")
        return 1

    say("")
    say("1/3 프로그램 설치 (처음이면 몇 분 걸릴 수 있습니다)")
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-e", f"{HERE}[tagger]"]
    if subprocess.run(cmd).returncode != 0:
        say("")
        say("설치에 실패했습니다. 위의 오류 내용을 복사해 Claude 에게 보여 주세요.")
        return 1
    loaded = loaded_package()
    if loaded is not None and not _same(loaded, HERE / "emokit"):
        say("")
        if not remove_old():
            say("  예전 판을 지우지 못했습니다(대개 관리자 권한이 필요한 폴더라서입니다).")
            say("  앱은 그래도 이 폴더의 코드로 열립니다. 명령 창의 'emokit' 명령은 예전 판으로 돌 수 있습니다.")
            say("  완전히 지우려면 이 폴더의 '예전 판 지우기.bat' 을 더블클릭하세요(관리자 확인 창이 뜹니다).")

    say("")
    say("2/3 바탕화면과 시작 메뉴에 바로가기 만들기")
    if subprocess.run([sys.executable, "-m", "emokit.app", "--make-shortcuts"]).returncode != 0:
        say("  바로가기를 만들지 못했습니다. 대신 이 폴더의 'emokit 앱 열기.bat' 을 쓰세요.")

    say("")
    say("3/3 emokit 앱을 엽니다")
    gui = Path(sys.executable).with_name("pythonw.exe")
    exe = str(gui) if gui.is_file() else sys.executable
    kwargs: dict = {"cwd": str(Path.home()), "close_fds": True,
                    "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008  # DETACHED_PROCESS: 이 창을 닫아도 앱은 계속 뜬다
    subprocess.Popen([exe, "-m", "emokit.app"], **kwargs)
    say("")
    say("설치를 마쳤습니다. 앞으로는 바탕화면의 emokit 아이콘으로 여세요.")
    say("이 폴더(설치한 폴더)는 지우지 마세요. 프로그램이 여기 있는 코드를 그대로 씁니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
