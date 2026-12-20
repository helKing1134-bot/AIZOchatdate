"""emokit 설치 도우미.

'설치.bat' 을 더블클릭하면 이 파일이 실행됩니다.
1. 이 폴더의 emokit 을 설치합니다 (고친 코드가 바로 반영되는 방식).
2. 바탕화면과 시작 메뉴에 emokit 바로가기를 만듭니다.
3. emokit 앱 창을 엽니다.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def say(text: str = "") -> None:
    print(text, flush=True)


def main() -> int:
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
