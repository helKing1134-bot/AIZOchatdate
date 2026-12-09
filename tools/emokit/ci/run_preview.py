#!/usr/bin/env python3
"""GitHub 자동 실행용: 저장소의 이미지 폴더를 임시 프로젝트로 복사해 판별하고, 결과 표와 모아 보기 그림을 만든다.

저장소의 파일은 읽기만 한다. 아무것도 고치거나 옮기지 않는다.

    python tools/emokit/ci/run_preview.py \
        --source "chatbot/franken/asset/장래분기/선동가" \
        --config tools/emokit/ci/creature.toml --out preview_out
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", required=True, help="이미지 폴더 (여러 번 줄 수 있음). 폴더 이름이 세트 이름이 된다")
    parser.add_argument("--config", required=True, help="emokit 설정 파일")
    parser.add_argument("--out", required=True, help="결과 폴더")
    parser.add_argument("--adopt-names", action="store_true", help="이름이 붙은 파일을 그 이름으로 확정한 뒤 나머지를 추천")
    args = parser.parse_args(argv)

    from emokit import __version__
    from emokit.cli import main as emokit_main

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="emokit-ci-"))
    project = work / "project"
    started = time.time()

    if emokit_main(["init", str(project)]) != 0:
        return 1
    shutil.copyfile(args.config, project / "emokit.toml")
    inbox = project / "assets" / "00_inbox"
    copied = 0
    for source in args.source:
        src = Path(source)
        if not src.is_dir():
            print(f"폴더가 없습니다: {src}")
            return 1
        shutil.copytree(src, inbox / src.name)
        copied += sum(1 for p in src.rglob("*") if p.is_file())

    command = ["-C", str(project), "preview", "--out", str(out)]
    if args.adopt_names:
        command.append("--adopt-names")
    code = emokit_main(command)
    if code != 0:
        return code

    try:
        import onnxruntime
        ort_version = onnxruntime.__version__
    except ImportError:
        ort_version = "없음"
    elapsed = time.time() - started
    preview = (out / "preview.md").read_text(encoding="utf-8")
    env_lines = [
        "## 실행 환경",
        "",
        f"- 운영체제: {platform.platform()}",
        f"- Python {platform.python_version()}, onnxruntime {ort_version}, emokit {__version__}",
        f"- 대상 폴더: {', '.join(args.source)} (파일 {copied}개)",
        f"- 걸린 시간: {elapsed:.0f}초 (모델 내려받기 포함)",
        "",
    ]
    (out / "comment.md").write_text(preview.rstrip() + "\n\n" + "\n".join(env_lines), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
