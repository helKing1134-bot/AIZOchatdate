"""emokit 앱: 명령 창 없이 창 하나에서 모든 기능을 쓰는 화면.

실행:  바탕화면의 emokit 바로가기, 또는  pythonw -m emokit.app,  또는  emokit app
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _ensure_streams() -> None:
    """콘솔 없이(pythonw) 돌 때는 출력이 갈 곳이 없으므로 기록 파일로 보낸다."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    from ..tagger import model_home
    path = model_home() / "app.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > 1_000_000:
            path.replace(path.with_name("app.old.log"))
        fh = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        fh = open(os.devnull, "w", encoding="utf-8")
    fh.write(f"\n── {time.strftime('%Y-%m-%d %H:%M:%S')} 시작 ──\n")
    if sys.stdout is None:
        sys.stdout = fh
    if sys.stderr is None:
        sys.stderr = fh


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="emokit-app", description="emokit 앱 창을 엽니다.")
    p.add_argument("project", nargs="?", help="열 프로젝트 폴더 (기본: 마지막에 연 프로젝트)")
    p.add_argument("--port", type=int, default=0, help="쓸 포트 (기본: 비어 있는 포트)")
    p.add_argument("--window", choices=["auto", "default", "none"], default=os.environ.get("EMOKIT_WINDOW", "auto"),
                   help="auto = Edge/Chrome 앱 창, default = 기본 브라우저, none = 창을 열지 않음")
    p.add_argument("--keep-open", action="store_true", help="창을 모두 닫아도 끄지 않는다")
    p.add_argument("--new", action="store_true", help="이미 떠 있는 앱이 있어도 새로 띄운다")
    p.add_argument("--make-shortcuts", action="store_true", help="바탕화면과 시작 메뉴에 바로가기를 만들고 끝낸다")
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_streams()
    from .. import __version__
    from ..review.server import ApiError
    from . import desktop
    from .core import load_recent
    from .server import AppServer

    args = build_parser().parse_args(argv)

    if args.make_shortcuts:
        try:
            made = desktop.make_shortcuts()
        except desktop.DesktopError as exc:
            print(exc, flush=True)
            return 1
        for path in made:
            print(f"바로가기를 만들었습니다: {path}", flush=True)
        return 0

    project = str(Path(args.project).resolve()) if args.project else None

    if not args.new and not args.port:
        info = desktop.running_instance()
        if info and info["version"] == __version__:
            if project:
                _post(info, "/api/project/open", {"path": project})
            desktop.open_window(info["url"], args.window)
            print(f"이미 떠 있는 emokit 창을 엽니다: {info['url']}", flush=True)
            return 0
        if info:   # 옛 판이 떠 있음: 끄고 새로 띄운다
            desktop.ask_quit(info)
            for _ in range(25):
                if desktop.running_instance(timeout=0.3) is None:
                    break
                time.sleep(0.2)

    server = AppServer(port=args.port)
    candidates = [project] if project else [r["path"] for r in load_recent()[:1]]
    for path in candidates:
        if path:
            try:
                server.core.open_project(path)
            except ApiError as exc:
                print(f"프로젝트를 열지 못했습니다: {exc.message}", flush=True)
    server.start()
    desktop.write_instance(server.port, server.token, __version__)
    print(f"emokit {__version__} 앱: {server.url}", flush=True)
    how = desktop.open_window(server.url, args.window)
    if how == "none" and args.window != "none":
        print("창을 열지 못했습니다. 위 주소를 브라우저에 붙여 넣으세요.", flush=True)
    try:
        server.watch(idle_shutdown=not args.keep_open)
    except KeyboardInterrupt:
        print("\n끝냅니다.", flush=True)
    finally:
        server.stop()
        desktop.clear_instance(server.port)
    return 0


def _post(info: dict, path: str, body: dict) -> None:
    import json
    import urllib.request
    from .desktop import _no_proxy_opener
    req = urllib.request.Request(
        f"http://127.0.0.1:{info['port']}{path}", data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"X-Emokit-Token": info["token"], "Content-Type": "application/json"},
    )
    try:
        _no_proxy_opener().open(req, timeout=5).close()
    except Exception:
        pass
