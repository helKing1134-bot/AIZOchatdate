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
    """콘솔 없이(pythonw) 돌 때는 출력을 볼 사람이 없으므로 기록 파일로 보낸다.

    다른 프로그램(PeroPix, 설치 도우미)이 출력을 버리도록 하고 띄웠을 때도 마찬가지다. 그대로 두면 기록이
    남지 않고, 한글판이 아닌 Windows 에서는 한글을 쓰다 앱이 꺼진다.
    """
    windowless = Path(sys.executable).stem.lower() == "pythonw"
    if sys.stdout is not None and sys.stderr is not None and not windowless:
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
    if windowless or sys.stdout is None:
        sys.stdout = fh
    if windowless or sys.stderr is None:
        sys.stderr = fh


def _same_dir(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))


def use_own_source():
    """다른 곳에 설치된 예전 emokit 이 이 폴더보다 먼저 읽히면, 이 폴더의 코드로 다시 불러온다.

    예: 옛 판이 관리자 권한 폴더(C:\\Program Files\\Python\\...)에 복사 설치돼 있고, 새 판은 pip 이
    사용자 폴더에 '바로 반영' 방식으로 설치한 경우. 옛 판을 지우지 못하면 `emokit` 은 옛 판에서,
    옛 판에 없는 `emokit.app` 만 새 판에서 읽혀 둘이 섞이고, 앱이 켜지자마자 꺼진다.
    바로잡았으면 새로 불러온 `emokit.app` 모듈을, 그럴 필요가 없으면 None 을 돌려준다.
    """
    import importlib

    import emokit

    own_pkg = Path(__file__).resolve().parent.parent          # 이 앱이 들어 있는 emokit 폴더
    loaded_file = getattr(emokit, "__file__", None)
    if loaded_file and _same_dir(Path(loaded_file).parent, own_pkg):
        return None
    if getattr(sys, "_emokit_source_fixed", False):     # 한 번 바로잡았는데도 그대로면 멈춘다
        raise RuntimeError(f"이 폴더의 emokit 을 불러오지 못했습니다: {own_pkg} (읽힌 곳: {loaded_file})")
    print(f"다른 곳에 설치된 예전 emokit 이 먼저 읽혀서 이 폴더의 코드로 다시 불러옵니다.\n"
          f"  예전 판: {Path(loaded_file).parent if loaded_file else '?'}\n  이 폴더: {own_pkg}", flush=True)
    sys._emokit_source_fixed = True
    sys.path.insert(0, str(own_pkg.parent))
    for name in [m for m in list(sys.modules) if m == "emokit" or m.startswith("emokit.")]:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    return importlib.import_module("emokit.app")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="emokit-app", description="emokit 앱 창을 엽니다.")
    p.add_argument("project", nargs="?", help="열 프로젝트 폴더 (기본: 마지막에 연 프로젝트)")
    p.add_argument("--port", type=int, default=0, help="쓸 포트 (기본: 비어 있는 포트)")
    p.add_argument("--window", choices=["auto", "default", "none"], default=os.environ.get("EMOKIT_WINDOW", "auto"),
                   help="auto = Edge/Chrome 앱 창, default = 기본 브라우저, none = 창을 열지 않음")
    p.add_argument("--keep-open", action="store_true", help="창을 모두 닫아도 끄지 않는다")
    p.add_argument("--new", action="store_true", help="이미 떠 있는 앱이 있어도 새로 띄운다")
    p.add_argument("--make-shortcuts", action="store_true", help="바탕화면과 시작 메뉴에 바로가기를 만들고 끝낸다")
    p.add_argument("--peropix", metavar="폴더", help="이을 PeroPix 폴더. 'PeroPix 연결' 화면으로 연다 (PeroPix 앱의 emokit 버튼이 씀)")
    p.add_argument("--from", dest="peropix_from", default="", metavar="하위폴더", help="그 화면에서 처음에 골라 둘 폴더. 예: gallery/하루")
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_streams()
    fresh = use_own_source()
    if fresh is not None:
        return fresh.main(argv)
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
    link = {"path": args.peropix, "folder": args.peropix_from} if args.peropix else None
    page = "#peropix" if link else ""

    if not args.new and not args.port:
        info = desktop.running_instance()
        if info and info["version"] == __version__:
            if project:
                _post(info, "/api/project/open", {"path": project})
            if link:
                _post(info, "/api/peropix/open", link)
            desktop.open_window(info["url"] + page, args.window)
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
    if link:
        try:
            server.core.open_peropix(**link)
        except ApiError as exc:
            print(exc.message, flush=True)
    server.start()
    desktop.write_instance(server.port, server.token, __version__)
    print(f"emokit {__version__} 앱: {server.url}", flush=True)
    how = desktop.open_window(server.url + page, args.window)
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
