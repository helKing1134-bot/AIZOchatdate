"""호스팅 주소 만들기(GitHub)와 링크 점검."""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from .config import Config

PLACEHOLDER_BASE = "https://여기에-호스팅-주소"


@dataclass
class GitInfo:
    root: Path
    user: str = ""
    repo: str = ""
    branch: str = ""


_GITHUB_URL = re.compile(r"github\.com[:/]+([^/\s]+)/([^/\s]+?)(?:\.git)?/?$")


def _origin_url(config_file: Path) -> str:
    """.git/config 에서 [remote "origin"] 의 url 값을 찾는다."""
    in_origin = False
    try:
        lines = config_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for raw in lines:
        line = raw.strip()
        if line.startswith("["):
            in_origin = re.fullmatch(r'\[\s*remote\s+"origin"\s*\]', line) is not None
        elif in_origin:
            key, sep, value = line.partition("=")
            if sep and key.strip().lower() == "url":
                return value.strip()
    return ""


def detect_git(start: Path) -> GitInfo | None:
    """start 가 속한 git 저장소의 origin 주소와 현재 브랜치를 읽는다(git 명령 없이 파일만 읽음)."""
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        git_dir = candidate / ".git"
        if git_dir.is_dir():
            info = GitInfo(root=candidate)
            cfg_file = git_dir / "config"
            if cfg_file.is_file():
                m = _GITHUB_URL.search(_origin_url(cfg_file))
                if m:
                    info.user, info.repo = m.group(1), m.group(2)
            head = git_dir / "HEAD"
            if head.is_file():
                text = head.read_text(encoding="utf-8", errors="replace").strip()
                if text.startswith("ref: refs/heads/"):
                    info.branch = text[len("ref: refs/heads/"):]
            return info
    return None


@dataclass
class BaseUrl:
    url: str
    resolved: bool           # 실제 주소를 만들 수 있었는가
    notes: list[str]


def resolve_base_url(cfg: Config) -> BaseUrl:
    """호스팅 폴더에 대응하는 공개 주소(끝에 / 없음)."""
    notes: list[str] = []
    if cfg.base_url:
        return BaseUrl(cfg.base_url, True, notes)
    git = detect_git(cfg.root)
    user = cfg.hosting_user or (git.user if git else "")
    repo = cfg.hosting_repo or (git.repo if git else "")
    branch = cfg.hosting_branch or (git.branch if git else "") or "main"
    if cfg.hosting_dir:
        rel = cfg.hosting_dir
    elif git:
        try:
            rel = cfg.hosting_path.resolve().relative_to(git.root).as_posix()
        except ValueError:
            rel = cfg.hosting
    else:
        rel = cfg.hosting
    if not user or not repo:
        notes.append(
            "GitHub 사용자/저장소를 알 수 없어 주소를 임시 값으로 채웠습니다. "
            "emokit.toml 의 [hosting] user, repo 를 적거나, 프로젝트를 저장소 폴더 안에 두세요."
        )
        return BaseUrl(PLACEHOLDER_BASE, False, notes)
    if any(ord(ch) > 127 or ch == " " for ch in rel):
        notes.append(f"호스팅 폴더 경로에 한글이나 공백이 있어 주소가 길어집니다: {rel}")
    path = quote(rel.strip("/"), safe="/")
    if cfg.hosting_cdn == "raw":
        url = f"https://raw.githubusercontent.com/{user}/{repo}/{branch}"
    elif cfg.hosting_cdn == "pages":
        url = f"https://{user}.github.io" if repo.lower() == f"{user}.github.io".lower() else f"https://{user}.github.io/{repo}"
        notes.append("pages 주소는 GitHub Pages 가 저장소 최상위 폴더를 배포한다고 가정합니다.")
    else:
        url = f"https://cdn.jsdelivr.net/gh/{user}/{repo}@{branch}"
    if path:
        url = f"{url}/{path}"
    return BaseUrl(url, True, notes)


def check_url(url: str, timeout: float = 15.0) -> tuple[bool, str]:
    """(성공 여부, 설명)"""
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": "emokit"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                if 200 <= resp.status < 300:
                    if ctype and not ctype.startswith(("image/", "application/octet-stream")):
                        return False, f"이미지가 아님 ({ctype})"
                    return True, str(resp.status)
                return False, str(resp.status)
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in (403, 405, 501):
                continue
            return False, str(exc.code)
        except (urllib.error.URLError, OSError) as exc:
            return False, str(getattr(exc, "reason", exc))
    return False, "응답 없음"


def verify_urls(urls: list[str], workers: int = 8) -> list[tuple[str, bool, str]]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_url, urls))
    return [(u, ok, msg) for u, (ok, msg) in zip(urls, results)]
