#!/usr/bin/env python3
"""매핑 표(mapping.csv)와 호스팅 폴더가 서로 맞는지 점검한다.

이 파일은 표준 라이브러리만 쓰며, 그대로 복사해 단독 스크립트로도 돌릴 수 있다
(`emokit ci-init` 이 저장소에 넣어 주는 tools/emokit_check.py 가 이 파일의 사본이다).

    python emokit_check.py --mapping out/mapping.csv --hosting assets/20_hosting

점검 항목
  1. 표에 있는 모든 호스팅 파일이 실제로 있는가
  2. 번호와 파일 이름이 겹치지 않는가
  3. 파일 내용이 확장자와 같은 형식의 이미지인가
  4. 호스팅 폴더에 표에 없는 이미지가 섞여 있지 않은가 (--strict 이면 오류, 아니면 경고)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def sniff_format(path: Path) -> str | None:
    """파일 앞부분을 읽어 이미지 형식을 알아낸다."""
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
    except OSError:
        return None
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:2] == b"BM":
        return "bmp"
    return None


def read_mapping(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def check(mapping: Path, hosting: Path, strict: bool = False, max_mb: float = 0.0) -> tuple[list[str], list[str]]:
    """(오류 목록, 경고 목록)"""
    errors: list[str] = []
    warnings: list[str] = []
    if not mapping.is_file():
        return [f"매핑 표가 없습니다: {mapping}"], warnings
    if not hosting.is_dir():
        return [f"호스팅 폴더가 없습니다: {hosting}"], warnings
    rows = read_mapping(mapping)
    if not rows:
        warnings.append("매핑 표가 비어 있습니다.")
    missing_cols = {"code", "hosting_file"} - set(rows[0].keys() if rows else {"code", "hosting_file"})
    if missing_cols:
        return [f"매핑 표에 필요한 열이 없습니다: {', '.join(sorted(missing_cols))}"], warnings

    seen_codes: dict[str, int] = {}
    seen_files: dict[str, int] = {}
    listed: set[str] = set()
    for n, row in enumerate(rows, start=2):  # 1행은 제목
        code, name = row["code"].strip(), row["hosting_file"].strip()
        if not code or not name:
            errors.append(f"{n}행: 번호나 파일 이름이 비어 있습니다.")
            continue
        if code in seen_codes:
            errors.append(f"{n}행: 번호 {code} 가 {seen_codes[code]}행과 겹칩니다.")
        seen_codes[code] = n
        key = name.lower()
        if key in seen_files:
            errors.append(f"{n}행: 파일 {name} 이 {seen_files[key]}행과 겹칩니다.")
        seen_files[key] = n
        listed.add(key)
        if "/" in name or "\\" in name or name in (".", ".."):
            errors.append(f"{n}행: 파일 이름에 경로가 들어 있습니다: {name}")
            continue
        path = hosting / name
        if not path.is_file():
            errors.append(f"{n}행: 호스팅 파일이 없습니다: {name}")
            continue
        actual = sniff_format(path)
        expected = path.suffix.lower().lstrip(".")
        expected = "jpg" if expected == "jpeg" else expected
        if actual is None:
            errors.append(f"{n}행: 이미지 파일이 아닙니다: {name}")
        elif actual != expected:
            errors.append(f"{n}행: 확장자({expected})와 실제 형식({actual})이 다릅니다: {name}")
        if max_mb and path.stat().st_size > max_mb * 1024 * 1024:
            warnings.append(f"{n}행: 파일이 {max_mb:g}MB 보다 큽니다: {name}")

    for path in sorted(hosting.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.name.lower() not in listed:
            msg = f"표에 없는 이미지가 호스팅 폴더에 있습니다: {path.name}"
            (errors if strict else warnings).append(msg)
    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="매핑 표와 호스팅 폴더가 서로 맞는지 점검합니다.")
    parser.add_argument("--mapping", default="out/mapping.csv")
    parser.add_argument("--hosting", default="assets/20_hosting")
    parser.add_argument("--strict", action="store_true", help="표에 없는 이미지가 있으면 오류로 처리")
    parser.add_argument("--max-mb", type=float, default=0.0, help="이 크기(MB)를 넘는 파일을 경고")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    errors, warnings = check(Path(args.mapping), Path(args.hosting), args.strict, args.max_mb)
    for w in warnings:
        print(f"경고: {w}")
    for e in errors:
        print(f"오류: {e}")
    if errors:
        print(f"점검 실패: 오류 {len(errors)}건")
        return 1
    print(f"점검 통과 (경고 {len(warnings)}건)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
