"""앱에서 오래 걸리는 일(스캔, 판별, 정리 …)을 뒤에서 돌리고, 기록과 진행률을 화면에 넘긴다.

한 번에 한 작업만 돈다. 작업이 도는 동안 검수 화면의 변경은 막는다
(두 쪽이 같은 상태 파일을 동시에 쓰면 한쪽 내용이 사라질 수 있기 때문).
"""

from __future__ import annotations

import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from .. import cli
from ..codes import CodeError
from ..config import ConfigError
from ..tagger import TaggerError

MAX_LINES = 5000
_DOWNLOAD = re.compile(r"^\s*(\S+): (\d+)% \(")


class Busy(Exception):
    """다른 작업이 이미 돌고 있다."""


@dataclass
class Job:
    id: int
    kind: str
    title: str
    lines: list[str] = field(default_factory=list)
    dropped: int = 0                      # MAX_LINES 를 넘어 앞에서 버린 줄 수
    running: bool = True
    ok: bool | None = None
    stopped: bool = False
    stoppable: bool = False               # 중간에 멈출 수 있는 작업인가 (판별)
    result: dict[str, Any] = field(default_factory=dict)
    progress: dict[str, Any] | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── 작업 안에서 쓰는 것 ──
    def log(self, text: str) -> None:
        with self._lock:
            for line in str(text).splitlines() or [""]:
                self.lines.append(line)
                m = _DOWNLOAD.match(line)
                if m:
                    self.progress = {"label": f"{m.group(1)} 내려받는 중", "done": int(m.group(2)), "total": 100}
            if len(self.lines) > MAX_LINES:
                cut = len(self.lines) - MAX_LINES
                del self.lines[:cut]
                self.dropped += cut

    def set_progress(self, label: str, done: int, total: int) -> None:
        with self._lock:
            self.progress = {"label": label, "done": int(done), "total": int(total)}

    def progress_cb(self, label: str) -> Callable[[int, int], None]:
        return lambda done, total: self.set_progress(label, done, total)

    def should_stop(self) -> bool:
        return self._stop.is_set()

    # ── 화면으로 ──
    def view(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            start = max(0, since - self.dropped)
            return {
                "id": self.id, "kind": self.kind, "title": self.title,
                "running": self.running, "ok": self.ok, "stopped": self.stopped, "stoppable": self.stoppable,
                "lines": self.lines[start:], "next": self.dropped + len(self.lines),
                "progress": self.progress, "result": self.result if not self.running else {},
                "started": self.started, "ended": self.ended,
            }


class JobRunner:
    def __init__(self, rewrite: Callable[[str], str] | None = None) -> None:
        self.rewrite = rewrite                 # 작업 기록 한 줄을 화면용으로 고치는 함수 (명령 이름 → 단추 이름)
        self._lock = threading.Lock()
        self._next_id = 1
        self.current: Job | None = None
        self.history: list[Job] = []

    @property
    def busy(self) -> bool:
        job = self.current
        return job is not None and job.running

    def start(self, kind: str, title: str, fn: Callable[[Job], dict[str, Any] | None],
              on_done: Callable[[Job], None] | None = None, stoppable: bool = False) -> Job:
        with self._lock:
            if self.busy:
                raise Busy(f"'{self.current.title}' 작업이 아직 끝나지 않았습니다.")  # type: ignore[union-attr]
            job = Job(id=self._next_id, kind=kind, title=title, stoppable=stoppable)
            self._next_id += 1
            self.current = job
            self.history = (self.history + [job])[-20:]
        thread = threading.Thread(target=self._run, args=(job, fn, on_done), name=f"emokit-job-{job.id}", daemon=True)
        thread.start()
        return job

    def _run(self, job: Job, fn, on_done) -> None:
        sink = (lambda text: job.log(self.rewrite(text))) if self.rewrite else job.log
        with cli.capture(sink):
            try:
                result = fn(job) or {}
                job.result = result
                job.ok = bool(result.get("ok", True)) and not job.stopped
            except (ConfigError, TaggerError, CodeError) as exc:
                job.log(f"오류: {exc}")
                job.ok = False
            except Exception as exc:  # 화면에 원인을 남긴다
                job.log(f"예상하지 못한 오류: {type(exc).__name__}: {exc}")
                job.log(traceback.format_exc())
                job.ok = False
        try:
            if on_done:
                on_done(job)
        except Exception as exc:
            job.log(f"작업 뒤 정리 중 오류: {type(exc).__name__}: {exc}")
        finally:
            job.ended = time.time()
            job.running = False

    def stop(self) -> bool:
        job = self.current
        if job is None or not job.running or not job.stoppable:
            return False
        job._stop.set()
        job.stopped = True
        job.log("멈추는 중입니다. 지금 처리 중인 묶음까지 마치고 멈춥니다…")
        return True

    def wait(self, timeout: float = 30.0) -> Job | None:
        """테스트용: 지금 작업이 끝날 때까지 기다린다."""
        end = time.time() + timeout
        while self.busy and time.time() < end:
            time.sleep(0.02)
        return self.current
