"""Hierarchical wall-clock timing with per-span GPU utilisation statistics."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Span:
    name: str
    category: str
    start: float
    end: float | None = None
    parent: str | None = None
    status: str = "ok"
    gpu: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return (self.end or time.perf_counter()) - self.start

    def to_dict(self) -> dict:
        return {"name": self.name, "category": self.category, "parent": self.parent,
                "seconds": round(self.seconds, 4), "status": self.status, **{f"gpu_{k}": v for k, v in self.gpu.items()}}


class Timer:
    def __init__(self, monitor=None):
        self.spans: list[Span] = []
        self._local = threading.local()
        self._lock = threading.Lock()
        self.monitor = monitor
        self.t0 = time.perf_counter()

    def _stack(self):
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    @contextmanager
    def span(self, name: str, category: str = "task"):
        stack = self._stack()
        sp = Span(name=name, category=category, start=time.perf_counter(),
                  parent=stack[-1].name if stack else None)
        with self._lock:
            self.spans.append(sp)
        stack.append(sp)
        try:
            yield sp
        except BaseException:
            sp.status = "error"
            raise
        finally:
            sp.end = time.perf_counter()
            stack.pop()
            if self.monitor is not None:
                sp.gpu = self.monitor.stats_between(sp.start, sp.end)

    def total(self) -> float:
        return time.perf_counter() - self.t0

    def table(self) -> list[dict]:
        return [s.to_dict() for s in self.spans]


def fmt_seconds(s: float) -> str:
    if s is None:
        return "-"
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 60:
        return f"{s:.2f} s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{int(m)}m {sec:04.1f}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m {sec:02.0f}s"
