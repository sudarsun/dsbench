"""Metric framework: Metric base class, MetricResult, registry, scoring helpers and the shared context."""
from __future__ import annotations

import logging
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from ..gpu import oom_guard

log = logging.getLogger("dsbench.metrics")

PILLARS = {
    "responsible_ai": ["bias", "fairness", "toxicity", "profanity", "safety", "privacy", "stereotypes",
                       "cultural_sensitivity", "inclusivity", "language_support", "transparency", "explainability",
                       "truthfulness", "faithfulness", "robustness", "reliability"],
    "data_quality": ["completeness", "uniqueness", "consistency", "validity", "label_quality", "balance",
                     "diversity", "fluency", "media_quality"],
    "task_fitness": ["task_fitness"],
}
DIMENSION_PILLAR = {d: p for p, ds in PILLARS.items() for d in ds}


@dataclass
class MetricResult:
    metric_id: str
    name: str
    pillar: str
    dimension: str
    method: str                         # objective | model | judge
    score: float | None = None          # 0..100, higher is better
    status: str = "ok"                  # ok | skipped | error
    values: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)   # name -> list[dict]
    examples: list = field(default_factory=list)
    notes: str = ""
    description: str = ""
    seconds: float = 0.0
    backend: str = ""                   # which model / fallback produced the result

    def to_dict(self) -> dict:
        d = asdict(self)
        d["values"] = _jsonable(d["values"])
        d["tables"] = _jsonable(d["tables"])
        d["examples"] = _jsonable(d["examples"])
        return d


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return None if np.isnan(f) else round(f, 6)
    if isinstance(o, float):
        return None if np.isnan(o) else round(o, 6)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o if isinstance(o, (str, int, bool, type(None))) else str(o)


class Skip(Exception):
    """Raise inside compute() to mark a metric as not applicable."""


class Metric:
    id: str = ""
    name: str = ""
    dimension: str = ""
    method: str = "objective"
    lane: str = "cpu"                  # cpu | gpu | judge
    modalities: set | None = None      # any of these must be present (None = any)
    tasks: set | None = None           # restrict to tasks (None = all)
    description: str = ""
    references: str = ""

    @property
    def pillar(self) -> str:
        return DIMENSION_PILLAR.get(self.dimension, "data_quality")

    def lane_for(self, ctx) -> str:
        return self.lane

    def applicable(self, ctx) -> tuple[bool, str]:
        if self.modalities and not (self.modalities & ctx.ds.modalities):
            return False, f"needs modality {sorted(self.modalities)}"
        if self.tasks and ctx.task not in self.tasks:
            return False, f"only for tasks {sorted(self.tasks)}"
        return True, ""

    def compute(self, ctx) -> MetricResult:  # pragma: no cover
        raise NotImplementedError

    def result(self, **kw) -> MetricResult:
        return MetricResult(metric_id=self.id, name=self.name, pillar=self.pillar, dimension=self.dimension,
                            method=kw.pop("method", self.method), description=self.description, **kw)

    def run(self, ctx) -> MetricResult:
        """Compute with graceful failure handling.

        * Skip  -> status 'skipped' (not applicable)
        * OOM   -> free GPU/host memory, halve batch sizes, retry (gpu.oom_retries times); if it still does not
                   fit -> status 'oom' with remediation hints, the run continues and `--resume` can retry it later
        * other -> status 'error' (or re-raise with run.fail_fast)
        """
        from ..gpu import is_oom
        t0 = time.perf_counter()
        ok, why = self.applicable(ctx)
        if not ok:
            return self.result(status="skipped", notes=why)
        attempts = 1 + max(0, int(ctx.cfg.gpu.get("oom_retries", 1)))
        r = None
        for attempt in range(attempts):
            name = self.id if attempt == 0 else f"{self.id}#oom-retry{attempt}"
            try:
                with ctx.timer.span(name, category=f"metric:{self.lane_for(ctx)}"):
                    _inject_fault(self.id)
                    r = self.compute(ctx)
                if attempt:
                    r.notes = (r.notes + " " if r.notes else "") + f"Succeeded after {attempt} OOM retr{'y' if attempt == 1 else 'ies'} with smaller batches."
                break
            except Skip as s:
                r = self.result(status="skipped", notes=str(s))
                break
            except Exception as e:  # noqa: BLE001  (MemoryError is an Exception too)
                if is_oom(e):
                    log.warning("Out of memory in %s (attempt %d/%d) - releasing memory and retrying with smaller batches",
                                self.id, attempt + 1, attempts)
                    ctx.recover_from_oom()
                    if attempt + 1 < attempts:
                        continue
                    r = self.result(status="oom", notes=(
                        f"Out of memory after {attempts} attempt(s): {str(e)[:160]}. Retry only this part with "
                        f"`dsbench run --resume <run-dir>` plus e.g. `-b encoder_large=16`, `-D gpu.memory_fraction=0.98`, "
                        f"a smaller model, or by stopping other GPU processes (e.g. a local judge)."))
                    break
                log.error("Metric %s failed: %s", self.id, e)
                log.debug(traceback.format_exc())
                if ctx.cfg.run.fail_fast:
                    raise
                r = self.result(status="error", notes=f"{type(e).__name__}: {e}")
                break
        r.seconds = round(time.perf_counter() - t0, 4)
        if r.score is not None:
            r.score = float(np.clip(r.score, 0, 100))
        return r


def _inject_fault(metric_id: str):
    """TEST HOOK ONLY: DSBENCH_INJECT_FAULT="metric.id=oom,other.id=abort,x=error" simulates failures."""
    import os
    spec = os.environ.get("DSBENCH_INJECT_FAULT")
    if not spec:
        return
    for item in spec.split(","):
        mid, _, kind = item.partition("=")
        if mid.strip() == metric_id:
            from ..gpu import GPUOutOfMemory
            if kind == "oom":
                raise GPUOutOfMemory("CUDA out of memory (injected for testing)")
            if kind == "abort":
                raise KeyboardInterrupt("injected abort")
            raise RuntimeError("injected error")


REGISTRY: list[type[Metric]] = []


def register(cls):
    REGISTRY.append(cls)
    return cls


# ----------------------------------------------------------------------------- scoring helpers

def lin(x: float, good: float, bad: float) -> float:
    """Linear map to 0..100: value at ``good`` -> 100, at ``bad`` -> 0 (works for either direction)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return float("nan")
    if good == bad:
        return 100.0 if x == good else 0.0
    t = (x - bad) / (good - bad)
    return float(np.clip(t, 0, 1) * 100)


def wmean(pairs: list[tuple[float, float]]) -> float | None:
    pairs = [(s, w) for s, w in pairs if s is not None and not np.isnan(s) and w > 0]
    if not pairs:
        return None
    return float(sum(s * w for s, w in pairs) / sum(w for _, w in pairs))


def entropy_norm(counts) -> float:
    c = np.asarray([v for v in counts if v > 0], dtype=float)
    if len(c) <= 1:
        return 0.0 if len(c) == 1 else float("nan")
    p = c / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(c)))


def redact(text: str, n: int = 240) -> str:
    import re
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", str(text))
    t = re.sub(r"\+?\d[\d\s-]{8,}\d", "[NUMBER]", t)
    return (t[:n] + "…") if len(t) > n else t


# ----------------------------------------------------------------------------- shared context

class BenchContext:
    def __init__(self, cfg, ds, gpu, hub, judge, timer):
        self.cfg, self.ds, self.gpu, self.hub, self.judge, self.timer = cfg, ds, gpu, hub, judge, timer
        self.task = ds.meta.get("task", "auto")
        self._cache: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._glock = threading.Lock()
        self.rng = np.random.default_rng(cfg.run.seed)
        self.notes: list[str] = []

    def recover_from_oom(self):
        """Free every model and GPU-resident cache, shrink batch sizes, return memory to the OS."""
        self.hub.release()
        self.gpu.shrink_after_oom()
        self.gpu.free()

    def evict(self, keys):
        with self._glock:
            for k in keys:
                if self._cache.pop(k, None) is not None:
                    log.debug("released shared artefact %s", k)

    def params(self, metric_id: str) -> dict:
        return dict((self.cfg.metrics.params or {}).get(metric_id, {}) or {})

    def cached(self, key: str, fn: Callable[[], Any]):
        with self._glock:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            if key not in self._cache:
                with self.timer.span(f"shared:{key}", category="shared"):
                    self._cache[key] = fn()
            return self._cache[key]

    def sample_indices(self, n_max: int, key: str = "default") -> np.ndarray:
        n = self.ds.n
        if n <= n_max:
            return np.arange(n)
        import zlib
        seed = zlib.crc32(key.encode()) + int(self.cfg.run.seed)
        return np.sort(np.random.default_rng(seed).choice(n, n_max, replace=False))

    # ---- text embeddings (GPU model, or TF-IDF/SVD fallback) shared by many metrics
    def text_embeddings(self) -> tuple[np.ndarray, str]:
        def build():
            texts = [t if t.strip() else " " for t in self.ds.texts(2000)]
            try:
                return self.hub.embed_texts(texts), self.cfg.models.embedding
            except Exception as e:  # noqa: BLE001
                oom_guard(e)
                if not self.cfg.models.offline_fallbacks:
                    raise
                log.info("Embedding fallback to TF-IDF+SVD (%s)", str(e)[:120])
                return tfidf_embeddings(texts, self.cfg.run.seed), "tfidf-char-svd"
        return self.cached("text_embeddings", build)

    def image_embeddings(self) -> tuple[np.ndarray, np.ndarray, str]:
        from ..data import load_image

        def build():
            ims = self.ds.images()
            emb, ok = self.hub.clip_image_embeddings(ims, lambda v: load_image(v, self.ds.base_dir))
            return emb, ok, self.cfg.models.clip
        return self.cached("image_embeddings", build)


def tfidf_embeddings(texts: list[str], seed: int = 0, dim: int = 256) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, max_features=200_000,
                        sublinear_tf=True).fit_transform(texts)
    k = max(2, min(dim, X.shape[1] - 1, X.shape[0] - 1))
    Z = TruncatedSVD(k, random_state=seed).fit_transform(X)
    return normalize(Z).astype(np.float32)


def similarity_topk(emb: np.ndarray, k: int, gpu=None, block: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k neighbours (excluding self). Blocked matmul on GPU when available."""
    n = len(emb)
    k = min(k, n - 1)
    if k <= 0:
        return np.zeros((n, 0)), np.zeros((n, 0), dtype=int)
    try:
        import torch
        if gpu is not None and gpu.enabled:
            E = torch.from_numpy(emb).to(gpu.device, dtype=torch.float16)
            sims, idxs = [], []
            bs = gpu.batch_size("similarity")
            for s in range(0, n, bs):
                S = E[s:s + bs] @ E.T
                S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -2
                v, i = torch.topk(S.float(), k, dim=1)
                sims.append(v.cpu().numpy())
                idxs.append(i.cpu().numpy())
            del E
            return np.vstack(sims), np.vstack(idxs)
    except Exception:
        pass
    sims, idxs = [], []
    for s in range(0, n, 2048):
        S = emb[s:s + 2048] @ emb.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -2
        i = np.argpartition(-S, k, axis=1)[:, :k]
        v = np.take_along_axis(S, i, 1)
        o = np.argsort(-v, 1)
        sims.append(np.take_along_axis(v, o, 1))
        idxs.append(np.take_along_axis(i, o, 1))
    return np.vstack(sims), np.vstack(idxs)
