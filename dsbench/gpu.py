"""GPU detection, per-card tuning profiles, adaptive batching and NVML utilisation monitoring.

Designed for a single L40S / A100 / H100 / H200 / RTX 4090 / RTX 3090. The batch runner:
  * starts from a profile batch size scaled by card memory,
  * grows the batch while peak memory stays under ``target_memory_utilization``,
  * halves it on CUDA OOM and retries the same chunk,
  * prepares (tokenises / decodes) the next batches on CPU threads while the GPU runs the
    current one, with pinned memory and non-blocking host->device copies,
so the GPU stays saturated and its memory is used fully.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence

log = logging.getLogger("dsbench.gpu")

try:
    import torch
    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None
    HAS_TORCH = False

class GPUOutOfMemory(RuntimeError):
    """Raised when work cannot fit even at batch size 1 (or a model cannot be placed on the GPU)."""


_OOM_MARKERS = ("out of memory", "cuda error: out of memory", "cublas_status_alloc_failed", "cudnn_status_not_enough_workspace",
                "cudnn_status_alloc_failed", "hip out of memory", "failed to allocate memory", "std::bad_alloc")


def is_oom(e: BaseException) -> bool:
    if isinstance(e, (GPUOutOfMemory, MemoryError)):
        return True
    if HAS_TORCH and isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    msg = str(e).lower()
    return any(m in msg for m in _OOM_MARKERS)


def oom_guard(e: BaseException):
    """Use inside broad `except Exception` fallbacks: never hide an OOM behind a silent fallback."""
    if is_oom(e):
        raise e


def release_host_memory():
    """Return freed heap pages to the OS (glibc) so RSS actually drops after a metric."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


# Base batch sizes for a 24 GB card; scaled by available memory.
BASE_BATCH = {
    "encoder_small": 512,   # ~100-300M encoders, seq<=256
    "encoder_large": 128,   # XLM-R large / bge-m3 / DeBERTa-v3, seq<=512
    "nli": 128,
    "lm": 8,                # 0.5-1.5B causal LM for perplexity, seq<=1024 (large-vocab logits dominate)
    "clip": 256,
    "vision": 256,
    "asr": 16,
    "similarity": 8192,     # rows per block for matmul-based similarity search
}

KNOWN_CARDS = {
    "H200": {"arch": "hopper", "mem_gb": 141},
    "H100": {"arch": "hopper", "mem_gb": 80},
    "A100": {"arch": "ampere", "mem_gb": 80},
    "L40S": {"arch": "ada", "mem_gb": 48},
    "RTX 4090": {"arch": "ada", "mem_gb": 24},
    "RTX 3090": {"arch": "ampere", "mem_gb": 24},
}


class GPUMonitor:
    """Samples NVML in a background thread; spans query stats for their time window."""

    def __init__(self, device_index: int = 0, interval: float = 0.5):
        self.interval = interval
        self.samples: deque = deque(maxlen=200_000)
        self._stop = threading.Event()
        self._thread = None
        self.available = False
        try:
            import pynvml  # provided by nvidia-ml-py
            pynvml.nvmlInit()
            self._nv = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.available = True
        except Exception as e:
            log.debug("NVML unavailable: %s", e)

    def start(self):
        if not self.available:
            return self
        self._thread = threading.Thread(target=self._run, daemon=True, name="gpu-monitor")
        self._thread.start()
        return self

    def _run(self):
        nv, h = self._nv, self._h
        while not self._stop.is_set():
            try:
                u = nv.nvmlDeviceGetUtilizationRates(h)
                m = nv.nvmlDeviceGetMemoryInfo(h)
                try:
                    p = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                except Exception:
                    p = float("nan")
                try:
                    t = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
                except Exception:
                    t = float("nan")
                self.samples.append((time.perf_counter(), u.gpu, u.memory, m.used / 2**30, m.total / 2**30, p, t))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def stats_between(self, t0: float, t1: float) -> dict:
        if not self.available:
            return {}
        win = [s for s in list(self.samples) if t0 <= s[0] <= t1]
        if not win:
            return {}
        n = len(win)
        return {
            "util_avg": round(sum(s[1] for s in win) / n, 1),
            "util_peak": max(s[1] for s in win),
            "mem_bw_util_avg": round(sum(s[2] for s in win) / n, 1),
            "mem_used_peak_gb": round(max(s[3] for s in win), 2),
            "mem_total_gb": round(win[0][4], 1),
            "power_avg_w": round(sum(s[5] for s in win) / n, 1),
            "temp_peak_c": max(s[6] for s in win),
            "samples": n,
        }


class GPUManager:
    def __init__(self, cfg):
        self.cfg = cfg
        g = cfg.gpu
        self.enabled = bool(g.enabled) and HAS_TORCH and torch.cuda.is_available()
        self.device = torch.device(f"cuda:{g.device_index}") if self.enabled else (torch.device("cpu") if HAS_TORCH else "cpu")
        self.name = "CPU"
        self.mem_gb = 0.0
        self.capability = (0, 0)
        self.profile: dict = {}
        self._learned: dict[str, int] = {}
        if self.enabled:
            idx = g.device_index
            torch.cuda.set_device(idx)
            props = torch.cuda.get_device_properties(idx)
            self.name = props.name
            self.mem_gb = props.total_memory / 2**30
            self.capability = (props.major, props.minor)
            self.sm_count = props.multi_processor_count
            for key, prof in KNOWN_CARDS.items():
                if key.replace(" ", "").lower() in self.name.replace(" ", "").lower():
                    self.profile = {"card": key, **prof}
            if g.allow_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                try:
                    torch.set_float32_matmul_precision("high")
                except Exception:
                    pass
            torch.backends.cudnn.benchmark = True
            frac = float(g.memory_fraction or 0)
            if 0 < frac < 1:
                torch.cuda.set_per_process_memory_fraction(frac, idx)
            log.info("GPU: %s | %.1f GiB | sm_%d%d | SMs=%d", self.name, self.mem_gb, *self.capability, self.sm_count)
        else:
            log.warning("CUDA not available - running on CPU (model-based metrics will be slow or use fallbacks).")
        n = g.cpu_workers
        self.cpu_workers = max(2, (os.cpu_count() or 4) - 1) if n in (None, "auto") else int(n)

    # ------------------------------------------------------------------ dtype
    @property
    def dtype(self):
        if not HAS_TORCH:
            return None
        want = str(self.cfg.models.dtype).lower()
        if not self.enabled:
            return torch.float32
        if want == "fp32":
            return torch.float32
        if want == "fp16":
            return torch.float16
        # bf16 is supported on all target cards (Ampere / Ada / Hopper)
        return torch.bfloat16 if self.capability >= (8, 0) else torch.float16

    # ------------------------------------------------------------------ batching
    def batch_size(self, kind: str) -> int:
        if kind in self._learned and getattr(self, "oom_events", 0):
            return self._learned[kind]          # post-OOM sizes beat user overrides
        ov = (self.cfg.gpu.batch_size_overrides or {}).get(kind)
        if ov:
            return int(ov)
        if kind in self._learned:
            return self._learned[kind]
        base = BASE_BATCH.get(kind, 64)
        if not self.enabled:
            return max(1, min(base // 8, 32)) if kind != "similarity" else 2048
        scale = max(0.5, self.mem_gb / 24.0)
        return max(1, int(base * scale))

    def free(self):
        """Release GPU caching-allocator blocks and host heap immediately."""
        release_host_memory()
        if self.enabled:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            torch.cuda.reset_peak_memory_stats(self.device)

    def memory_snapshot(self) -> dict:
        d = {}
        try:
            with open("/proc/self/statm") as f:
                d["host_rss_gb"] = round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30, 2)
        except Exception:
            pass
        if self.enabled:
            d["gpu_allocated_gb"] = round(torch.cuda.memory_allocated(self.device) / 2**30, 2)
            d["gpu_reserved_gb"] = round(torch.cuda.memory_reserved(self.device) / 2**30, 2)
        return d

    def shrink_after_oom(self, factor: int = 2):
        """After an OOM: halve every learned/profile batch size so the retry is more conservative."""
        for kind in set(BASE_BATCH) | set(self._learned):
            self._learned[kind] = max(1, self.batch_size(kind) // factor)
        self.oom_events = getattr(self, "oom_events", 0) + 1

    def _is_oom(self, e: BaseException) -> bool:
        return is_oom(e)

    def run_batched(self, items: Sequence[Any], prepare: Callable[[list], Any], forward: Callable[[Any], list],
                    kind: str, desc: str = "") -> list:
        """Run ``forward(prepare(chunk))`` over ``items`` with adaptive batch size + CPU prefetch.

        ``prepare`` runs on CPU worker threads (tokenisation, image decoding, pinning);
        ``forward`` runs on the GPU and must return a list with one entry per item.
        """
        n = len(items)
        if n == 0:
            return []
        bs = self.batch_size(kind)
        auto = bool(self.cfg.gpu.auto_batch) and self.enabled
        target = float(self.cfg.gpu.target_memory_utilization)
        limit_bytes = self.mem_gb * 2**30 * float(self.cfg.gpu.memory_fraction or 1.0) if self.enabled else 0
        out: list = []
        i = 0
        grew_capped = False
        pool = ThreadPoolExecutor(max_workers=max(1, int(self.cfg.gpu.prefetch_batches)))
        pending: dict[tuple[int, int], Any] = {}

        def submit(start, size):
            key = (start, size)
            if key not in pending and start < n:
                pending[key] = pool.submit(prepare, list(items[start:start + size]))

        t_start = time.perf_counter()
        try:
            submit(0, bs)
            while i < n:
                key = (i, bs)
                submit(*key)
                # prefetch the following batch(es) while the GPU works on this one
                for k in range(1, int(self.cfg.gpu.prefetch_batches) + 1):
                    submit(i + k * bs, bs)
                batch = pending.pop(key).result()
                if self.enabled:
                    torch.cuda.reset_peak_memory_stats(self.device)
                try:
                    import contextlib
                    with (torch.inference_mode() if HAS_TORCH else contextlib.nullcontext()):
                        res = forward(batch)
                except BaseException as e:  # noqa: BLE001
                    if self._is_oom(e) and bs <= 1:
                        self.free()
                        raise GPUOutOfMemory(f"[{desc or kind}] does not fit in GPU memory even at batch size 1: {str(e)[:160]}") from e
                    if self._is_oom(e) and bs > 1:
                        del batch
                        self.free()
                        bs = max(1, bs // 2)
                        grew_capped = True
                        self._learned[kind] = bs
                        log.info("[%s] OOM -> batch size %d", desc or kind, bs)
                        pending.clear()
                        continue
                    raise
                out.extend(res)
                i += len(res) if len(res) else bs
                if auto and not grew_capped and limit_bytes:
                    peak = torch.cuda.max_memory_allocated(self.device)
                    if peak < target * 0.5 * limit_bytes and bs < 1 << 15:
                        bs *= 2
                        self._learned[kind] = bs
                        for kk in list(pending):
                            pending.pop(kk).cancel()
                    else:
                        grew_capped = True
                        self._learned[kind] = bs
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        dt = time.perf_counter() - t_start
        log.debug("[%s] %d items in %.2fs (final bs=%d, %.1f items/s)", desc or kind, n, dt, bs, n / max(dt, 1e-9))
        return out

    def to_device(self, batch):
        if not HAS_TORCH:
            return batch
        if isinstance(batch, dict):
            return {k: (v.to(self.device, non_blocking=True) if hasattr(v, "to") else v) for k, v in batch.items()}
        if hasattr(batch, "to"):
            return batch.to(self.device, non_blocking=True)
        return batch

    def pin(self, batch):
        if not (self.enabled and HAS_TORCH):
            return batch
        if isinstance(batch, dict):
            return {k: (v.pin_memory() if hasattr(v, "pin_memory") else v) for k, v in batch.items()}
        return batch.pin_memory() if hasattr(batch, "pin_memory") else batch

    def info(self) -> dict:
        d = {"device": str(self.device), "name": self.name, "memory_gb": round(self.mem_gb, 1),
             "cuda": bool(self.enabled), "cpu_workers": self.cpu_workers}
        if HAS_TORCH:
            d["torch"] = torch.__version__
            d["cuda_runtime"] = getattr(torch.version, "cuda", None)
            if self.enabled:
                d["compute_capability"] = f"{self.capability[0]}.{self.capability[1]}"
                d["dtype"] = str(self.dtype).replace("torch.", "")
                d["profile"] = self.profile.get("card", "generic")
        try:
            import pynvml
            pynvml.nvmlInit()
            d["driver"] = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(d["driver"], bytes):
                d["driver"] = d["driver"].decode()
        except Exception:
            pass
        return d
