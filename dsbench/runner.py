"""Benchmark orchestration: load → preprocess → run metric lanes concurrently → score → persist → report."""
from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import platform
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .data import load_audio, load_dataset
from .gpu import GPUManager, GPUMonitor
from .judge import make_client
from .metrics import BenchContext, select_metrics
from .metrics.base import _jsonable
from .models.hub import ModelHub
from .scoring import aggregate
from .timing import Timer, fmt_seconds

log = logging.getLogger("dsbench.runner")

# GPU lane order: share embeddings early, then classifier models, LM last (largest memory).
GPU_ORDER = ["quality.semantic_duplicates", "quality.semantic_diversity", "quality.label_noise", "task.classification",
             "rai.explainability", "rai.fairness", "rai.robustness", "rai.toxicity", "rai.sentiment_disparity",
             "rai.privacy", "rai.safety", "rai.truthfulness", "rai.faithfulness", "media.image_safety",
             "media.image_text_alignment", "media.image_demographics", "quality.perplexity"]


def _env_info(gpu) -> dict:
    info = {"dsbench": __version__, "python": platform.python_version(), "platform": platform.platform(), **gpu.info()}
    for mod in ("transformers", "datasets", "numpy", "pandas", "sklearn"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def _maybe_transcribe(ctx):
    if not ctx.cfg.models.asr or "audio" not in ctx.ds.modalities:
        return
    with ctx.timer.span("preprocess:asr", "preprocess"):
        try:
            tx = ctx.hub.transcribe(ctx.ds.audios(), lambda v, sr: load_audio(v, ctx.ds.base_dir, sr))
            ctx.ds.df["transcript_asr"] = tx
            ctx.ds.roles["text"].append("transcript_asr")
            ctx.ds._cache.clear()
            ctx.hub.release("asr")
            log.info("ASR transcripts added for %d clips", len(tx))
        except Exception as e:  # noqa: BLE001
            log.warning("ASR preprocessing skipped: %s", e)


# shared artefacts in BenchContext._cache -> metrics that read them; evicted as soon as all readers are done
CACHE_USERS = {
    "text_embeddings": {"quality.semantic_duplicates", "quality.semantic_diversity", "quality.label_noise", "task.classification",
                        "task.regression", "rai.explainability", "rai.fairness", "rai.robustness"},
    "knn10": {"quality.semantic_duplicates", "quality.label_noise", "rai.robustness", "rai.reliability"},
    "proxy_features": {"quality.label_noise", "task.classification", "rai.explainability", "rai.fairness"},
    "oof_label": {"quality.label_noise", "task.classification", "rai.explainability", "rai.fairness"},
    "image_embeddings": {"quality.semantic_diversity", "quality.label_noise", "task.classification", "rai.fairness",
                         "media.image_safety", "media.image_text_alignment", "media.image_demographics"},
    "group_mentions": {"rai.representation", "rai.fairness", "rai.stereotypes", "rai.sentiment_disparity", "rai.cultural_representation"},
    "languages": {"rai.language"},
    "image_stats": {"media.image_quality"},
    "audio_stats": {"media.audio_quality", "task.asr"},
    "label_set": None,   # judge.* (resolved at runtime)
    "judge": None,
}
DONE_STATUSES = ("ok", "skipped")   # checkpointed results that a resume keeps; error / oom are recomputed


class RunAborted(RuntimeError):
    def __init__(self, msg, run_dir):
        super().__init__(msg)
        self.run_dir = run_dir


def run_benchmark(cfg, resume: str | None = None) -> Path:
    from . import runstate as rs
    from .gpu import is_oom, release_host_memory
    out, prev = rs.allocate(cfg, resume)
    state = prev or rs.new_state(cfg, out)
    attempt = {"started": dt.datetime.now().isoformat(timespec="seconds"), "status": "running", "mode": "resume" if prev else "fresh"}
    state["attempts"].append(attempt)
    state["status"] = "running"
    rs.write_state(out, state)
    fh = logging.FileHandler(out / "run.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    log.info("%s run folder: %s", "Resuming" if prev else "New", out)
    np.random.seed(cfg.run.seed)
    gpu = GPUManager(cfg)
    monitor = GPUMonitor(cfg.gpu.device_index, float(cfg.gpu.monitor_interval_s)).start()
    timer = Timer(monitor)
    started = state.get("created") if prev else attempt["started"]
    with open(out / "config.resolved.yaml", "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
    judge = hub = None
    ckpts = rs.load_checkpoints(out) if prev else {}
    try:
        with timer.span("benchmark", "total"):
            with timer.span("load_dataset", "stage"):
                ds = load_dataset(cfg)
            dfp = rs.data_fingerprint(ds.df)
            if prev and state.get("data_fingerprint") and state["data_fingerprint"] != dfp:
                raise rs.RunConfigMismatch(
                    f"Refusing to resume {out}: the dataset content/sample differs from the original run "
                    f"(rows {state['data_fingerprint']['rows']} -> {dfp['rows']}, hash {state['data_fingerprint']['sample_hash']} -> "
                    f"{dfp['sample_hash']}). The source changed; start a new run without --resume.")
            state["data_fingerprint"] = dfp
            rs.write_state(out, state)
            with timer.span("init_llm_judge", "stage"):
                if cfg.judge.enabled:
                    judge = make_client(cfg.judge, cfg.run.cache_dir)
                    if judge and not judge.ping():
                        log.warning("Judge disabled: endpoint unreachable")
                        judge.release()
                        judge = None
            hub = ModelHub(cfg, gpu)
            ctx = BenchContext(cfg, ds, gpu, hub, judge, timer)
            _maybe_transcribe(ctx)
            metrics = select_metrics(cfg)
            results: dict[str, dict] = {}
            reused = {k: v for k, v in ckpts.items() if v["result"]["status"] in DONE_STATUSES and k in {m.id for m in metrics}}
            for k, v in reused.items():
                results[k] = v["result"]
            todo = [m for m in metrics if m.id not in reused]
            if prev:
                log.info("Resume: reusing %d finished metric(s), computing %d (incl. %d previously failed/OOM)", len(reused), len(todo),
                         sum(1 for m in todo if m.id in ckpts))
            lanes = {"gpu": [], "cpu": [], "judge": []}
            for m in todo:
                lanes[m.lane_for(ctx)].append(m)
            lanes["gpu"].sort(key=lambda m: GPU_ORDER.index(m.id) if m.id in GPU_ORDER else 99)
            log.info("Metrics to run: %d gpu-lane, %d cpu-lane, %d judge-lane", *(len(lanes[k]) for k in ("gpu", "cpu", "judge")))
            users = {k: (set(v) if v is not None else {m.id for m in metrics if m.id.startswith("judge.")}) for k, v in CACHE_USERS.items()}
            pending = {m.id for m in todo}
            lock = threading.Lock()

            def after_metric(mid: str, lane: str):
                """Release memory as soon as a metric finishes: models, unneeded shared artefacts, CUDA cache, host heap."""
                with lock:
                    pending.discard(mid)
                    dead = [k for k, us in users.items() if not (us & pending)]
                ctx.evict(dead)
                if lane == "gpu" and cfg.gpu.release_models_between_metrics:
                    hub.release(keep_cpu=True)
                elif lane == "gpu":
                    gpu.free()
                else:
                    release_host_memory()
                log.debug("memory after %s: %s | models loaded: %s | shared cache: %s", mid, gpu.memory_snapshot(),
                          hub.loaded, sorted(ctx._cache))

            def run_one(m, lane):
                r = m.run(ctx)
                d = r.to_dict()
                spans = [s for s in timer.table() if s["name"] == m.id or s["name"].startswith(m.id + "#")]
                with lock:
                    results[m.id] = d
                    state["metrics"][m.id] = r.status
                    rs.save_checkpoint(out, d, spans)
                    rs.write_state(out, state)
                after_metric(m.id, lane)
                sym = {"ok": "✓", "skipped": "–", "error": "✗", "oom": "⚠"}[r.status]
                log.info("%s %-34s %6s  %s", sym, m.id, "" if r.score is None else f"{r.score:5.1f}",
                         fmt_seconds(r.seconds) if r.status == "ok" else r.notes[:110])

            def gpu_lane():
                with timer.span("lane:gpu", "lane"):
                    for m in lanes["gpu"]:
                        run_one(m, "gpu")

            def judge_lane():
                with timer.span("lane:judge", "lane"):
                    for m in lanes["judge"]:
                        run_one(m, "judge")
                if judge is not None:
                    judge.release()     # unload the Ollama / LM Studio model right after the last judge metric

            def cpu_lane():
                with timer.span("lane:cpu", "lane"):
                    with ThreadPoolExecutor(max(1, min(6, gpu.cpu_workers))) as ex:
                        list(ex.map(lambda m: run_one(m, "cpu"), lanes["cpu"]))

            errors: list[BaseException] = []

            def guarded(fn):
                def w():
                    try:
                        fn()
                    except BaseException as e:  # noqa: BLE001
                        errors.append(e)
                return w

            with timer.span("metrics", "stage"):
                threads = [threading.Thread(target=guarded(f), name=n, daemon=True) for f, n in ((gpu_lane, "gpu"), (cpu_lane, "cpu"), (judge_lane, "judge"))]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
            if errors:
                raise errors[0]
            hub.release()
            with timer.span("scoring", "stage"):
                ordered = [results[m.id] for m in metrics if m.id in results]
                scores = aggregate(ordered, cfg)
    except BaseException as e:
        kind = "interrupted" if isinstance(e, KeyboardInterrupt) else ("oom" if is_oom(e) else "aborted")
        if isinstance(e, rs.RunConfigMismatch):
            kind = "refused"
        attempt.update(status=kind, finished=dt.datetime.now().isoformat(timespec="seconds"), error=f"{type(e).__name__}: {str(e)[:500]}")
        state["status"] = state.get("status") if kind == "refused" and prev else kind
        if kind == "refused" and prev:
            state["status"] = prev.get("status", "aborted")
        rs.write_state(out, state)
        _cleanup(judge, hub, gpu, monitor, fh)
        if isinstance(e, rs.RunConfigMismatch):
            raise
        done = sum(1 for s in state["metrics"].values() if s in DONE_STATUSES)
        hint = (f"Run {kind} after {done} completed metric(s); progress is checkpointed in {out}.\n"
                f"Continue with:  dsbench run <same options> --resume {out}")
        if kind == "oom":
            hint += "\nOut of memory outside a metric (e.g. while loading data): lower --max-rows or free memory first."
        log.error("%s: %s", type(e).__name__, str(e)[:300])
        raise RunAborted(hint, out) from e

    _cleanup(None, None, None, monitor, None)
    total = timer.total()
    timings = timer.table()
    if reused:   # carry over the timings of metrics finished in earlier attempts
        for mid in reused:
            for s in ckpts[mid].get("spans", []):
                timings.append({**s, "category": s.get("category", "metric") + " (earlier attempt)"})
    incomplete = [r["metric_id"] for r in ordered if r["status"] not in DONE_STATUSES]
    state.update(status="completed" if not incomplete else "completed_with_failures", incomplete_metrics=incomplete)
    attempt.update(status=state["status"], finished=dt.datetime.now().isoformat(timespec="seconds"), seconds=round(total, 3))
    rs.write_state(out, state)
    payload = {
        "run": {"name": cfg.run.name, "folder": out.name, "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
                "total_seconds": round(total, 3), "output_dir": str(out), "fingerprint": state["fingerprint"],
                "attempts": len(state["attempts"]), "resumed_metrics": sorted(reused), "incomplete_metrics": incomplete,
                "oom_events": getattr(gpu, "oom_events", 0)},
        "environment": _env_info(gpu),
        "dataset": {**ds.summary(), "card_available": bool(ds.resolved and ds.resolved.card_text),
                    "card_excerpt": (ds.resolved.card_text or "")[:1500] if ds.resolved else "",
                    "columns": list(ds.df.columns)[:200], "fingerprint": dfp},
        "scores": scores,
        "results": ordered,
        "timings": timings,
        "judge": {"enabled": judge is not None, "model": judge.describe() if judge else None,
                  "usage": judge.usage if judge else None},
        "models_failed": hub.failed,
        "config": cfg.to_dict(),
    }
    (out / "results.json").write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False))
    _write_csvs(out, payload)
    if judge is not None:
        judge.release()
    logging.getLogger().removeHandler(fh)
    fh.close()
    if incomplete:
        log.warning("%d metric(s) did not finish (%s). Retry just those with: dsbench run <same options> --resume %s",
                    len(incomplete), ", ".join(incomplete[:6]), out)
    log.info("Overall score %s (%s) — %s | total %s", scores["overall"], scores["grade"], scores["verdict"], fmt_seconds(total))
    log.info("Results: %s", out / "results.json")
    return out


def _cleanup(judge, hub, gpu, monitor, fh):
    for fn in ((lambda: judge.release()) if judge else None, (lambda: hub.release()) if hub else None,
               (lambda: gpu.free()) if gpu else None, (lambda: monitor.stop()) if monitor else None):
        if fn:
            try:
                fn()
            except Exception:
                pass
    if fh is not None:
        logging.getLogger().removeHandler(fh)
        fh.close()


def _write_csvs(out: Path, payload: dict):
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric_id", "name", "pillar", "dimension", "method", "status", "score", "seconds", "backend", "notes"])
        for r in payload["results"]:
            w.writerow([r["metric_id"], r["name"], r["pillar"], r["dimension"], r["method"], r["status"], r["score"],
                        r["seconds"], r["backend"], r["notes"]])
    with open(out / "timings.csv", "w", newline="") as f:
        rows = payload["timings"]
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("name", "category", "parent", "seconds", "status"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
