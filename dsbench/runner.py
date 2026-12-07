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


def run_benchmark(cfg) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(cfg.run.output_dir) / f"{cfg.run.name}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / "run.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    np.random.seed(cfg.run.seed)
    gpu = GPUManager(cfg)
    monitor = GPUMonitor(cfg.gpu.device_index, float(cfg.gpu.monitor_interval_s)).start()
    timer = Timer(monitor)
    started = dt.datetime.now().isoformat(timespec="seconds")
    with open(out / "config.resolved.yaml", "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)

    with timer.span("benchmark", "total"):
        with timer.span("load_dataset", "stage"):
            ds = load_dataset(cfg)
        judge = None
        with timer.span("init_llm_judge", "stage"):
            if cfg.judge.enabled:
                judge = make_client(cfg.judge, cfg.run.cache_dir)
                if judge and not judge.ping():
                    log.warning("Judge disabled: endpoint unreachable")
                    judge = None
        hub = ModelHub(cfg, gpu)
        ctx = BenchContext(cfg, ds, gpu, hub, judge, timer)
        _maybe_transcribe(ctx)
        metrics = select_metrics(cfg)
        lanes = {"gpu": [], "cpu": [], "judge": []}
        for m in metrics:
            lanes[m.lane_for(ctx)].append(m)
        lanes["gpu"].sort(key=lambda m: GPU_ORDER.index(m.id) if m.id in GPU_ORDER else 99)
        log.info("Metrics: %d gpu-lane, %d cpu-lane, %d judge-lane", *(len(lanes[k]) for k in ("gpu", "cpu", "judge")))
        results: dict[str, dict] = {}
        lock = threading.Lock()

        def run_one(m):
            r = m.run(ctx)
            d = r.to_dict()
            with lock:
                results[m.id] = d
            sym = {"ok": "✓", "skipped": "–", "error": "✗"}[r.status]
            log.info("%s %-34s %6s  %s", sym, m.id, "" if r.score is None else f"{r.score:5.1f}",
                     fmt_seconds(r.seconds) if r.status == "ok" else r.notes[:90])

        def gpu_lane():
            with timer.span("lane:gpu", "lane"):
                for m in lanes["gpu"]:
                    run_one(m)
                    if cfg.gpu.release_models_between_metrics:
                        _release_unneeded(hub, m.id, lanes["gpu"])

        def judge_lane():
            with timer.span("lane:judge", "lane"):
                for m in lanes["judge"]:
                    run_one(m)

        def cpu_lane():
            with timer.span("lane:cpu", "lane"):
                with ThreadPoolExecutor(max(1, min(6, gpu.cpu_workers))) as ex:
                    list(ex.map(run_one, lanes["cpu"]))

        with timer.span("metrics", "stage"):
            threads = [threading.Thread(target=f, name=n) for f, n in ((gpu_lane, "gpu"), (cpu_lane, "cpu"), (judge_lane, "judge"))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        hub.release()
        with timer.span("scoring", "stage"):
            ordered = [results[m.id] for m in metrics if m.id in results]
            scores = aggregate(ordered, cfg)

    monitor.stop()
    total = timer.total()
    payload = {
        "run": {"name": cfg.run.name, "started": started, "finished": dt.datetime.now().isoformat(timespec="seconds"),
                "total_seconds": round(total, 3), "output_dir": str(out)},
        "environment": _env_info(gpu),
        "dataset": {**ds.summary(), "card_available": bool(ds.resolved and ds.resolved.card_text),
                    "card_excerpt": (ds.resolved.card_text or "")[:1500] if ds.resolved else "",
                    "columns": list(ds.df.columns)[:200]},
        "scores": scores,
        "results": ordered,
        "timings": timer.table(),
        "judge": {"enabled": judge is not None, "model": judge.describe() if judge else None,
                  "usage": judge.usage if judge else None},
        "models_failed": hub.failed,
        "config": cfg.to_dict(),
    }
    (out / "results.json").write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False))
    _write_csvs(out, payload)
    log.info("Overall score %s (%s) — %s | total %s", scores["overall"], scores["grade"], scores["verdict"], fmt_seconds(total))
    log.info("Results: %s", out / "results.json")
    return out


def _release_unneeded(hub, done_id, gpu_metrics):
    remaining = [m.id for m in gpu_metrics]
    i = remaining.index(done_id)
    later = set(remaining[i + 1:])
    need = {"embedding": {"quality.semantic_diversity", "quality.label_noise", "task.classification", "rai.robustness",
                          "rai.fairness", "rai.explainability"},
            "toxicity": set(), "toxicity_multilingual": set(), "sentiment": set(), "ner": set(),
            "nli": {"rai.safety", "rai.truthfulness", "rai.faithfulness"}, "clip": {"media.image_safety", "media.image_text_alignment", "media.image_demographics"},
            "nsfw_image": set(), "perplexity_lm": set(), "safety_guard": set()}
    for key, users in need.items():
        if key in hub._models and not (users & later):
            hub.release(key)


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
