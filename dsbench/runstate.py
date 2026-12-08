"""Run folders, configuration fingerprints, per-metric checkpoints and resume validation.

Folder layout (under run.output_dir):

    <dataset>[_<subset>][_<split>]_<task>_<sample>[_judge-<model>]_cfg-<fp>            first run of a configuration
    <dataset>..._cfg-<fp>__rerun-02, __rerun-03, ...                                    later fresh runs of the same configuration

The fingerprint covers only settings that change metric values ("significant" config). Settings that only change
speed or presentation (GPU batch sizes, memory fraction, judge concurrency, report options, log level,
metric include/exclude, scoring weights) can be changed when resuming.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import logging
import os
import re
from pathlib import Path

log = logging.getLogger("dsbench.runstate")

STATE_FILE = "state.json"
CKPT_DIR = "checkpoints"
# config keys (dotted) that do NOT change metric values -> excluded from the fingerprint
NON_SIGNIFICANT = {
    "run.output_dir", "run.log_level", "run.fail_fast", "run.name", "run.cache_dir",
    "gpu", "report", "scoring", "metrics.include", "metrics.exclude",
    "models.dtype", "models.offline_fallbacks",
    "judge.concurrency", "judge.timeout_s", "judge.retries", "judge.cache", "judge.base_url", "judge.api_key_env",
    "judge.api_version", "judge.unload_after", "judge.idle_ttl_s", "judge.max_tokens",
    "dataset.streaming", "dataset.token_env",
}


class RunConfigMismatch(RuntimeError):
    """Resuming would mix results produced under a different configuration or different data."""


class ResumeNotPossible(RuntimeError):
    pass


def _drop(d: dict, dotted: str):
    parts = dotted.split(".")
    node = d
    for p in parts[:-1]:
        node = node.get(p, {})
        if not isinstance(node, dict):
            return
    node.pop(parts[-1], None)


def significant_config(cfg) -> dict:
    d = copy.deepcopy(cfg.to_dict() if hasattr(cfg, "to_dict") else cfg)
    for k in NON_SIGNIFICANT:
        _drop(d, k)
    return d


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def config_diff(old: dict, new: dict) -> list[str]:
    a, b = _flat(old), _flat(new)
    return [f"{k}: {a.get(k)!r} -> {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def _slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-._")
    return s[:n] or "dataset"


def dataset_slug(cfg) -> str:
    d = cfg.dataset
    uri = str(d.uri or "dataset").rstrip("/")
    m = re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", uri, re.I)
    if (d.source == "aikosh" or uri.lower().startswith("aikosh")) and m:
        base = f"aikosh-{m.group(0)[:8]}"
    elif uri.startswith(("gh:", "github:")):
        spec = uri.split(":", 1)[1]
        repo = spec.split("@")[0].split(":")[0].split("/")[-1]
        sub = spec.split(":", 1)[1] if ":" in spec else ""
        base = repo + ("-" + Path(sub).name if sub else "")
    elif uri.startswith(("openml:", "kaggle:", "zenodo:")):
        base = uri.replace(":", "-").split("/")[-1]
    else:
        base = Path(uri.split("?")[0]).name or uri
        base = re.sub(r"\.(csv|tsv|parquet|pq|jsonl?|ndjson|xlsx?|zip|tar|gz|tgz|feather|arrow|xml|txt)$", "", base, flags=re.I)
        base = re.sub(r"\.(tar)$", "", base, flags=re.I)
    parts = [_slug(base)]
    if d.name:
        parts.append(_slug(d.name, 20))
    if d.split and (d.source in ("hf", "huggingface") or "/" in uri and not os.path.exists(os.path.expanduser(uri))):
        parts.append(_slug(d.split, 16))
    return "_".join(parts)


def run_basename(cfg) -> str:
    parts = []
    if cfg.run.name and cfg.run.name != "dsbench-run":
        parts.append(_slug(cfg.run.name, 30))
    parts.append(dataset_slug(cfg))
    if cfg.task.type and cfg.task.type != "auto":
        parts.append(_slug(cfg.task.type, 20))
    mr = int(cfg.sampling.max_rows or 0)
    parts.append("all" if not mr else (f"n{mr // 1000}k" if mr % 1000 == 0 and mr >= 1000 else f"n{mr}"))
    if cfg.judge.enabled:
        parts.append("judge-" + _slug(str(cfg.judge.model).split("/")[-1].replace(":", "-"), 24))
    parts.append("cfg-" + fingerprint(significant_config(cfg))[:6])
    return "_".join(parts)


def _family(out_dir: Path, base: str) -> list[Path]:
    if not out_dir.exists():
        return []
    rx = re.compile(re.escape(base) + r"(__rerun-(\d+))?$")
    fam = [p for p in out_dir.iterdir() if p.is_dir() and rx.fullmatch(p.name)]
    return sorted(fam, key=lambda p: int(rx.fullmatch(p.name).group(2) or 1))


def read_state(run_dir: Path) -> dict | None:
    f = Path(run_dir) / STATE_FILE
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except Exception:
        return None


def write_state(run_dir: Path, state: dict):
    f = Path(run_dir) / STATE_FILE
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    os.replace(tmp, f)


def allocate(cfg, resume: str | None) -> tuple[Path, dict | None]:
    """Return (run_dir, previous_state or None). Fresh runs get a new folder; resume returns an existing one."""
    out_dir = Path(cfg.run.output_dir)
    base = run_basename(cfg)
    sig = significant_config(cfg)
    if resume:
        if resume not in ("auto", "latest", "last"):
            run_dir = Path(resume)
            if not (run_dir / STATE_FILE).exists() and (out_dir / resume / STATE_FILE).exists():
                run_dir = out_dir / resume
            st = read_state(run_dir)
            if st is None:
                raise ResumeNotPossible(f"{run_dir} is not a dsbench run folder (no {STATE_FILE})")
        else:
            fam = _family(out_dir, base)
            if fam:
                run_dir = fam[-1]
            else:
                # same dataset, different configuration?  -> find the newest run of this dataset to explain the refusal
                ds = dataset_slug(cfg)
                cands = sorted([p for p in out_dir.glob(f"*{ds}*") if (p / STATE_FILE).exists()],
                               key=lambda p: (p / STATE_FILE).stat().st_mtime) if out_dir.exists() else []
                if not cands:
                    raise ResumeNotPossible(f"No previous run of this dataset found under {out_dir} - nothing to resume")
                run_dir = cands[-1]
            st = read_state(run_dir)
        diff = config_diff(st.get("significant_config", {}), sig)
        if diff:
            raise RunConfigMismatch(
                f"Refusing to resume {run_dir}: the configuration changed in ways that alter results, so continuing "
                f"would overwrite/mix the previous results:\n  - " + "\n  - ".join(diff[:25]) +
                "\nRun again WITHOUT --resume to start a new, separate run folder.")
        if st.get("status") == "completed" and not st.get("incomplete_metrics"):
            log.info("Run %s already completed; only metrics newly included by the current selection will run", run_dir)
        return run_dir, st
    fam = _family(out_dir, base)
    if not fam:
        run_dir = out_dir / base
    else:
        last = read_state(fam[-1]) or {}
        if last.get("status") not in ("completed", None):
            log.warning("The previous run %s of this configuration is '%s'. Use `--resume` to continue it instead.",
                        fam[-1].name, last.get("status"))
        rx = re.compile(r"__rerun-(\d+)$")
        nums = [int(rx.search(p.name).group(1)) for p in fam if rx.search(p.name)]
        run_dir = out_dir / f"{base}__rerun-{max(nums + [1]) + 1:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, None


def new_state(cfg, run_dir: Path) -> dict:
    return {"status": "running", "run_dir": str(run_dir), "basename": run_dir.name,
            "fingerprint": fingerprint(significant_config(cfg)), "significant_config": significant_config(cfg),
            "data_fingerprint": None, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "attempts": [], "metrics": {}, "incomplete_metrics": []}


def data_fingerprint(df) -> dict:
    import pandas as pd
    head = df.head(2000).copy()
    for c in head.columns:
        head[c] = head[c].map(lambda v: repr(v)[:400])
    h = hashlib.sha256(pd.util.hash_pandas_object(head, index=False).values.tobytes()).hexdigest()[:16]
    return {"rows": int(len(df)), "columns": [str(c) for c in df.columns], "sample_hash": h}


# ----------------------------------------------------------------------------- checkpoints

def save_checkpoint(run_dir: Path, result: dict, spans: list[dict]):
    d = Path(run_dir) / CKPT_DIR
    d.mkdir(exist_ok=True)
    f = d / f"{result['metric_id']}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"result": result, "spans": spans}, default=str))
    os.replace(tmp, f)


def load_checkpoints(run_dir: Path) -> dict[str, dict]:
    d = Path(run_dir) / CKPT_DIR
    out = {}
    if d.exists():
        for f in d.glob("*.json"):
            try:
                j = json.loads(f.read_text())
                out[j["result"]["metric_id"]] = j
            except Exception:
                log.warning("Ignoring unreadable checkpoint %s", f)
    return out
