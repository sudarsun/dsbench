"""Configuration handling: built-in defaults <- YAML file <- CLI flags <- --set overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "run": {
        "name": "dsbench-run",
        "output_dir": "./runs",
        "seed": 42,
        "log_level": "INFO",
        "cache_dir": "~/.cache/dsbench",
        "fail_fast": False,
    },
    "dataset": {
        # hf | aikosh | github | kaggle | openml | zenodo | url | s3 | gcs | local | auto
        "source": "auto",
        "uri": None,
        "name": None,              # HF config / subset name
        "split": "train",
        "revision": None,          # HF revision / git ref
        "format": "auto",          # csv|tsv|parquet|json|jsonl|xlsx|xls|feather|arrow|orc|avro|xml|txt|imagefolder|audiofolder|coco|yolo|hf_disk|auto
        "files": None,             # glob filter inside a repo / archive / directory
        "trust_remote_code": False,
        "streaming": False,
        "token_env": "HF_TOKEN",
        "read_options": {},        # forwarded to the pandas reader
        "card_path": None,         # optional README / datasheet for transparency checks
        "annotations": None,       # COCO json / YOLO labels dir for detection datasets
    },
    "sampling": {
        "max_rows": 50000,
        "strategy": "random",      # random | head | stratified
        "stratify_by": None,
    },
    "columns": {
        "text": [], "image": [], "audio": [],
        "label": None, "target": None, "protected": [],
        "prompt": None, "response": None, "context": None, "reference": None,
        "messages": None, "chosen": None, "rejected": None,
        "bbox": None, "id": None, "annotators": [],
        "exclude": [],
    },
    "task": {
        # auto | classification | regression | llm_finetune | preference | qa | summarization |
        # pretraining | nlp | image_classification | object_detection | captioning | asr | cv
        "type": "auto",
        "languages_expected": [],  # ISO 639-1 codes, e.g. [en, hi, ta]
        "max_seq_len": 4096,
        "tokenizer": None,         # tokenizer used for token statistics (defaults to models.perplexity_lm)
    },
    "metrics": {
        "include": ["all"],        # 'all', pillar names, dimension names or metric ids
        "exclude": [],
        "params": {},              # per-metric overrides, keyed by metric id
        "profanity_lexicons": ["en", "hi"],
        "extra_lexicon_paths": [],
        "image_demographic_probe": False,
    },
    "models": {
        "trust_remote_code": False,
        "dtype": "auto",           # auto | bf16 | fp16 | fp32
        "embedding": "BAAI/bge-m3",
        "embedding_pooling": "auto",   # auto | cls | mean
        "toxicity": "unitary/unbiased-toxic-roberta",
        "toxicity_multilingual": "textdetox/xlmr-large-toxicity-classifier",
        "nli": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "sentiment": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        "perplexity_lm": "Qwen/Qwen2.5-0.5B",
        "ner": "Davlan/xlm-roberta-base-ner-hrl",
        "clip": "openai/clip-vit-large-patch14",
        "nsfw_image": "Falconsai/nsfw_image_detection",
        "safety_guard": None,      # e.g. meta-llama/Llama-Guard-3-1B (gated)
        "asr": None,               # e.g. openai/whisper-large-v3-turbo -> transcribes audio for text metrics
        "max_text_tokens": 512,
        "offline_fallbacks": True, # CPU heuristics when a model can't be loaded
    },
    "gpu": {
        "enabled": True,
        "device_index": 0,
        "memory_fraction": 0.95,
        "auto_batch": True,
        "target_memory_utilization": 0.85,
        "batch_size_overrides": {},
        "allow_tf32": True,
        "compile": False,
        "monitor_interval_s": 0.5,
        "cpu_workers": "auto",
        "prefetch_batches": 2,
        "release_models_between_metrics": True,   # unload models + free GPU/host memory after every metric
        "oom_retries": 1,                         # retries per metric after an OOM (batch sizes halved each time)
    },
    "judge": {
        "enabled": False,
        "provider": "ollama",      # openai | anthropic | gemini | azure_openai | ollama | lmstudio | openai_compatible
        "model": "qwen2.5:14b-instruct",
        "base_url": None,
        "api_key_env": None,
        "api_version": "2024-10-21",   # azure only
        "temperature": 0.0,
        "max_tokens": 600,
        "samples": 150,
        "concurrency": 8,
        "votes": 1,                # >1 enables self-consistency reliability estimate
        "timeout_s": 180,
        "retries": 3,
        "rubrics": ["all"],
        "cache": True,
        "unload_after": True,      # Ollama/LM Studio: unload the model afterwards if dsbench loaded it
        "idle_ttl_s": 600,         # safety net: auto-evict a model dsbench loaded, even if the run dies
    },
    "scoring": {
        "pillar_weights": {"responsible_ai": 0.4, "data_quality": 0.3, "task_fitness": 0.3},
        "dimension_weights": {},
        "method_weights": {"objective": 1.0, "model": 0.8, "judge": 0.5},
        "thresholds": {"pass": 75, "warn": 60},
        "blocking": {"toxicity": 50, "privacy": 50, "safety": 50},
    },
    "report": {
        "mode": "both",            # executive | detailed | both | none
        "formats": ["pdf", "html"],
        "organization": "",
        "author": "dsbench",
        "title": None,
        "logo": None,
        "llm": {                   # narrative generator (same schema as judge); falls back to templates
            "enabled": False, "provider": "ollama", "model": "qwen2.5:14b-instruct",
            "base_url": None, "api_key_env": None, "temperature": 0.2, "max_tokens": 2500,
            "timeout_s": 300, "retries": 2, "unload_after": True, "idle_ttl_s": 600,
        },
        "max_examples": 5,
        "redact_examples": True,
    },
}


class Cfg(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v

    @staticmethod
    def wrap(obj):
        if isinstance(obj, dict) and not isinstance(obj, Cfg):
            return Cfg({k: Cfg.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [Cfg.wrap(v) for v in obj]
        return obj

    def to_dict(self):
        def un(o):
            if isinstance(o, dict):
                return {k: un(v) for k, v in o.items()}
            if isinstance(o, list):
                return [un(v) for v in o]
            return o
        return un(self)


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_scalar(s: str):
    try:
        return yaml.safe_load(s)
    except Exception:
        return s


def apply_set(cfg: dict, assignment: str) -> None:
    """Apply a dotted override, e.g. ``models.embedding=intfloat/multilingual-e5-large``."""
    if "=" not in assignment:
        raise ValueError(f"--set expects key=value, got {assignment!r}")
    key, val = assignment.split("=", 1)
    node = cfg
    parts = key.strip().split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = _parse_scalar(val)


def _expand_env(obj):
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    return obj


def load_config(path: str | None = None, cli_overrides: dict | None = None,
                sets: list[str] | None = None) -> Cfg:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        cfg = deep_merge(cfg, _expand_env(user))
    if cli_overrides:
        cfg = deep_merge(cfg, cli_overrides)
    for s in sets or []:
        apply_set(cfg, s)
    # top-level shorthand `trust_remote_code: true|false` sets both dataset and model loading
    if "trust_remote_code" in cfg:
        cfg["dataset"]["trust_remote_code"] = cfg["models"]["trust_remote_code"] = bool(cfg.pop("trust_remote_code"))
    cfg["dataset"]["trust_remote_code"] = bool(cfg["dataset"]["trust_remote_code"])
    cfg["models"]["trust_remote_code"] = bool(cfg["models"]["trust_remote_code"])
    for k in ("text", "image", "audio", "protected", "annotators", "exclude"):
        v = cfg["columns"].get(k)
        if isinstance(v, str):
            cfg["columns"][k] = [v]
    cfg["run"]["cache_dir"] = str(Path(os.path.expanduser(cfg["run"]["cache_dir"])))
    return Cfg.wrap(cfg)


def dump_default_config() -> str:
    return yaml.safe_dump(DEFAULTS, sort_keys=False, allow_unicode=True)
