"""Command-line interface. Every option can also be set in YAML (see `dsbench init-config`)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .config import dump_default_config, load_config


def _bool(s: str) -> bool:
    if str(s).lower() in ("1", "true", "yes", "y", "on"):
        return True
    if str(s).lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true|false, got {s!r}")


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _add_data_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("dataset")
    g.add_argument("-c", "--config", help="YAML configuration file")
    g.add_argument("--source", choices=["auto", "hf", "aikosh", "github", "kaggle", "openml", "zenodo", "url", "s3", "gcs", "fsspec", "local"])
    g.add_argument("--uri", help="dataset id / URL / path (e.g. imdb, aikosh:<uuid>, gh:owner/repo@main:data, ./data.zip)")
    g.add_argument("--subset", dest="name", help="HF config/subset name")
    g.add_argument("--split")
    g.add_argument("--revision")
    g.add_argument("--format", help="force a reader: csv|tsv|parquet|json|jsonl|xlsx|feather|arrow|orc|avro|xml|txt|coco|yolo|hf_disk")
    g.add_argument("--files", help="glob filter for files inside a repo/archive/directory")
    g.add_argument("--annotations", help="COCO annotation json for detection datasets")
    g.add_argument("--card", dest="card_path", help="dataset card / README / datasheet path for transparency checks")
    g.add_argument("--trust-remote-code", type=_bool, metavar="true|false",
                   help="allow executing dataset loading scripts and custom model code (default false)")
    g.add_argument("--streaming", action="store_true", help="stream HF datasets instead of downloading fully")
    g.add_argument("--max-rows", type=int, help="sample size (0 = all rows)")
    g.add_argument("--sampling", choices=["random", "head", "stratified"])
    c = p.add_argument_group("columns & task")
    c.add_argument("--task", help="auto|classification|regression|llm_finetune|preference|qa|summarization|pretraining|nlp|"
                                  "image_classification|object_detection|captioning|asr|cv")
    c.add_argument("--text-col", action="append")
    c.add_argument("--label-col")
    c.add_argument("--target-col")
    c.add_argument("--protected-col", action="append")
    c.add_argument("--prompt-col")
    c.add_argument("--response-col")
    c.add_argument("--context-col")
    c.add_argument("--reference-col")
    c.add_argument("--messages-col")
    c.add_argument("--image-col", action="append")
    c.add_argument("--audio-col", action="append")
    c.add_argument("--annotator-col", action="append", help="per-annotator label columns (inter-annotator agreement)")
    c.add_argument("--languages", type=_csv, help="expected languages, ISO-639-1, e.g. en,hi,ta")
    c.add_argument("--max-seq-len", type=int)
    c.add_argument("--tokenizer")


def _add_run_args(p: argparse.ArgumentParser):
    m = p.add_argument_group("metrics, GPU & models")
    m.add_argument("--include", type=_csv, help="comma list of metric ids / dimensions / pillars (default all)")
    m.add_argument("--exclude", type=_csv)
    m.add_argument("--gpu-index", type=int)
    m.add_argument("--no-gpu", action="store_true")
    m.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"])
    m.add_argument("--compile", action="store_true", help="torch.compile encoder models")
    m.add_argument("--batch-size", action="append", metavar="KIND=N", help="override batch size, e.g. encoder_large=512")
    m.add_argument("--embedding-model")
    m.add_argument("--toxicity-model")
    m.add_argument("--nli-model")
    m.add_argument("--lm-model", help="causal LM for perplexity/tokenizer")
    m.add_argument("--safety-guard-model", help="e.g. meta-llama/Llama-Guard-3-1B")
    m.add_argument("--asr-model", help="transcribe audio for text metrics, e.g. openai/whisper-large-v3-turbo")
    j = p.add_argument_group("LLM judge")
    j.add_argument("--judge", dest="judge_enabled", type=_bool, metavar="true|false")
    j.add_argument("--judge-provider", choices=["openai", "anthropic", "gemini", "azure_openai", "ollama", "lmstudio", "openai_compatible"])
    j.add_argument("--judge-model")
    j.add_argument("--judge-base-url")
    j.add_argument("--judge-key-env", help="name of env var holding the API key")
    j.add_argument("--judge-samples", type=int)
    j.add_argument("--judge-concurrency", type=int)
    j.add_argument("--judge-votes", type=int)
    r = p.add_argument_group("report")
    r.add_argument("--report", dest="report_mode", choices=["executive", "detailed", "both", "none"])
    r.add_argument("--report-llm", dest="report_llm_enabled", type=_bool, metavar="true|false")
    r.add_argument("--report-llm-provider", choices=["openai", "anthropic", "gemini", "azure_openai", "ollama", "lmstudio", "openai_compatible"])
    r.add_argument("--report-llm-model")
    r.add_argument("--report-llm-base-url")
    r.add_argument("--report-llm-key-env")
    r.add_argument("--organization")
    r.add_argument("--author")
    o = p.add_argument_group("run")
    o.add_argument("--output-dir")
    o.add_argument("--run-name")
    o.add_argument("--seed", type=int)
    o.add_argument("--fail-fast", action="store_true")
    o.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    o.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override, e.g. models.dtype=fp16")


def _overrides(a: argparse.Namespace) -> dict:
    o: dict = {}

    def put(path, val):
        if val is None or val is False and path not in ("dataset.trust_remote_code", "judge.enabled", "report.llm.enabled"):
            return
        node = o
        ks = path.split(".")
        for k in ks[:-1]:
            node = node.setdefault(k, {})
        node[ks[-1]] = val

    g = lambda k: getattr(a, k, None)  # noqa: E731
    for k in ("source", "uri", "name", "split", "revision", "format", "files", "annotations", "card_path"):
        put(f"dataset.{k}", g(k))
    if g("trust_remote_code") is not None:
        put("dataset.trust_remote_code", g("trust_remote_code"))
        put("models.trust_remote_code", g("trust_remote_code"))
    put("dataset.streaming", True if g("streaming") else None)
    put("sampling.max_rows", g("max_rows"))
    put("sampling.strategy", g("sampling"))
    put("task.type", g("task"))
    put("task.languages_expected", g("languages"))
    put("task.max_seq_len", g("max_seq_len"))
    put("task.tokenizer", g("tokenizer"))
    for flag, key in (("text_col", "text"), ("protected_col", "protected"), ("image_col", "image"), ("audio_col", "audio"),
                      ("annotator_col", "annotators")):
        put(f"columns.{key}", g(flag))
    for flag, key in (("label_col", "label"), ("target_col", "target"), ("prompt_col", "prompt"), ("response_col", "response"),
                      ("context_col", "context"), ("reference_col", "reference"), ("messages_col", "messages")):
        put(f"columns.{key}", g(flag))
    put("metrics.include", g("include"))
    put("metrics.exclude", g("exclude"))
    put("gpu.device_index", g("gpu_index"))
    if g("no_gpu"):
        o.setdefault("gpu", {})["enabled"] = False
    put("models.dtype", g("dtype"))
    put("gpu.compile", True if g("compile") else None)
    if g("batch_size"):
        o.setdefault("gpu", {})["batch_size_overrides"] = {k: int(v) for k, v in (s.split("=") for s in g("batch_size"))}
    for flag, key in (("embedding_model", "embedding"), ("toxicity_model", "toxicity"), ("nli_model", "nli"),
                      ("lm_model", "perplexity_lm"), ("safety_guard_model", "safety_guard"), ("asr_model", "asr")):
        put(f"models.{key}", g(flag))
    if g("judge_enabled") is not None:
        put("judge.enabled", g("judge_enabled"))
    elif g("judge_provider") or g("judge_model"):
        put("judge.enabled", True)
    for flag, key in (("judge_provider", "provider"), ("judge_model", "model"), ("judge_base_url", "base_url"),
                      ("judge_key_env", "api_key_env"), ("judge_samples", "samples"), ("judge_concurrency", "concurrency"),
                      ("judge_votes", "votes")):
        put(f"judge.{key}", g(flag))
    put("report.mode", g("report_mode"))
    if g("report_llm_enabled") is not None:
        put("report.llm.enabled", g("report_llm_enabled"))
    elif g("report_llm_provider") or g("report_llm_model"):
        put("report.llm.enabled", True)
    for flag, key in (("report_llm_provider", "provider"), ("report_llm_model", "model"), ("report_llm_base_url", "base_url"),
                      ("report_llm_key_env", "api_key_env")):
        put(f"report.llm.{key}", g(flag))
    put("report.organization", g("organization"))
    put("report.author", g("author"))
    put("run.output_dir", g("output_dir"))
    put("run.name", g("run_name"))
    put("run.seed", g("seed"))
    put("run.fail_fast", True if g("fail_fast") else None)
    put("run.log_level", g("log_level"))
    return o


def _setup_logging(level: str):
    try:
        from rich.logging import RichHandler
        logging.basicConfig(level=level, format="%(message)s", datefmt="%H:%M:%S",
                            handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=False)])
    except ImportError:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("fontTools", "fontTools.subset", "weasyprint.fonts", "httpx", "urllib3", "filelock", "huggingface_hub", "datasets", "fontTools", "weasyprint", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")


def cmd_run(a):
    cfg = load_config(a.config, _overrides(a), a.set)
    _setup_logging(cfg.run.log_level)
    from .report import build_reports
    from .runner import run_benchmark
    out = run_benchmark(cfg)
    if cfg.report.mode != "none":
        files = build_reports(out / "results.json", cfg)
        for f in files:
            logging.getLogger("dsbench").info("Report: %s", f)
    print(str(out))
    return 0


def cmd_report(a):
    import yaml

    from .config import deep_merge
    res = json.loads(Path(a.results).read_text())
    base = res.get("config") or {}
    if a.config:
        user = yaml.safe_load(Path(a.config).read_text()) or {}
        base = deep_merge(base, {"report": user.get("report", {})})
    cfg = load_config(None, deep_merge(base, _overrides(a)), a.set)
    _setup_logging(cfg.run.log_level)
    from .report import build_reports
    for f in build_reports(Path(a.results), cfg, out_dir=Path(a.out) if a.out else None):
        print(f)
    return 0


def cmd_list(a):
    from .metrics import REGISTRY
    rows = [(m.id, m().pillar, m.dimension, m.method, m.lane, m.name) for m in REGISTRY]
    if a.markdown:
        print("| metric id | pillar | dimension | method | lane | name |\n|---|---|---|---|---|---|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        for r in rows:
            print(f"{r[0]:<34} {r[1]:<15} {r[2]:<22} {r[3]:<10} {r[4]:<6} {r[5]}")
    return 0


def cmd_init(a):
    txt = dump_default_config()
    if a.output:
        Path(a.output).write_text(txt)
        print(a.output)
    else:
        sys.stdout.write(txt)
    return 0


def cmd_env(a):
    cfg = load_config(None, {}, [])
    _setup_logging("WARNING")
    from .gpu import GPUManager
    info = GPUManager(cfg).info()
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["cudnn"] = torch.backends.cudnn.version()
        info["bf16_supported"] = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except ImportError:
        info["torch"] = "NOT INSTALLED"
    for mod in ("transformers", "datasets", "weasyprint", "fasttext", "lingua", "presidio_analyzer", "aikosh", "kagglehub"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "installed")
        except Exception:
            info[mod] = "-"
    print(json.dumps(info, indent=2))
    return 0


def cmd_prefetch(a):
    """Download every configured model (and the GlotLID language-ID model) into the HF cache for offline runs."""
    cfg = load_config(a.config, {}, a.set)
    _setup_logging("INFO")
    from huggingface_hub import hf_hub_download, snapshot_download
    ids = [v for k, v in cfg.models.items() if isinstance(v, str) and "/" in v and k not in ("dtype",)]
    if cfg.task.tokenizer:
        ids.append(cfg.task.tokenizer)
    for mid in dict.fromkeys(ids):
        try:
            p = snapshot_download(mid, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.py", "*.bin"]
                                  if "whisper" not in mid else None)
            print(f"ok   {mid} -> {p}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {mid}: {str(e)[:160]}")
    try:
        print("ok   cis-lmu/glotlid ->", hf_hub_download("cis-lmu/glotlid", "model.bin"))
    except Exception as e:  # noqa: BLE001
        print("FAIL cis-lmu/glotlid:", str(e)[:160])
    return 0


def cmd_inspect(a):
    cfg = load_config(a.config, _overrides(a), a.set)
    _setup_logging(cfg.run.log_level)
    from .data import load_dataset
    ds = load_dataset(cfg)
    print(json.dumps(ds.summary(), indent=2, default=str))
    print(ds.df.head(5).to_string(max_colwidth=60))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dsbench", description=__doc__.split(".")[0] + ". Dataset benchmarking for responsible, task-fit AI.")
    ap.add_argument("--version", action="version", version=f"dsbench {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run the benchmark (and generate reports)")
    _add_data_args(p)
    _add_run_args(p)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="(re)generate executive summary / detailed report from results.json")
    p.add_argument("results")
    p.add_argument("--out")
    p.add_argument("-c", "--config", help="YAML whose `report:` section overrides the stored one")
    _add_run_args(p)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("inspect", help="load a dataset and show inferred roles / task")
    _add_data_args(p)
    p.add_argument("--set", action="append", default=[])
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("list-metrics", help="list all registered metrics")
    p.add_argument("--markdown", action="store_true")
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("init-config", help="write the full default YAML configuration")
    p.add_argument("-o", "--output")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("prefetch", help="download all configured models for offline use")
    p.add_argument("-c", "--config")
    p.add_argument("--set", action="append", default=[])
    p.set_defaults(fn=cmd_prefetch)
    p = sub.add_parser("env", help="show GPU / driver / CUDA / library status")
    p.set_defaults(fn=cmd_env)
    a = ap.parse_args(argv)
    return a.fn(a)
