"""Command-line interface. Every option can also be set in YAML (see `dsbench init-config`)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .config import DEFAULTS, dump_default_config, load_config

PROVIDERS = ["openai", "anthropic", "gemini", "azure_openai", "ollama", "lmstudio", "openai_compatible"]


def _bool(s: str) -> bool:
    if str(s).lower() in ("1", "true", "yes", "y", "on"):
        return True
    if str(s).lower() in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true|false, got {s!r}")


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _cfg_default(key: str):
    node = DEFAULTS
    for k in key.split("."):
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def _show(v) -> str:
    if v is None or v == [] or v == {}:
        return "none"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return ",".join(map(str, v))
    if isinstance(v, dict):
        return ",".join(f"{k}={x}" for k, x in v.items())
    return str(v)


def opt(g, short: str | None, long: str, key: str | None = None, default=None, help: str = "", **kw):  # noqa: A002
    """add_argument that always prints the effective default (from the built-in config when `key` is given).

    CLI values default to None so that YAML settings are only overridden when a flag is actually given."""
    shown = _show(_cfg_default(key)) if key else _show(default)
    if kw.get("action") == "store_true" and key is None and default is None:
        shown = "false"
    flags = ([short] if short else []) + [long]
    g.add_argument(*flags, help=f"{help} [default: {shown}]".strip(), **kw)


def _add_data_args(p: argparse.ArgumentParser, with_config: bool = True):
    g = p.add_argument_group("dataset")
    if with_config:
        opt(g, "-c", "--config", help="YAML configuration file (CLI flags override it)", default="built-in defaults")
    opt(g, "-s", "--source", "dataset.source", choices=["auto", "hf", "aikosh", "github", "kaggle", "openml", "zenodo", "url", "s3", "gcs", "fsspec", "local"],
        help="where the dataset lives")
    opt(g, "-u", "--uri", "dataset.uri", help="dataset id / URL / path (e.g. imdb, aikosh:<uuid>, gh:owner/repo@main:data, ./data.zip)")
    opt(g, "-n", "--subset", "dataset.name", dest="name", help="HF config/subset name")
    opt(g, "-S", "--split", "dataset.split", help="dataset split")
    opt(g, "-H", "--revision", "dataset.revision", help="HF revision or git ref")
    opt(g, "-f", "--format", "dataset.format", help="force a reader: csv|tsv|parquet|json|jsonl|xlsx|feather|arrow|orc|avro|xml|txt|coco|yolo|hf_disk")
    opt(g, "-F", "--files", "dataset.files", help="glob filter for files inside a repo/archive/directory")
    opt(g, "-A", "--annotations", "dataset.annotations", help="COCO annotation json for detection datasets")
    opt(g, "-K", "--card", "dataset.card_path", dest="card_path", help="dataset card / README / datasheet for transparency checks")
    opt(g, "-T", "--trust-remote-code", "dataset.trust_remote_code", type=_bool, metavar="true|false",
        help="allow executing dataset loading scripts and custom model code")
    opt(g, "-z", "--streaming", "dataset.streaming", action="store_true", default=None, help="stream HF datasets instead of downloading fully")
    opt(g, "-m", "--max-rows", "sampling.max_rows", type=int, help="sample size (0 = all rows)")
    opt(g, "-Y", "--sampling", "sampling.strategy", choices=["random", "head", "stratified"], help="sampling strategy")
    c = p.add_argument_group("columns & task (auto-inferred when omitted)")
    opt(c, "-t", "--task", "task.type", help="auto|classification|regression|llm_finetune|preference|qa|summarization|pretraining|nlp|"
                                             "image_classification|object_detection|captioning|asr|cv")
    opt(c, "-x", "--text-col", "columns.text", action="append", help="text column (repeatable)")
    opt(c, "-l", "--label-col", "columns.label", help="label column")
    opt(c, "-y", "--target-col", "columns.target", help="regression target column")
    opt(c, "-p", "--protected-col", "columns.protected", action="append", help="protected-attribute column (repeatable)")
    opt(c, "-P", "--prompt-col", "columns.prompt", help="prompt / instruction column")
    opt(c, "-R", "--response-col", "columns.response", help="response / answer column")
    opt(c, "-C", "--context-col", "columns.context", help="context / passage column")
    opt(c, "-E", "--reference-col", "columns.reference", help="reference (expected) answer column")
    opt(c, "-M", "--messages-col", "columns.messages", help="chat messages column")
    opt(c, "-i", "--image-col", "columns.image", action="append", help="image column (repeatable)")
    opt(c, "-a", "--audio-col", "columns.audio", action="append", help="audio column (repeatable)")
    opt(c, "-N", "--annotator-col", "columns.annotators", action="append", help="per-annotator label column (repeatable)")
    opt(c, "-L", "--languages", "task.languages_expected", type=_csv, help="expected languages, ISO-639-1, e.g. en,hi,ta")
    opt(c, None, "--max-seq-len", "task.max_seq_len", type=int, help="token budget for LLM fine-tuning checks")
    opt(c, None, "--tokenizer", "task.tokenizer", help="tokenizer for token statistics (defaults to the perplexity LM's)")


def _add_run_args(p: argparse.ArgumentParser, for_report: bool = False):
    m = p.add_argument_group("metrics, GPU & models")
    opt(m, "-I", "--include", "metrics.include", type=_csv, help="comma list of metric ids / dimensions / pillars / methods")
    opt(m, "-X", "--exclude", "metrics.exclude", type=_csv, help="comma list to exclude")
    opt(m, "-g", "--gpu-index", "gpu.device_index", type=int, help="CUDA device index")
    opt(m, "-G", "--no-gpu", None, action="store_true", default=None, help="force CPU")
    opt(m, "-d", "--dtype", "models.dtype", choices=["auto", "bf16", "fp16", "fp32"], help="model precision")
    opt(m, None, "--compile", "gpu.compile", action="store_true", default=None, help="torch.compile encoder models")
    opt(m, "-b", "--batch-size", "gpu.batch_size_overrides", action="append", metavar="KIND=N",
        help="override a batch size, e.g. encoder_large=512 (kinds: encoder_small, encoder_large, nli, lm, clip, vision, asr, similarity)")
    opt(m, "-e", "--embedding-model", "models.embedding", help="sentence-embedding model")
    opt(m, None, "--toxicity-model", "models.toxicity", help="toxicity classifier")
    opt(m, None, "--nli-model", "models.nli", help="NLI model (faithfulness, truthfulness, zero-shot safety)")
    opt(m, None, "--lm-model", "models.perplexity_lm", help="causal LM for perplexity / tokenizer")
    opt(m, None, "--safety-guard-model", "models.safety_guard", help="e.g. meta-llama/Llama-Guard-3-1B")
    opt(m, None, "--asr-model", "models.asr", help="transcribe audio for text metrics, e.g. openai/whisper-large-v3-turbo")
    j = p.add_argument_group("LLM judge")
    opt(j, "-j", "--judge", "judge.enabled", dest="judge_enabled", type=_bool, metavar="true|false", help="enable LLM-as-a-judge rubrics")
    opt(j, "-J", "--judge-provider", "judge.provider", choices=PROVIDERS, help="judge provider (implies --judge true)")
    opt(j, "-k", "--judge-model", "judge.model", help="judge model name")
    opt(j, "-B", "--judge-base-url", "judge.base_url", help="judge endpoint (provider default when none)")
    opt(j, None, "--judge-key-env", "judge.api_key_env", help="env var holding the judge API key (provider default when none)")
    opt(j, None, "--judge-samples", "judge.samples", type=int, help="records scored by the judge")
    opt(j, None, "--judge-concurrency", "judge.concurrency", type=int, help="parallel judge requests")
    opt(j, "-v", "--judge-votes", "judge.votes", type=int, help="judge votes per record (>1 adds a self-consistency estimate)")
    r = p.add_argument_group("report")
    opt(r, "-r", "--report", "report.mode", dest="report_mode", choices=["executive", "detailed", "both", "none"], help="which PDF reports to build")
    opt(r, "-w", "--report-llm", "report.llm.enabled", dest="report_llm_enabled", type=_bool, metavar="true|false",
        help="write the report narrative with an LLM (template text otherwise)")
    opt(r, "-W", "--report-llm-provider", "report.llm.provider", choices=PROVIDERS, help="narrative LLM provider (implies --report-llm true)")
    opt(r, "-V", "--report-llm-model", "report.llm.model", help="narrative LLM model")
    opt(r, None, "--report-llm-base-url", "report.llm.base_url", help="narrative LLM endpoint")
    opt(r, None, "--report-llm-key-env", "report.llm.api_key_env", help="env var holding the narrative LLM API key")
    opt(r, None, "--organization", "report.organization", help="organisation shown on the reports")
    opt(r, None, "--author", "report.author", help="author shown on the reports")
    o = p.add_argument_group("run control")
    if for_report:
        opt(o, "-o", "--output-dir", None, default="the run folder", help="where to write the reports")
        opt(o, "-q", "--log-level", "run.log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="console/log verbosity")
        opt(o, "-D", "--set", None, action="append", metavar="KEY=VALUE", default=None, help="dotted override of any config key (repeatable)")
        return
    opt(o, "-o", "--output-dir", "run.output_dir", help="parent folder that holds the run folders")
    opt(o, "-O", "--run-name", "run.name", help="optional prefix for the run folder name")
    opt(o, "-U", "--resume", None, nargs="?", const="auto", metavar="RUN_DIR", default="off (new run folder)",
        help="continue an aborted/failed run: reuse finished metrics, recompute failed/OOM ones. "
             "Without RUN_DIR the latest run of the same configuration is used; refuses if the configuration changed significantly")
    opt(o, "-Q", "--seed", "run.seed", type=int, help="random seed")
    opt(o, "-Z", "--fail-fast", "run.fail_fast", action="store_true", default=None, help="stop at the first metric error")
    opt(o, "-q", "--log-level", "run.log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="console/log verbosity")
    opt(o, "-D", "--set", None, action="append", metavar="KEY=VALUE", default=None,
        help="dotted override of ANY config key, e.g. -D gpu.memory_fraction=0.6 (repeatable)")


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
    out = run_benchmark(cfg, resume=a.resume if a.resume and not str(a.resume).startswith("off") else None)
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
    ov = _overrides(a)
    ov.get("run", {}).pop("output_dir", None)
    cfg = load_config(None, deep_merge(base, ov), a.set)
    _setup_logging(cfg.run.log_level)
    from .report import build_reports
    out = None if not a.output_dir or str(a.output_dir) == "the run folder" else Path(a.output_dir)
    for f in build_reports(Path(a.results), cfg, out_dir=out):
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
    fmt = lambda prog: argparse.HelpFormatter(prog, max_help_position=34, width=130)  # noqa: E731
    p = sub.add_parser("run", help="run the benchmark (and generate reports)", formatter_class=fmt,
                       epilog="Every option can also be set in YAML (see `dsbench init-config`); flags override YAML and -D overrides both. "
                              "Options without a one-letter form can be set with -D <yaml.key>=<value>.")
    _add_data_args(p)
    _add_run_args(p)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="(re)generate executive summary / detailed report from results.json", formatter_class=fmt)
    p.add_argument("results", help="path to a run's results.json")
    opt(p, "-c", "--config", default="the run's stored config", help="YAML whose `report:` section overrides the stored one")
    _add_run_args(p, for_report=True)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("inspect", help="load a dataset and show inferred roles / task", formatter_class=fmt)
    _add_data_args(p)
    opt(p, "-D", "--set", None, action="append", metavar="KEY=VALUE", default=None, help="dotted override of any config key")
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("list-metrics", help="list all registered metrics", formatter_class=fmt)
    opt(p, "-k", "--markdown", None, action="store_true", help="print a markdown table")
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("init-config", help="write the full default YAML configuration", formatter_class=fmt)
    opt(p, "-o", "--output", None, default="stdout", help="file to write")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("prefetch", help="download all configured models for offline use", formatter_class=fmt)
    opt(p, "-c", "--config", default="built-in defaults", help="YAML configuration whose models to download")
    opt(p, "-D", "--set", None, action="append", metavar="KEY=VALUE", default=None, help="dotted override of any config key")
    p.set_defaults(fn=cmd_prefetch)
    p = sub.add_parser("env", help="show GPU / driver / CUDA / library status")
    p.set_defaults(fn=cmd_env)
    a = ap.parse_args(argv)
    from .runner import RunAborted
    from .runstate import ResumeNotPossible, RunConfigMismatch
    try:
        return a.fn(a)
    except RunConfigMismatch as e:
        print(f"\n✗ {e}", file=sys.stderr)
        return 3
    except ResumeNotPossible as e:
        print(f"\n✗ Cannot resume: {e}", file=sys.stderr)
        return 4
    except RunAborted as e:
        print(f"\n✗ {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n✗ Interrupted.", file=sys.stderr)
        return 130
