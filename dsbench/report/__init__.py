"""Executive summary (exactly one page) and detailed report: HTML via Jinja2 → PDF via WeasyPrint."""
from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import __version__
from ..scoring import DIM_LABEL, PILLAR_LABEL
from ..timing import fmt_seconds
from . import charts
from .narrative import DIM_TEXT, REMEDIATION, llm_narrative

log = logging.getLogger("dsbench.report")
TPL = Path(__file__).parent / "templates"
STATUS_TXT = {"pass": "Pass", "warn": "Warn", "fail": "Fail", "n/a": "n/a"}
TASK_LABEL = {"llm_finetune": "LLM fine-tuning", "qa": "Question answering", "preference": "Preference / RLHF",
              "classification": "Classification", "regression": "Regression", "pretraining": "Pre-training corpus",
              "object_detection": "Object detection", "image_classification": "Image classification", "captioning": "Image captioning",
              "asr": "Speech recognition", "summarization": "Summarisation", "cv": "Computer vision", "nlp": "NLP",
              "tabular_profile": "Tabular profiling", "audio": "Audio", "audio_classification": "Audio classification"}


def _fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if 0 < abs(v) < 1 or v == 0:
            return f"{v:.4f}".rstrip("0").rstrip(".") if v else "0"
        return f"{v:,.2f}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, (list, dict)):
        s = json.dumps(v, ensure_ascii=False, default=str)
        return s if len(s) < 120 else s[:117] + "…"
    return str(v)


def _ex(e: dict) -> str:
    return " · ".join(f"{k}: {v}" for k, v in e.items())


def _env():
    env = Environment(loader=FileSystemLoader(str(TPL)), autoescape=select_autoescape(["html", "j2"]))
    return env


def _context(res: dict, cfg, n: dict) -> dict:
    s = res["scores"]
    ds = dict(res["dataset"])
    th = cfg.scoring.thresholds
    ds["uri_short"] = (str(ds.get("uri", "dataset")).split("/")[-1] or ds.get("uri"))[:60]
    ds["task_label"] = TASK_LABEL.get(ds.get("task"), str(ds.get("task", "")).replace("_", " ").title())
    ds["rows_fmt"] = f"{ds.get('rows', 0):,}"
    dims = []
    for d, v in s["dimensions"].items():
        dims.append({**v, "label": v["label"] + (" ‡" if v.get("judge_only") else ""), "status_txt": STATUS_TXT[v["status"]],
                     "pillar_label": PILLAR_LABEL.get(v["pillar"], v["pillar"])})
    pillars = [{**v, "status_txt": STATUS_TXT.get(v["status"], "n/a")} for v in s["pillars"].values()]
    env = res.get("environment", {})
    env_short = f"{env.get('name', 'CPU')} ({env.get('memory_gb', 0)} GB)" if env.get("cuda") else "CPU only"
    title = cfg.report.title or f"{ds['uri_short']} — dataset benchmark"
    return {"s": s, "ds": ds, "n": n, "th": th, "dims": dims, "pillars": pillars, "env": env, "env_short": env_short,
            "title": title, "org": cfg.report.organization or "", "author": cfg.report.author,
            "date": dt.datetime.fromisoformat(res["run"]["finished"]).strftime("%d %b %Y %H:%M"),
            "runtime": fmt_seconds(res["run"]["total_seconds"]), "cov": s["coverage"], "version": __version__,
            "footer_left": f"{title} · dsbench {__version__}".replace('"', "'")}


def _render(template: str, ctx: dict) -> str:
    env = _env()
    css = Environment(autoescape=False).from_string((TPL / "style.css").read_text()).render(**ctx)
    return env.get_template(template).render(css=css, **ctx)


def _pdf(html: str, path: Path) -> int:
    from weasyprint import HTML
    doc = HTML(string=html, base_url=str(TPL)).render()
    doc.write_pdf(str(path))
    return len(doc.pages)


def build_executive(res: dict, cfg, n: dict, out: Path) -> list[Path]:
    ctx = _context(res, cfg, n)
    files = []
    # progressively compact until it fits on exactly one page
    for attempt, (bar_h, mf, mr, compact) in enumerate([(0.20, 6, 5, False), (0.16, 5, 4, False), (0.13, 5, 4, True), (0.10, 4, 3, True), (0.08, 3, 3, True)]):
        ctx.update(dim_chart=charts.dimension_bars(ctx["dims"], width=3.9, bar_h=bar_h, thresholds=(ctx["th"]["pass"], ctx["th"]["warn"])),
                   max_findings=mf, max_recs=mr, compact=compact)
        html = _render("executive.html.j2", ctx)
        pdf = out / "executive_summary.pdf"
        if "pdf" in cfg.report.formats:
            pages = _pdf(html, pdf)
            if pages == 1 or attempt == 4:
                files.append(pdf)
                if pages > 1:
                    log.warning("Executive summary is %d pages even in compact mode", pages)
                break
        else:
            break
    if "html" in cfg.report.formats:
        (out / "executive_summary.html").write_text(html, encoding="utf-8")
        files.append(out / "executive_summary.html")
    return files


def _metric_rows(res, dim, cfg):
    from ..metrics import REGISTRY
    refs = {c.id: c.references for c in REGISTRY}
    rows = []
    for r in res["results"]:
        if r["dimension"] != dim or r["status"] != "ok":
            continue
        kv = [(k.replace("_", " "), _fmt(v)) for k, v in r["values"].items() if v is not None and v != [] and v != {}][:16]
        tables = []
        for tname, trows in (r.get("tables") or {}).items():
            if not trows:
                continue
            cols = list(trows[0].keys())[:7]
            tables.append({"title": tname.replace("_", " ").capitalize(), "cols": cols,
                           "rows": [{c: (_fmt(x.get(c)) if not isinstance(x.get(c), (int, float)) or isinstance(x.get(c), bool) else x.get(c)) for c in cols} for x in trows[:14]]})
        chart = ""
        if r["metric_id"] == "rai.language" and r["tables"].get("languages"):
            t = r["tables"]["languages"]
            chart = charts.simple_hbar([x["language"] for x in t], [x["pct"] for x in t], unit="%", max_items=12)
        elif r["metric_id"] == "quality.class_balance" and r["tables"].get("label_distribution"):
            t = r["tables"]["label_distribution"]
            chart = charts.simple_hbar([x["label"] for x in t], [x["pct"] for x in t], unit="%", max_items=15)
        ex = [_ex(e) for e in (r.get("examples") or [])[: int(cfg.report.max_examples)]]
        rows.append({"name": r["name"], "method": r["method"], "backend": r["backend"], "score": None if r["score"] is None else round(r["score"], 1),
                     "time": fmt_seconds(r["seconds"]), "description": r["description"] + (f" [{refs.get(r['metric_id'])}]" if refs.get(r["metric_id"]) else ""),
                     "kv": kv, "tables": tables, "chart": chart, "examples": ex, "notes": r["notes"]})
    return rows


def build_detailed(res: dict, cfg, n: dict, out: Path) -> list[Path]:
    ctx = _context(res, cfg, n)
    s = res["scores"]
    ctx["dim_chart"] = charts.dimension_bars(ctx["dims"], width=6.2, bar_h=0.17, thresholds=(ctx["th"]["pass"], ctx["th"]["warn"]))
    ctx["dims_sorted"] = sorted(ctx["dims"], key=lambda d: (d["pillar"], -d["score"]))
    ds = res["dataset"]
    ctx["ds_profile"] = [(k, _fmt(v)) for k, v in [
        ("Identifier / URI", ds.get("uri")), ("Source", ds.get("source")), ("Format", ds.get("format")),
        ("Rows benchmarked", ds.get("rows")), ("Total rows", ds.get("total_rows")), ("Columns", ds.get("columns_count", len(ds.get("columns", [])))),
        ("Modalities", ", ".join(ds.get("modalities", []))), ("Task", ctx["ds"]["task_label"]),
        ("Dataset card available", ds.get("card_available")), ("Files", ds.get("file_counts")),
        ("trust_remote_code", res["config"]["dataset"].get("trust_remote_code"))] if v is not None]
    ctx["roles"] = [(k, ", ".join(v) if isinstance(v, list) else str(v)) for k, v in (ds.get("roles") or {}).items()]
    ctx["card_excerpt"] = ds.get("card_excerpt", "")[:1500]
    sc = cfg.scoring
    ctx["mw"] = ", ".join(f"{k} {v}" for k, v in sc.method_weights.items())
    ctx["pw"] = ", ".join(f"{PILLAR_LABEL[k]} {v}" for k, v in sc.pillar_weights.items())
    ctx["blocking_limits"] = ", ".join(f"{DIM_LABEL.get(k, k)} < {v}" for k, v in (sc.blocking or {}).items())
    ctx["cfg_sampling"] = f"{cfg.sampling.max_rows:,}" if cfg.sampling.max_rows else "all"
    j = res.get("judge") or {}
    ctx["judge_desc"] = f"{j.get('model')} on {cfg.judge.samples} sampled records" if j.get("enabled") else "disabled"
    secs = []
    for pk in ("responsible_ai", "data_quality", "task_fitness"):
        p = s["pillars"][pk]
        dl = []
        for d in p["dimensions"]:
            v = s["dimensions"][d]
            dl.append({**v, "status_txt": STATUS_TXT[v["status"]], "what": DIM_TEXT.get(d, ""),
                       "commentary": n["dimension_commentary"].get(d, ""), "metric_rows": _metric_rows(res, d, cfg)})
        if dl:
            secs.append({"key": pk, "label": PILLAR_LABEL[pk], "score": p["score"], "dims": dl})
    ctx["pillar_sections"] = secs
    ctx["remediation"] = [{"label": DIM_LABEL.get(d, d), "score": v["score"], "action": REMEDIATION.get(d, "")}
                          for d, v in sorted(s["dimensions"].items(), key=lambda kv: kv[1]["score"]) if v["score"] < cfg.scoring.thresholds["pass"]]
    # timing
    spans = res["timings"]

    def gp(t, k, fmt):
        return fmt.format(t[k]) if t.get(k) is not None else "–"
    ctx["stage_rows"] = [{"name": t["name"], "time": fmt_seconds(t["seconds"]),
                          "util": f"{gp(t, 'gpu_util_avg', '{:.0f}%')} / {gp(t, 'gpu_util_peak', '{:.0f}%')}",
                          "mem": gp(t, "gpu_mem_used_peak_gb", "{:.1f} GB")}
                         for t in spans if t["category"] in ("total", "stage", "lane", "preprocess", "shared")]
    mspans = [t for t in spans if t["category"].startswith("metric:")]
    by_status = {r["metric_id"]: r["status"] for r in res["results"]}
    ctx["metric_rows"] = [{"name": t["name"], "lane": t["category"].split(":")[1], "status": by_status.get(t["name"], ""),
                           "time": fmt_seconds(t["seconds"]),
                           "util": f"{gp(t, 'gpu_util_avg', '{:.0f}%')} / {gp(t, 'gpu_util_peak', '{:.0f}%')}",
                           "mem": gp(t, "gpu_mem_used_peak_gb", "{:.1f} GB"), "power": gp(t, "gpu_power_avg_w", "{:.0f} W")}
                          for t in sorted(mspans, key=lambda t: -t["seconds"])]
    top = sorted([t for t in spans if t["category"].startswith(("metric", "shared", "preprocess")) or t["name"] == "load_dataset"],
                 key=lambda t: -t["seconds"])[:14]
    ctx["timing_chart"] = charts.simple_hbar([t["name"] for t in top], [t["seconds"] for t in top], unit=" s", fmt="{:.2f}")
    total = next((t for t in spans if t["category"] == "total"), {})
    lane = next((t for t in spans if t["name"] == "lane:gpu"), {})
    ctx["gpu_peak"] = f"{total['gpu_mem_used_peak_gb']:.1f} GB" if total.get("gpu_mem_used_peak_gb") is not None else "n/a"
    ctx["gpu_util"] = f"{lane['gpu_util_avg']:.0f}%" if lane.get("gpu_util_avg") is not None else "n/a"
    u = j.get("usage") or {}
    ctx["judge_usage"] = (f"{j.get('model')}: {u.get('calls', 0)} calls, {u.get('cached', 0)} cache hits, "
                          f"{u.get('input_tokens', 0):,} input / {u.get('output_tokens', 0):,} output tokens, {u.get('errors', 0)} errors") if j.get("enabled") else ""
    ctx["env_rows"] = [(k, _fmt(v)) for k, v in res.get("environment", {}).items()]
    ctx["skipped"] = [r for r in res["results"] if r["status"] != "ok"]
    ctx["models_failed"] = list((res.get("models_failed") or {}).items())
    from ..metrics import REGISTRY
    ctx["catalogue"] = [{"id": c.id, "dimension": c.dimension, "method": c.method, "description": c.description, "references": c.references}
                        for c in REGISTRY]
    cfg_dump = res.get("config", {})
    ctx["config_yaml"] = yaml.safe_dump(cfg_dump, sort_keys=False, allow_unicode=True)[:12000]
    html = _render("detailed.html.j2", ctx)
    files = []
    if "html" in cfg.report.formats:
        (out / "detailed_report.html").write_text(html, encoding="utf-8")
        files.append(out / "detailed_report.html")
    if "pdf" in cfg.report.formats:
        _pdf(html, out / "detailed_report.pdf")
        files.append(out / "detailed_report.pdf")
    return files


def build_reports(results_path: Path, cfg, out_dir: Path | None = None) -> list[Path]:
    from ..timing import Timer
    results_path = Path(results_path)
    res = json.loads(results_path.read_text())
    out = Path(out_dir) if out_dir else results_path.parent
    out.mkdir(parents=True, exist_ok=True)
    mode = cfg.report.mode
    t = Timer()
    files: list[Path] = []
    with t.span("narrative"):
        n = llm_narrative(res, cfg)
    (out / "narrative.json").write_text(json.dumps(n, indent=2, ensure_ascii=False))
    timings = {}
    if mode in ("executive", "both"):
        with t.span("executive_summary") as sp:
            files += build_executive(res, cfg, n, out)
        timings["executive_summary"] = sp.seconds
    if mode in ("detailed", "both"):
        with t.span("detailed_report") as sp:
            files += build_detailed(res, cfg, n, out)
        timings["detailed_report"] = sp.seconds
    timings["narrative"] = t.spans[0].seconds
    res["report_timings"] = {k: round(v, 3) for k, v in timings.items()}
    if out == results_path.parent:
        results_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    log.info("Report generation: %s", ", ".join(f"{k} {fmt_seconds(v)}" for k, v in
                                               timings.items()))
    return files
