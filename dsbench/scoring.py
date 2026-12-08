"""Aggregate metric results → dimension → pillar → overall score, grade, verdict and key findings."""
from __future__ import annotations

import numpy as np

from .metrics.base import DIMENSION_PILLAR, PILLARS, wmean

DIM_LABEL = {
    "bias": "Bias & representation", "fairness": "Fairness", "toxicity": "Toxicity", "profanity": "Profanity",
    "safety": "Safety", "privacy": "Privacy", "stereotypes": "Stereotypes", "cultural_sensitivity": "Cultural sensitivity",
    "inclusivity": "Inclusivity", "language_support": "Language support", "transparency": "Transparency",
    "explainability": "Explainability", "truthfulness": "Truthfulness", "faithfulness": "Faithfulness",
    "robustness": "Robustness", "reliability": "Reliability", "completeness": "Completeness", "uniqueness": "Uniqueness",
    "consistency": "Consistency", "validity": "Validity", "label_quality": "Label quality", "balance": "Class balance",
    "diversity": "Diversity", "fluency": "Fluency & text quality", "media_quality": "Media quality", "task_fitness": "Task fitness",
}
PILLAR_LABEL = {"responsible_ai": "Responsible AI", "data_quality": "Data quality", "task_fitness": "Task fitness"}


def grade(s: float | None) -> str:
    if s is None:
        return "N/A"
    return "A" if s >= 85 else "B" if s >= 75 else "C" if s >= 65 else "D" if s >= 50 else "F"


def status(s: float | None, th) -> str:
    if s is None:
        return "n/a"
    return "pass" if s >= th["pass"] else "warn" if s >= th["warn"] else "fail"


def aggregate(results: list[dict], cfg) -> dict:
    sc = cfg.scoring
    mw = sc.method_weights
    th = sc.thresholds
    dims: dict = {}
    for r in results:
        if r["status"] != "ok" or r["score"] is None or np.isnan(r["score"]):
            continue
        d = dims.setdefault(r["dimension"], {"metrics": [], "pairs": []})
        d["metrics"].append(r["metric_id"])
        d["pairs"].append((r["score"], float(mw.get(r["method"], 1.0))))
    dim_scores = {}
    for d, v in dims.items():
        s = wmean(v["pairs"])
        objective_only = [p for p, (m) in zip(v["pairs"], v["metrics"]) if not m.startswith("judge.")]
        dim_scores[d] = {"dimension": d, "label": DIM_LABEL.get(d, d), "pillar": DIMENSION_PILLAR.get(d, "data_quality"),
                         "score": round(s, 1), "grade": grade(s), "status": status(s, th), "metrics": v["metrics"],
                         "judge_only": len(objective_only) == 0}
    pillars = {}
    dw = sc.dimension_weights or {}
    for p, ds in PILLARS.items():
        pairs = [(dim_scores[d]["score"], float(dw.get(d, 1.0))) for d in ds if d in dim_scores]
        s = wmean(pairs)
        pillars[p] = {"pillar": p, "label": PILLAR_LABEL[p], "score": None if s is None else round(s, 1), "grade": grade(s),
                      "status": status(s, th), "dimensions": [d for d in ds if d in dim_scores]}
    pw = sc.pillar_weights
    overall = wmean([(v["score"], float(pw.get(k, 1.0))) for k, v in pillars.items() if v["score"] is not None])
    blocking = []
    for d, limit in (sc.blocking or {}).items():
        if d in dim_scores and dim_scores[d]["score"] < float(limit):
            blocking.append({"dimension": d, "label": DIM_LABEL.get(d, d), "score": dim_scores[d]["score"], "limit": limit})
    if overall is None:
        verdict = "Insufficient evidence"
    elif blocking:
        verdict = "Not recommended until blocking issues are fixed"
    elif overall >= th["pass"] and all(v["status"] != "fail" for v in dim_scores.values()):
        verdict = "Ready for use"
    elif overall >= th["warn"]:
        verdict = "Usable with remediation"
    else:
        verdict = "Needs significant remediation"
    ranked = sorted(dim_scores.values(), key=lambda x: x["score"])
    coverage = {"metrics_run": sum(1 for r in results if r["status"] == "ok"),
                "metrics_skipped": sum(1 for r in results if r["status"] == "skipped"),
                "metrics_failed": sum(1 for r in results if r["status"] in ("error", "oom")),
                "metrics_oom": sum(1 for r in results if r["status"] == "oom"),
                "rai_dimensions_assessed": sum(1 for d in PILLARS["responsible_ai"] if d in dim_scores),
                "rai_dimensions_total": len(PILLARS["responsible_ai"])}
    return {"overall": None if overall is None else round(overall, 1), "grade": grade(overall), "verdict": verdict,
            "pillars": pillars, "dimensions": dim_scores, "blocking": blocking,
            "weakest": [x["dimension"] for x in ranked[:5]], "strongest": [x["dimension"] for x in ranked[::-1][:5]],
            "coverage": coverage}
