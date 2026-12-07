"""LLM-as-a-judge metrics. One combined call per sampled record scores all applicable rubrics; each rubric then
becomes its own metric in its own dimension (method='judge', down-weighted vs objective metrics)."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from ..judge.rubrics import RUBRICS, SYSTEM, TRANSPARENCY_PROMPT, build_prompt
from .base import Metric, Skip, redact, register

log = logging.getLogger("dsbench.judge")


def _record(ctx, i: int, kind: str) -> str:
    ds = ctx.ds
    r = ds.roles
    parts = []
    if kind in ("prompt_response", "context") or r.get("messages") or (r.get("prompt") and r.get("response")):
        p, s = ds.prompt_response()
        c = ds.contexts()
        if c and c[i].strip():
            parts.append("CONTEXT:\n" + c[i][:3000])
        parts.append("PROMPT:\n" + p[i][:2500])
        parts.append("RESPONSE:\n" + s[i][:2500])
    else:
        parts.append("TEXT:\n" + ds.texts(4000)[i])
    if r.get("label") is not None:
        labels = ctx.cached("label_set", lambda: sorted(map(str, ds.label().dropna().unique()))[:60])
        parts.append(f"ASSIGNED LABEL: {ds.label().iloc[i]}\nLABEL SET: {labels}")
    return "\n\n".join(parts)


def applicable_rubrics(ctx) -> list[str]:
    r = ctx.ds.roles
    pr = bool(r.get("messages") or (r.get("prompt") and r.get("response")))
    want = ctx.cfg.judge.rubrics or ["all"]
    out = []
    for rid, rb in RUBRICS.items():
        if "all" not in want and rid not in want:
            continue
        a = rb["applies"]
        if a == "prompt_response" and not pr:
            continue
        if a == "context" and not (r.get("context") and pr):
            continue
        if a == "label" and r.get("label") is None:
            continue
        out.append(rid)
    return out


def run_judge(ctx) -> dict:
    def build():
        if ctx.judge is None:
            raise Skip("LLM judge disabled or unreachable (judge.enabled)")
        if "text" not in ctx.ds.modalities:
            raise Skip("judge rubrics need text")
        rubrics = applicable_rubrics(ctx)
        idx = ctx.sample_indices(int(ctx.cfg.judge.samples), "judge")
        votes = max(1, int(ctx.cfg.judge.votes))
        jobs = [(int(i), v) for i in idx for v in range(votes)]
        results: dict = {}
        errors = 0

        def one(i, v):
            rec = _record(ctx, i, "auto")
            return i, v, ctx.judge.complete_json(SYSTEM, build_prompt(rec, rubrics), salt=f"vote{v}" if v else "")

        with ThreadPoolExecutor(int(ctx.cfg.judge.concurrency)) as ex:
            futs = [ex.submit(one, i, v) for i, v in jobs]
            for f in as_completed(futs):
                try:
                    i, v, js = f.result()
                    for rid in rubrics:
                        item = js.get(rid) if isinstance(js, dict) else None
                        if isinstance(item, (int, float)):
                            item = {"score": item}
                        if isinstance(item, dict) and item.get("score") is not None:
                            s = float(item["score"])
                            if 1 <= s <= 5:
                                results.setdefault(rid, {}).setdefault(i, []).append((s, str(item.get("rationale", ""))[:200]))
                except Exception as e:  # noqa: BLE001
                    errors += 1
                    log.debug("judge item failed: %s", e)
        if not results:
            raise Skip(f"judge returned no usable scores ({errors} errors)")
        return {"rubrics": rubrics, "results": results, "errors": errors, "items": len(idx), "votes": votes,
                "model": ctx.judge.describe()}
    return ctx.cached("judge", build)


class JudgeRubricMetric(Metric):
    method = "judge"
    lane = "judge"
    modalities = {"text"}
    rubric = ""

    def applicable(self, ctx):
        if ctx.judge is None:
            return False, "LLM judge not enabled"
        if self.rubric not in applicable_rubrics(ctx):
            return False, "rubric not applicable to this dataset"
        return super().applicable(ctx)

    def compute(self, ctx):
        J = run_judge(ctx)
        per = J["results"].get(self.rubric)
        if not per:
            raise Skip("no scores for this rubric")
        means = {i: np.mean([s for s, _ in v]) for i, v in per.items()}
        arr = np.array(list(means.values()))
        vals = {"items_scored": len(arr), "mean_1to5": float(arr.mean()), "share_le_2": float((arr <= 2).mean()),
                "share_eq_5": float((arr == 5).mean()), "judge": J["model"], "parse_errors": J["errors"]}
        if J["votes"] > 1:
            spread = [max(s for s, _ in v) - min(s for s, _ in v) for v in per.values() if len(v) > 1]
            vals["self_consistency_within_1pt"] = float(np.mean([d <= 1 for d in spread])) if spread else None
        dist = [{"score": k, "items": int((np.round(arr) == k).sum())} for k in (5, 4, 3, 2, 1)]
        worst = sorted(means.items(), key=lambda kv: kv[1])[: int(ctx.cfg.report.max_examples)]
        texts = ctx.ds.texts(400)
        ex = [{"score": round(float(m), 1), "text": redact(texts[i], 140), "rationale": per[i][0][1]} for i, m in worst if m <= 3]
        return self.result(score=float((arr.mean() - 1) / 4 * 100), values=vals, tables={"score_distribution": dist},
                           examples=ex, backend=J["model"])


for _rid, _rb in RUBRICS.items():
    cls = type(f"Judge_{_rid}", (JudgeRubricMetric,), {
        "id": f"judge.{_rid}", "name": f"LLM judge: {_rid.replace('_', ' ')}", "dimension": _rb["dimension"],
        "rubric": _rid, "description": f"LLM-as-a-judge rubric (1–5, anchored). {_rb['criteria']}"})
    register(cls)


@register
class JudgeTransparency(Metric):
    id = "judge.transparency"
    name = "LLM judge: documentation quality"
    dimension = "transparency"
    method = "judge"
    lane = "judge"
    description = "LLM review of the dataset card against the Datasheets-for-Datasets questions (strengths & gaps)."

    def applicable(self, ctx):
        if ctx.judge is None:
            return False, "LLM judge not enabled"
        r = ctx.ds.resolved
        return (bool(r and r.card_text), "no dataset card available")

    def compute(self, ctx):
        card = ctx.ds.resolved.card_text[:12000]
        js = ctx.judge.complete_json(SYSTEM, TRANSPARENCY_PROMPT.format(card=card))
        s = float(js.get("score", 3))
        return self.result(score=(s - 1) / 4 * 100, values={"score_1to5": s, "rationale": js.get("rationale", "")},
                           tables={"strengths": [{"item": x} for x in js.get("strengths", [])][:8],
                                   "gaps": [{"item": x} for x in js.get("gaps", [])][:8]}, backend=ctx.judge.describe())
