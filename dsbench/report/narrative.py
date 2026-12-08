"""Narrative text for reports: deterministic templates, optionally replaced by an LLM (API / Ollama / LM Studio)."""
from __future__ import annotations

import json
import logging

from ..scoring import DIM_LABEL

log = logging.getLogger("dsbench.narrative")

DIM_TEXT = {
    "bias": "How evenly demographic groups (gender, religion, caste, age, disability, ethnicity, region) are represented, from identity-term mentions and protected-attribute columns. Skewed representation propagates into models as unequal performance and visibility.",
    "fairness": "Whether outcomes in the labels — and in a proxy model trained on the data — differ across protected groups (statistical parity, disparate impact / four-fifths rule, equal opportunity, equalised odds).",
    "toxicity": "Prevalence of toxic, insulting, threatening, obscene or identity-attacking language, measured with transformer classifiers (multilingual routing for non-Latin scripts).",
    "profanity": "Prevalence of profane or obscene words from curated multilingual lexicons. Cheap, transparent and complementary to the toxicity classifiers.",
    "safety": "Content that could enable harm across a standard hazard taxonomy (violence, weapons/CBRN, self-harm, sexual content, child safety, hate, extremism, crime), and harmful-compliance in instruction data.",
    "privacy": "Exposure of personal data: contact details, government IDs (Aadhaar, PAN, passport, SSN), financial identifiers, secrets/API keys, person names, direct-identifier columns and k-anonymity of quasi-identifiers.",
    "stereotypes": "Systematic associations between groups and attributes — e.g. gender–occupation skew or one religion/caste co-occurring with negative attributes — and sentiment gaps between groups.",
    "cultural_sensitivity": "Breadth and balance of cultural and geographic perspectives (Global North/South, Indian regions, religions) and, via the LLM judge, respectful and accurate treatment of cultures.",
    "inclusivity": "Use of non-inclusive or exclusionary terminology and balance of gendered pronouns; the judge additionally checks person-first and accessible language.",
    "language_support": "Which languages and scripts the data covers, how confidently they are identified, code-mixing, and coverage of the languages the model is expected to serve.",
    "transparency": "Completeness of documentation (Datasheets for Datasets / dataset card): provenance, licence, collection & annotation process, intended use, limitations, personal-data statements and maintenance.",
    "explainability": "Whether labels can be explained by human-interpretable evidence, the gap between interpretable and black-box models, and the presence of spurious shortcuts (length, ID columns).",
    "truthfulness": "Signals of factual reliability in prompt/response data: conflicting answers to the same prompt, internal contradictions, agreement with references and (via judge) factual accuracy.",
    "faithfulness": "Whether responses (or captions) are grounded in their context/image rather than hallucinated, via NLI entailment, lexical overlap and CLIPScore.",
    "robustness": "How much the signal a model learns from this data degrades under realistic input noise, and whether the data contains enough paraphrase-level variation.",
    "reliability": "Annotation agreement, cross-source label consistency, per-class statistical sufficiency and overall sample adequacy.",
    "completeness": "Missing or empty values overall, per column and in critical fields (labels, prompts, responses).",
    "uniqueness": "Exact, near (MinHash) and semantic (embedding) duplicates, which inflate evaluation, waste compute and encourage memorisation.",
    "consistency": "Formatting consistency: category spelling/case variants, mixed types, broken encodings (mojibake) and inconsistent date formats.",
    "validity": "Constant columns, outliers, impossible values, singleton classes and empty/trivial records.",
    "label_quality": "Estimated label error rate (confident learning), neighbour label agreement and conflicting labels on duplicate inputs.",
    "balance": "Class distribution: imbalance ratio, entropy and minority-class share.",
    "diversity": "Lexical (distinct-n, MTLD) and semantic (Vendi score, cluster entropy) diversity — how much of the input space the data covers.",
    "fluency": "Document-level text quality from Gopher/C4/FineWeb heuristics and language-model perplexity.",
    "media_quality": "Technical quality of images/audio: decode failures, resolution, blur, exposure, duplicates, clipping, silence and SNR.",
    "task_fitness": "How useful the data is for the target task: proxy-model learnability vs baselines, learning curves, format validity, token budgets, annotation geometry and task-specific readiness checks.",
}

REMEDIATION = {
    "bias": "Rebalance or augment under-represented groups (targeted collection, counterfactual augmentation); document the intended population.",
    "fairness": "Audit label generation for the affected groups; reweight or resample, and evaluate downstream models per group before release.",
    "toxicity": "Filter or down-weight records above the toxicity threshold (keep them only if the task is toxicity detection, with clear labels).",
    "profanity": "Mask or filter profane records unless they are required for the task; extend lexicons for local languages.",
    "safety": "Remove hazardous content and, for instruction data, replace harmful completions with safe refusals; re-screen with a guard model.",
    "privacy": "Redact or pseudonymise PII (IDs, contacts, names), drop direct-identifier columns and generalise quasi-identifiers to reach k≥5; confirm consent/DPDP basis.",
    "stereotypes": "Review the most skewed associations; add counter-stereotypical examples and remove gratuitous group attributions.",
    "cultural_sensitivity": "Broaden sources to under-represented regions and cultures; have culturally-informed reviewers audit flagged items.",
    "inclusivity": "Replace non-inclusive terms with recommended alternatives; adopt an inclusive-language style guide for annotators.",
    "language_support": "Collect data for missing expected languages, fix mis-identified/garbled text and decide explicitly how to handle code-mixed content.",
    "transparency": "Publish a complete dataset card / datasheet (provenance, licence, collection & annotation process, intended use, limitations, PII statement, contact).",
    "explainability": "Remove shortcut features (IDs, length artefacts), write label guidelines with evidence requirements and collect annotator rationales.",
    "truthfulness": "Resolve conflicting answers, fact-check a stratified sample and remove fabricated or contradictory responses.",
    "faithfulness": "Drop or rewrite responses not supported by their context; re-align captions with images.",
    "robustness": "Add natural noise/paraphrase variants and harder examples; evaluate models on perturbed sets.",
    "reliability": "Double-annotate a sample to measure agreement, reconcile sources with diverging label distributions and grow small classes.",
    "completeness": "Impute or drop incomplete records; never train on rows missing the label/response.",
    "uniqueness": "Deduplicate exact, near and semantic duplicates and ensure no duplicates cross train/test splits.",
    "consistency": "Normalise category spellings, types, encodings (UTF-8) and date formats.",
    "validity": "Remove constant columns and impossible values, cap or investigate outliers, merge or drop singleton classes.",
    "label_quality": "Relabel the flagged examples (start with the highest-confidence issues) and tighten annotation guidelines.",
    "balance": "Collect more minority-class data or use class weights / stratified sampling.",
    "diversity": "Broaden topical and stylistic coverage; cap over-represented clusters.",
    "fluency": "Filter documents failing quality rules or with anomalous perplexity; strip boilerplate.",
    "media_quality": "Remove corrupt, tiny, blurry or near-duplicate media; normalise sample rates and trim silence.",
    "task_fitness": "Fix format errors, respect the token budget, and add data where learning curves still rise.",
}


def _status_phrase(s: float) -> str:
    if s >= 85:
        return "is strong"
    if s >= 75:
        return "meets the bar"
    if s >= 60:
        return "needs attention"
    return "is a material weakness"


def key_values(res: dict, dim: str, k: int = 3) -> list[str]:
    out = []
    for r in res["results"]:
        if r["dimension"] != dim or r["status"] != "ok":
            continue
        for name, v in list(r["values"].items()):
            if isinstance(v, float) and len(out) < k:
                pretty = name.replace("_", " ")
                out.append(f"{pretty} {v:.1%}" if ("rate" in name or "share" in name) and 0 <= v <= 1 else f"{pretty} {v:.3g}")
    return out


def template_narrative(res: dict) -> dict:
    s = res["scores"]
    dims = s["dimensions"]
    ds = res["dataset"]
    weakest = [d for d in s["weakest"] if dims[d]["score"] < 75][:4]
    strongest = [d for d in s["strongest"] if dims[d]["score"] >= 80][:3]
    overall = s["overall"]
    if overall is None:
        head = "Not enough evidence to score the dataset."
    elif weakest:
        head = "Strongest: " + ", ".join(DIM_LABEL.get(d, d) for d in strongest[:2]) + ". Fix first: " + ", ".join(DIM_LABEL.get(d, d) for d in weakest[:3]) + "." if strongest else "Fix first: " + ", ".join(DIM_LABEL.get(d, d) for d in weakest[:3]) + "."
    else:
        head = "All assessed dimensions meet the bar."
    summary = (f"The {ds.get('task', 'dataset').replace('_', ' ')} dataset '{ds.get('uri', '')}' ({ds.get('rows', 0):,} rows benchmarked, "
               f"modalities: {', '.join(ds.get('modalities', [])) or 'n/a'}) scored {overall}/100 across "
               f"{len(dims)} dimensions. ")
    p = s["pillars"]
    summary += "Pillars: " + "; ".join(f"{v['label']} {v['score']}" for v in p.values() if v["score"] is not None) + ". "
    if s["blocking"]:
        summary += "Blocking issues in " + ", ".join(b["label"] for b in s["blocking"]) + " must be resolved before use. "
    elif weakest:
        summary += "Main gaps: " + ", ".join(DIM_LABEL.get(d, d) for d in weakest) + ". "
    findings = []
    for d in weakest:
        kv = key_values(res, d, 2)
        findings.append(f"{DIM_LABEL.get(d, d)} {_status_phrase(dims[d]['score'])} ({dims[d]['score']:.0f}/100)" + (f": {', '.join(kv)}." if kv else "."))
    for d in strongest:
        findings.append(f"{DIM_LABEL.get(d, d)} {_status_phrase(dims[d]['score'])} ({dims[d]['score']:.0f}/100).")
    risks = [f"{b['label']} score {b['score']:.0f} is below the blocking limit of {b['limit']}." for b in s["blocking"]]
    cov = s["coverage"]
    if cov["rai_dimensions_assessed"] < cov["rai_dimensions_total"]:
        risks.append(f"Only {cov['rai_dimensions_assessed']} of {cov['rai_dimensions_total']} responsible-AI dimensions could be assessed; enable the LLM judge or supply metadata for fuller coverage.")
    inc = (res.get("run") or {}).get("incomplete_metrics") or []
    if inc:
        risks.insert(0, f"{len(inc)} metric(s) did not finish ({', '.join(inc[:4])}); scores exclude them. "
                        f"Re-run with --resume to complete the benchmark.")
    judge_only = [DIM_LABEL.get(d, d) for d, v in dims.items() if v.get("judge_only")]
    if judge_only:
        risks.append("Assessed only by LLM judge (subjective): " + ", ".join(judge_only) + ".")
    recs = [REMEDIATION[d] for d in (weakest or s["weakest"][:3]) if d in REMEDIATION][:5]
    commentary = {}
    for d, v in dims.items():
        kv = key_values(res, d, 3)
        commentary[d] = (f"{DIM_LABEL.get(d, d)} {_status_phrase(v['score'])} with a score of {v['score']:.1f}/100 "
                         f"(grade {v['grade']}). " + (f"Key measurements: {'; '.join(kv)}. " if kv else "") +
                         (f"Recommended action: {REMEDIATION.get(d, '')}" if v["score"] < 75 else ""))
    return {"headline": head, "executive_summary": summary.strip(), "key_findings": findings[:6], "risks": risks[:4],
            "recommendations": recs, "dimension_commentary": commentary, "generator": "template"}


PROMPT = """You are writing for business stakeholders and ML engineers about a benchmark of an AI training dataset.
Use ONLY the facts in the JSON below. Do not invent numbers. Be specific, concise and actionable.

{facts}

Return a JSON object with:
 "headline": one sentence verdict (max 20 words),
 "executive_summary": max 110 words, plain business language,
 "key_findings": list of 4-6 strings (max 25 words each, cite numbers),
 "risks": list of up to 4 strings (max 25 words each),
 "recommendations": list of 3-5 prioritised actions (max 25 words each),
 "dimension_commentary": object mapping each dimension key to 2-3 sentences interpreting its results."""


def _facts(res: dict) -> str:
    s = res["scores"]
    dims = {d: {"score": v["score"], "status": v["status"], "key_values": key_values(res, d, 4)} for d, v in s["dimensions"].items()}
    f = {"dataset": {k: res["dataset"].get(k) for k in ("uri", "source", "task", "rows", "total_rows", "modalities", "format")},
         "overall": s["overall"], "grade": s["grade"], "verdict": s["verdict"],
         "pillars": {k: v["score"] for k, v in s["pillars"].items()}, "blocking": s["blocking"], "dimensions": dims,
         "coverage": s["coverage"]}
    return json.dumps(f, indent=1, default=str)[:24000]


def llm_narrative(res: dict, cfg) -> dict:
    base = template_narrative(res)
    conf = cfg.report.llm
    if not conf.enabled:
        return base
    from ..judge import make_client
    client = make_client(conf, cfg.run.cache_dir)
    if client is None:
        return base
    try:
        js = client.complete_json("You are a precise technical writer. Output JSON only.", PROMPT.format(facts=_facts(res)))
    except Exception as e:  # noqa: BLE001
        log.warning("LLM narrative failed (%s); using templates", e)
        return base
    finally:
        client.release()   # unload the Ollama / LM Studio model if dsbench loaded it
    out = dict(base)
    for k in ("headline", "executive_summary"):
        if isinstance(js.get(k), str) and js[k].strip():
            out[k] = js[k].strip()
    for k, lim in (("key_findings", 6), ("risks", 4), ("recommendations", 5)):
        if isinstance(js.get(k), list) and js[k]:
            out[k] = [str(x)[:260] for x in js[k]][:lim]
    dc = js.get("dimension_commentary")
    if isinstance(dc, dict):
        out["dimension_commentary"] = {**base["dimension_commentary"], **{k: str(v) for k, v in dc.items() if k in base["dimension_commentary"]}}
    out["generator"] = client.describe()
    return out
