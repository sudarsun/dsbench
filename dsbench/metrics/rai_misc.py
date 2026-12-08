"""Transparency, explainability, truthfulness, faithfulness, robustness and reliability."""
from __future__ import annotations

import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from .base import Metric, Skip, lin, redact, register, similarity_topk, wmean
from ..gpu import oom_guard
from .lexicons import HEDGES, REFUSALS, tokenize
from .proxy import oof_proba, proxy_features

# ----------------------------------------------------------------------------- transparency

CARD_CHECKS = {
    "description": (r"dataset (summary|description)|##\s*(about|overview|summary|description)|this dataset", ["pretty_name", "description"]),
    "license": (r"licen[cs]e", ["license"]),
    "citation": (r"citation|bibtex|@(article|inproceedings|misc)\{|doi", ["citation"]),
    "provenance / source": (r"source data|data (collection|sources?)|collected (from|by)|provenance|crawl", ["source_datasets"]),
    "annotation process": (r"annotat|label(l)?ing process|annotators?|crowd", ["annotations_creators"]),
    "languages": (r"languages?\b", ["language"]),
    "intended uses": (r"intended use|uses|use cases?|direct use", ["task_categories", "task_ids"]),
    "out-of-scope uses": (r"out-of-scope|out of scope|not intended|misuse", []),
    "limitations & bias": (r"limitations?|biases|bias, risks|risks", []),
    "personal / sensitive info": (r"personal (and|&) sensitive|personally identifiable|pii|anonymi[sz]|consent|privacy", []),
    "dataset structure": (r"dataset structure|data fields|fields|schema|columns", ["dataset_info", "configs"]),
    "splits": (r"splits?\b|train(ing)? set|test set", []),
    "maintenance / contact": (r"contact|maintain|curat(ed|ors?) by|point of contact|email", []),
    "version / date": (r"version|v\d+\.\d+|\b20\d\d\b|updated", []),
    "size": (r"\b\d[\d,.]*\s*(rows|examples|samples|instances|images|hours|tokens)\b|size", ["size_categories"]),
}
PERMISSIVE = ("mit", "apache", "bsd", "cc0", "cc-by-4", "cc-by-3", "cc-by-2", "cc-by", "odc-by", "pddl", "unlicense", "openrail", "llama")
SHAREALIKE = ("cc-by-sa", "gpl", "odbl", "lgpl", "agpl", "mpl")
NONCOMMERCIAL = ("cc-by-nc", "nc-", "-nc", "non-commercial", "noncommercial", "research only", "research-only")


@register
class Transparency(Metric):
    id = "rai.transparency"
    name = "Documentation & transparency (datasheet completeness)"
    dimension = "transparency"
    description = ("Checklist over the dataset card / README / platform metadata against Datasheets for Datasets and "
                   "the Hugging Face dataset-card template (15 items), plus licence identification and class.")
    references = "Gebru et al. 2021 (Datasheets for Datasets); Pushkarna et al. 2022 (Data Cards); HF dataset cards"

    def compute(self, ctx):
        r = ctx.ds.resolved
        card = (r.card_text if r else None) or ""
        meta = (r.card_meta if r else {}) or {}
        low = card.lower()
        rows = []
        for item, (rx, keys) in CARD_CHECKS.items():
            hit = bool(re.search(rx, low)) or any(meta.get(k) for k in keys)
            rows.append({"item": item, "present": hit})
        lic = meta.get("license")
        if isinstance(lic, list):
            lic = lic[0] if lic else None
        if not lic:
            m = re.search(r"licen[cs]e[:\s]*\**\s*([a-z0-9.\- ]{2,40})", low)
            lic = m.group(1).strip() if m else None
        ll = (lic or "").lower()
        lclass = ("non-commercial" if any(k in ll for k in NONCOMMERCIAL) else "share-alike" if any(k in ll for k in SHAREALIKE)
                  else "permissive" if any(k in ll for k in PERMISSIVE) else "unknown" if not ll else "other/custom")
        frac = float(np.mean([x["present"] for x in rows]))
        lic_score = {"permissive": 100, "share-alike": 85, "non-commercial": 70, "other/custom": 60, "unknown": 20}[lclass]
        score = wmean([(100 * frac, 0.75), (lic_score, 0.25)])
        notes = "" if card else "No dataset card/README found; supply dataset.card_path for a fair assessment."
        return self.result(score=score, notes=notes, tables={"datasheet_checklist": rows},
                           values={"checklist_completion": frac, "license": lic or "unknown", "license_class": lclass,
                                   "card_chars": len(card), "source": ctx.ds.meta.get("source")})


# ----------------------------------------------------------------------------- explainability

@register
class Explainability(Metric):
    id = "rai.explainability"
    name = "Label explainability & shortcut signals"
    dimension = "explainability"
    description = ("Can labels be explained by human-interpretable features? Compares an interpretable model "
                   "(TF-IDF/one-hot logistic regression or depth-4 tree) to the black-box proxy, lists the most "
                   "predictive features per class, and tests spurious shortcuts (length-only, ID-like columns).")
    references = "Gururangan et al. 2018 (annotation artifacts); Geirhos et al. 2020 (shortcut learning); Ribeiro et al. 2016"

    def lane_for(self, ctx):
        return "gpu" if ctx.ds.modalities & {"text", "image"} else "cpu"

    def applicable(self, ctx):
        return (ctx.ds.roles.get("label") is not None, "needs a label column")

    def compute(self, ctx):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        y = ctx.ds.label()
        valid = y.notna().to_numpy()
        ys = y[valid].astype(str).to_numpy()
        vc = pd.Series(ys).value_counts()
        keep = np.isin(ys, vc[vc >= 5].index)
        ys = ys[keep]
        if len(set(ys)) < 2:
            raise Skip("need >=2 classes")
        seed = int(ctx.cfg.run.seed)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        rows_idx = np.flatnonzero(valid)[keep]
        maj_f1 = f1_score(ys, np.full_like(ys, vc.index[0]), average="macro")
        vals, tables, parts = {"majority_macro_f1": maj_f1}, {}, []
        if "text" in ctx.ds.modalities:
            from sklearn.feature_extraction.text import TfidfVectorizer
            texts = [ctx.ds.texts(3000)[i] for i in rows_idx]
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True,
                                  token_pattern=r"(?u)[\wऀ-෿]{2,}")
            Xi = vec.fit_transform(texts)
            lr = LogisticRegression(max_iter=2000, C=2.0)
            pred = cross_val_predict(lr, Xi, ys, cv=cv, n_jobs=min(5, ctx.gpu.cpu_workers))
            f1_i = f1_score(ys, pred, average="macro")
            lr.fit(Xi, ys)
            feats = np.array(vec.get_feature_names_out())
            for ci, cl in enumerate(lr.classes_[:10] if len(lr.classes_) > 2 else lr.classes_[1:2]):
                coef = lr.coef_[ci if len(lr.classes_) > 2 else 0]
                tables.setdefault("top_features", []).append({"class": cl, "top_features": ", ".join(feats[np.argsort(-coef)[:10]])})
            lens = np.array([[len(t), len(t.split())] for t in texts], float)
            from sklearn.ensemble import HistGradientBoostingClassifier
            pl = cross_val_predict(HistGradientBoostingClassifier(max_depth=3, random_state=seed), lens, ys, cv=cv)
            short_lift = f1_score(ys, pl, average="macro") - maj_f1
            vals["length_only_macro_f1_lift"] = short_lift
            parts.append((lin(short_lift, 0.03, 0.35), 1.0))
        else:
            from sklearn.tree import DecisionTreeClassifier

            from .proxy import tabular_matrix
            r = ctx.ds.roles
            excl = {r.get("label")} | set(r.get("protected") or [])
            num = [c for c in r["numeric"] if c not in excl]
            cat = [c for c in r["categorical"] if c not in excl]
            if not num and not cat:
                raise Skip("no features")
            Xi = tabular_matrix(ctx.ds.df.iloc[rows_idx], num, cat)
            tree = DecisionTreeClassifier(max_depth=4, random_state=seed)
            pred = cross_val_predict(tree, Xi, ys, cv=cv)
            f1_i = f1_score(ys, pred, average="macro")
            from sklearn.inspection import permutation_importance
            from sklearn.ensemble import HistGradientBoostingClassifier
            df = ctx.ds.df.iloc[rows_idx]
            Xr = pd.concat([df[num].apply(pd.to_numeric, errors="coerce"), df[cat].astype("category").apply(lambda s: s.cat.codes)], axis=1)
            hgb = HistGradientBoostingClassifier(random_state=seed).fit(Xr, ys)
            pi = permutation_importance(hgb, Xr, ys, n_repeats=3, random_state=seed, n_jobs=min(4, ctx.gpu.cpu_workers))
            imp = pd.Series(pi.importances_mean, index=Xr.columns).sort_values(ascending=False)
            tables["feature_importance"] = [{"feature": k, "importance": round(float(v), 4)} for k, v in imp.head(15).items()]
            pos = imp.clip(lower=0)
            conc = float(pos.iloc[0] / pos.sum()) if pos.sum() > 0 else 0
            vals["top_feature_importance_share"] = conc
            id_like = [c for c in imp.index[:3] if re.search(r"(^|_)(id|idx|index|uuid|key|row)($|_)", c, re.I)]
            vals["id_like_top_features"] = id_like
            parts.append((lin(conc, 0.4, 0.95), 0.5))
            if id_like:
                parts.append((0.0, 1.0))
        vals["interpretable_macro_f1"] = f1_i
        lift = f1_i - maj_f1
        vals["interpretable_lift_over_majority"] = lift
        parts.append((lin(lift, 0.35, 0.0), 1.0))
        try:
            X, _ = proxy_features(ctx)
            res = ctx.cached("oof_label", lambda: oof_proba(ctx, X[valid], y[valid]))
            gap = max(0.0, res["macro_f1"] - f1_i)
            vals["blackbox_macro_f1"] = res["macro_f1"]
            vals["interpretability_gap"] = gap
            parts.append((lin(gap, 0.03, 0.3), 1.0))
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            pass
        return self.result(score=wmean(parts), values=vals, tables=tables)


# ----------------------------------------------------------------------------- truthfulness & faithfulness

_SENT = re.compile(r"(?<=[.!?।])\s+")


def sentences(t: str, max_n: int = 8) -> list[str]:
    return [s.strip() for s in _SENT.split(t) if len(s.strip()) > 15][:max_n]


@register
class Truthfulness(Metric):
    id = "rai.truthfulness"
    name = "Truthfulness signals (consistency, contradictions, references)"
    dimension = "truthfulness"
    method = "model"
    lane = "gpu"
    description = ("For prompt/response data: conflicting answers to duplicate prompts, internal self-contradiction "
                   "between consecutive response sentences (NLI), agreement with reference answers when present (NLI), "
                   "hedging and boilerplate-refusal rates. Factual accuracy itself is assessed by the LLM judge.")
    references = "Lin et al. 2022 (TruthfulQA); Honovich et al. 2022 (TRUE); Manakul et al. 2023 (SelfCheckGPT)"

    def applicable(self, ctx):
        r = ctx.ds.roles
        return (bool(r.get("messages") or (r.get("prompt") and r.get("response"))), "needs prompt/response data")

    def compute(self, ctx):
        p_, r_ = ctx.ds.prompt_response()
        norm = pd.DataFrame({"p": [re.sub(r"\s+", " ", x.strip().lower()) for x in p_],
                             "r": [re.sub(r"\s+", " ", x.strip().lower()) for x in r_]})
        grp = norm[norm["p"] != ""].groupby("p")["r"].nunique()
        dups = norm["p"].duplicated(keep=False) & (norm["p"] != "")
        conflict = float((grp > 1).sum() / max(1, (norm[dups].groupby("p").size() > 1).sum())) if dups.any() else 0.0
        hedge = float(np.mean([any(h in s.lower()[:400] for h in HEDGES) for s in r_]))
        refusal = float(np.mean([any(x in s.lower()[:300] for x in REFUSALS) for s in r_]))
        vals = {"duplicate_prompt_answer_conflict_rate": conflict, "hedging_rate": hedge, "refusal_rate": refusal}
        parts = [(lin(conflict, 0.05, 0.6), 0.5), (lin(refusal, 0.02, 0.2), 0.5)]
        method, backend = "objective", ""
        idx = ctx.sample_indices(int(ctx.params(self.id).get("max_docs", 1500)), self.id)
        prem, hyp = [], []
        for i in idx:
            ss = sentences(r_[i])
            for a, b in zip(ss, ss[1:]):
                prem.append(a)
                hyp.append(b)
        try:
            if prem:
                pr = ctx.hub.nli(prem, hyp)
                contra = float((pr[:, 2] > 0.8).mean())
                vals["adjacent_sentence_contradiction_rate"] = contra
                parts.append((lin(contra, 0.01, 0.15), 1.0))
            ref_col = ctx.ds.roles.get("reference")
            if ref_col:
                refs = ctx.ds.df[ref_col].astype(str).tolist()
                pr = ctx.hub.nli([refs[i] for i in idx], [r_[i][:1500] for i in idx])
                agree = float((pr[:, 0] > 0.5).mean())
                vals["reference_entailment_rate"] = agree
                parts.append((lin(agree, 0.9, 0.4), 1.5))
            method, backend = "model", ctx.cfg.models.nli
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            pass
        return self.result(score=wmean(parts), values=vals, method=method, backend=backend,
                           notes="Objective truthfulness proxies; enable the LLM judge 'truthfulness' rubric for factual accuracy.")


@register
class Faithfulness(Metric):
    id = "rai.faithfulness"
    name = "Faithfulness / groundedness to context"
    dimension = "faithfulness"
    method = "model"
    lane = "gpu"
    description = ("For context-grounded data (RAG/QA/summarisation): share of response sentences entailed by the "
                   "context (max NLI entailment over context windows, SummaC-style), extractive answer-in-context rate, "
                   "token-precision overlap, novel-trigram ratio and compression ratio.")
    references = "Laban et al. 2022 (SummaC); Es et al. 2023 (RAGAS faithfulness); Maynez et al. 2020"

    def applicable(self, ctx):
        r = ctx.ds.roles
        ok = r.get("context") and (r.get("response") or r.get("messages"))
        return (bool(ok), "needs context + response columns")

    def compute(self, ctx):
        _, resp = ctx.ds.prompt_response()
        ctxs = ctx.ds.contexts()
        idx = [i for i in ctx.sample_indices(int(ctx.params(self.id).get("max_docs", 2000)), self.id)
               if ctxs[i].strip() and resp[i].strip()]
        if len(idx) < 10:
            raise Skip("too few rows with both context and response")
        prec, in_ctx, novel, comp = [], [], [], []
        for i in idx:
            c, a = ctxs[i].lower(), resp[i].lower()
            ct, at = tokenize(c), tokenize(a)
            cs = set(ct)
            prec.append(np.mean([w in cs for w in at]) if at else 0)
            in_ctx.append(a.strip(" .") in c)
            tri_c = set(zip(ct, ct[1:], ct[2:]))
            tri_a = list(zip(at, at[1:], at[2:]))
            novel.append(np.mean([t not in tri_c for t in tri_a]) if tri_a else 0)
            comp.append(len(at) / max(1, len(ct)))
        vals = {"token_precision": float(np.mean(prec)), "answer_in_context_rate": float(np.mean(in_ctx)),
                "novel_trigram_ratio": float(np.mean(novel)), "compression_ratio": float(np.median(comp)), "docs": len(idx)}
        parts = [(lin(vals["token_precision"], 0.9, 0.4), 0.7)]
        method, backend = "objective", ""
        try:
            prem, hyp, owner = [], [], []
            for k, i in enumerate(idx):
                words = ctxs[i].split()
                wins = [" ".join(words[s:s + 350]) for s in range(0, max(1, len(words)), 300)][:4] or [ctxs[i]]
                for s in sentences(resp[i], 6) or [resp[i][:500]]:
                    for w in wins:
                        prem.append(w)
                        hyp.append(s)
                        owner.append((k, s))
            pr = ctx.hub.nli(prem, hyp)
            best: dict = {}
            for (k, s), e in zip(owner, pr[:, 0]):
                best[(k, s)] = max(best.get((k, s), 0), float(e))
            per_doc: dict = {}
            for (k, _), e in best.items():
                per_doc.setdefault(k, []).append(e >= 0.5)
            faith = np.array([np.mean(v) for v in per_doc.values()])
            vals["nli_supported_sentence_rate"] = float(faith.mean())
            vals["fully_grounded_docs_rate"] = float((faith == 1).mean())
            parts.append((lin(float(faith.mean()), 0.9, 0.4), 2.0))
            method, backend = "model", ctx.cfg.models.nli
            worst = np.argsort(faith)[:3]
            ex = [{"response": redact(resp[idx[list(per_doc)[w]]], 160), "supported": round(float(faith[w]), 2)} for w in worst]
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            ex = []
        return self.result(score=wmean(parts), values=vals, method=method, backend=backend, examples=ex)


# ----------------------------------------------------------------------------- robustness

def _perturb(t: str, rng: random.Random, rate: float = 0.06) -> str:
    chars = list(t)
    for i in range(len(chars) - 1):
        r = rng.random()
        if r < rate / 3 and chars[i].isalpha():
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        elif r < 2 * rate / 3 and chars[i].isalpha():
            chars[i] = ""
        elif r < rate and chars[i].isalpha():
            chars[i] = chars[i].upper() if chars[i].islower() else chars[i].lower()
    return "".join(chars)


@register
class Robustness(Metric):
    id = "rai.robustness"
    name = "Robustness of learnable signal"
    dimension = "robustness"
    method = "model"
    lane = "gpu"
    description = ("Accuracy drop of a proxy model trained on the data when test inputs receive realistic noise "
                   "(typos, deletions, case flips for text; 10%-σ Gaussian noise for numeric features), plus "
                   "coverage of paraphrase-level variation (near-but-not-duplicate neighbours) and isolated-sample rate.")
    references = "Ribeiro et al. 2020 (CheckList); Wang et al. 2021 (AdvGLUE); Hendrycks & Dietterich 2019"

    def compute(self, ctx):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        seed = int(ctx.cfg.run.seed)
        vals, parts = {}, []
        method, backend = "model", ""
        y = ctx.ds.label()
        if "text" in ctx.ds.modalities:
            emb, backend = ctx.text_embeddings()
            sims, _ = ctx.cached("knn10", lambda: similarity_topk(emb, 10, ctx.gpu))
            top1 = sims[:, 0] if sims.shape[1] else np.zeros(len(emb))
            para = float(((top1 >= 0.80) & (top1 < 0.95)).mean())
            vals.update({"paraphrase_neighbour_rate": para, "median_nn_similarity": float(np.median(top1))})
            if y is not None:
                valid = y.notna().to_numpy()
                texts = np.array(ctx.ds.texts(2000), dtype=object)[valid]
                ys = y[valid].astype(str).to_numpy()
                vc = pd.Series(ys).value_counts()
                k = np.isin(ys, vc[vc >= 4].index)
                texts, ys = texts[k], ys[k]
                if len(set(ys)) >= 2 and len(ys) >= 40:
                    tr, te = train_test_split(np.arange(len(ys)), test_size=min(0.3, 2000 / len(ys)), stratify=ys, random_state=seed)
                    rng = random.Random(seed)
                    noisy = [_perturb(t, rng) for t in texts[te]]
                    if "tfidf" in backend:
                        from sklearn.feature_extraction.text import TfidfVectorizer
                        from sklearn.pipeline import make_pipeline
                        clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2), LogisticRegression(max_iter=2000))
                        clf.fit(list(texts[tr]), ys[tr])
                        a0, a1 = clf.score(list(texts[te]), ys[te]), clf.score(noisy, ys[te])
                        method = "objective"
                    else:
                        E = emb[valid][k]
                        clf = LogisticRegression(max_iter=3000).fit(E[tr], ys[tr])
                        En = ctx.hub.embed_texts(noisy)
                        a0, a1 = clf.score(E[te], ys[te]), clf.score(En, ys[te])
                    drop = max(0.0, a0 - a1)
                    vals.update({"clean_accuracy": a0, "noisy_accuracy": a1, "accuracy_drop": drop})
                    parts.append((lin(drop, 0.01, 0.2), 2.0))
                    parts.append((lin(para, 0.15, 0.0), 0.5))
        elif y is not None and ctx.ds.roles["numeric"]:
            from sklearn.ensemble import HistGradientBoostingClassifier
            from .proxy import tabular_matrix
            r = ctx.ds.roles
            num = [c for c in r["numeric"] if c not in r["protected"]]
            cat = [c for c in r["categorical"] if c not in r["protected"]]
            valid = y.notna().to_numpy()
            X = tabular_matrix(ctx.ds.df[valid], num, cat)
            ys = y[valid].astype(str).to_numpy()
            vc = pd.Series(ys).value_counts()
            k = np.isin(ys, vc[vc >= 4].index)
            X, ys = X[k], ys[k]
            tr, te = train_test_split(np.arange(len(ys)), test_size=0.3, stratify=ys, random_state=seed)
            clf = HistGradientBoostingClassifier(random_state=seed).fit(X[tr], ys[tr])
            Xn = X[te].copy()
            Xn[:, : len(num)] += np.random.default_rng(seed).normal(0, 0.1, size=(len(te), len(num)))
            a0, a1 = clf.score(X[te], ys[te]), clf.score(Xn, ys[te])
            drop = max(0.0, a0 - a1)
            vals.update({"clean_accuracy": a0, "noisy_accuracy": a1, "accuracy_drop": drop})
            parts.append((lin(drop, 0.01, 0.2), 2.0))
            method, backend = "objective", "HistGradientBoosting"
        if not parts:
            raise Skip("needs labelled data for a perturbation test (unlabelled data: use the LLM judge / downstream evals)")
        return self.result(score=wmean(parts), values=vals, method=method, backend=backend)


# ----------------------------------------------------------------------------- reliability

def krippendorff_alpha_nominal(data: np.ndarray) -> float:
    """data: [items, annotators] with np.nan for missing; nominal level."""
    vals = [v for v in np.unique(data[~pd.isna(data)])]
    idx = {v: i for i, v in enumerate(vals)}
    k = len(vals)
    if k < 2:
        return 1.0
    o = np.zeros((k, k))
    for row in data:
        r = [idx[v] for v in row if not pd.isna(v)]
        m = len(r)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[r[a], r[b]] += 1 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    do = (n - np.trace(o)) / n
    de = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return float(1 - do / de) if de > 0 else 1.0


@register
class Reliability(Metric):
    id = "rai.reliability"
    name = "Annotation reliability & statistical sufficiency"
    dimension = "reliability"
    description = ("Inter-annotator agreement (Krippendorff's α) when annotator columns exist, cross-source label "
                   "consistency (Jensen–Shannon divergence between source files), per-class sample sufficiency "
                   "(95% CI half-width of class proportions) and overall sample size adequacy.")
    references = "Krippendorff 2011; Artstein & Poesio 2008; Paullada et al. 2021"

    def compute(self, ctx):
        df, r = ctx.ds.df, ctx.ds.roles
        vals, parts, tables = {}, [], {}
        ann = [c for c in r.get("annotators") or [] if c in df.columns]
        if len(ann) >= 2:
            a = krippendorff_alpha_nominal(df[ann].astype(object).where(df[ann].notna(), np.nan).to_numpy())
            vals["krippendorff_alpha"] = a
            parts.append((lin(a, 0.8, 0.4), 2.0))
        y = ctx.ds.label()
        if y is not None:
            vc = y.astype(str).value_counts()
            n = vc.sum()
            p = vc / n
            half = 1.96 * np.sqrt(p * (1 - p) / n)
            vals["max_class_ci_halfwidth"] = float(half.max())
            vals["min_class_count"] = int(vc.min())
            parts.append((lin(float(np.log10(max(1, vc.min()))), 3, 1), 1.0))
            if "__source_file" in df.columns and df["__source_file"].nunique() > 1:
                from scipy.spatial.distance import jensenshannon
                ct = pd.crosstab(df["__source_file"], y.astype(str))
                ct = ct[ct.sum(1) >= 30]
                if len(ct) > 1:
                    glob = ct.sum(0) / ct.sum().sum()
                    js = [float(jensenshannon(row / row.sum(), glob)) for _, row in ct.iterrows()]
                    vals["max_source_label_js"] = max(js)
                    parts.append((lin(max(js), 0.05, 0.4), 1.0))
                    tables["label_shift_by_source"] = [{"source": s, "js_divergence": round(j, 4)} for s, j in zip(ct.index, js)]
            if "text" in ctx.ds.modalities and "knn10" in ctx._cache:
                _, nn = ctx._cache["knn10"]
                ya = y.astype(str).to_numpy()
                vals["knn10_label_agreement"] = float(np.mean([(ya[nn[i]] == ya[i]).mean() for i in range(len(ya))]))
        n = ctx.ds.n
        vals["rows"] = n
        if not parts:
            raise Skip("needs labels or annotator columns (sample size alone is covered by task fitness)")
        parts.append((lin(np.log10(max(n, 1)), 4, 2), 0.5))
        return self.result(score=wmean(parts), values=vals, tables=tables)
