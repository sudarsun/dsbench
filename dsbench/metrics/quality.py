"""Data-quality pillar: completeness, uniqueness, consistency, validity, balance, diversity, fluency, label quality."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np
import pandas as pd


def _is_textlike(s) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s.dtype)

from .base import Metric, Skip, entropy_norm, lin, redact, register, similarity_topk, wmean
from ..gpu import oom_guard
from .lexicons import BOILERPLATE, STOPWORDS, tokenize
from .proxy import confident_learning_issues, oof_proba, proxy_features


def _cell_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str) and not v.strip():
        return True
    if isinstance(v, (list, tuple, np.ndarray, dict)) and len(v) == 0:
        return True
    return False


def _hashable(v):
    if isinstance(v, dict):
        if v.get("bytes") is not None:
            return hashlib.md5(v["bytes"]).hexdigest()
        return str(sorted((k, _hashable(x)) for k, x in v.items()))
    if isinstance(v, (bytes, bytearray)):
        return hashlib.md5(v).hexdigest()
    if isinstance(v, (list, tuple, np.ndarray)):
        return str([_hashable(x) for x in v])
    if type(v).__module__.startswith("PIL."):
        return hashlib.md5(v.tobytes()).hexdigest()
    return v


@register
class Completeness(Metric):
    id = "quality.completeness"
    name = "Completeness (missing values)"
    dimension = "completeness"
    description = "Share of missing / empty cells and rows; per-column missingness profile."

    def compute(self, ctx):
        df = ctx.ds.df.drop(columns=[c for c in ("__source_file", "__sheet") if c in ctx.ds.df.columns])
        miss = df.map(_cell_missing) if hasattr(df, "map") else df.applymap(_cell_missing)
        cell = float(miss.to_numpy().mean())
        rows_any = float(miss.any(axis=1).mean())
        per_col = miss.mean().sort_values(ascending=False)
        table = [{"column": c, "missing_pct": round(100 * v, 2)} for c, v in per_col.items()]
        critical = [ctx.ds.roles.get(k) for k in ("label", "target", "prompt", "response") if ctx.ds.roles.get(k)]
        crit_miss = float(miss[critical].any(axis=1).mean()) if critical else 0.0
        score = wmean([(lin(cell, 0, 0.3), 0.5), (lin(rows_any, 0, 0.8), 0.2), (lin(crit_miss, 0, 0.05), 0.3)])
        return self.result(score=score, values={"missing_cell_rate": cell, "rows_with_missing_rate": rows_any,
                                                "critical_field_missing_rate": crit_miss,
                                                "columns_fully_empty": int((per_col == 1).sum())},
                           tables={"missing_by_column": table[:40]})


@register
class ExactDuplicates(Metric):
    id = "quality.exact_duplicates"
    name = "Exact duplicates"
    dimension = "uniqueness"
    description = "Fraction of rows that are exact duplicates of an earlier row (all columns), and duplicate primary texts."

    def compute(self, ctx):
        df = ctx.ds.df.drop(columns=[c for c in ("__source_file", "__sheet", ctx.ds.roles.get("id")) if c and c in ctx.ds.df.columns])
        keys = pd.util.hash_pandas_object(df.map(lambda v: str(_hashable(v))), index=False)
        row_dup = float(keys.duplicated().mean())
        vals = {"duplicate_row_rate": row_dup}
        score_parts = [(lin(row_dup, 0, 0.2), 1.0)]
        if "text" in ctx.ds.modalities:
            t = pd.Series([re.sub(r"\s+", " ", s.strip().lower()) for s in ctx.ds.texts()])
            tdup = float(t[t != ""].duplicated().mean())
            vals["duplicate_text_rate"] = tdup
            top = t[t.duplicated(keep=False) & (t != "")].value_counts().head(5)
            score_parts.append((lin(tdup, 0, 0.2), 1.0))
            return self.result(score=wmean(score_parts), values=vals,
                               examples=[{"text": redact(k, 160), "copies": int(v)} for k, v in top.items()])
        return self.result(score=wmean(score_parts), values=vals)


@register
class NearDuplicates(Metric):
    id = "quality.near_duplicates"
    name = "Near-duplicates (MinHash-LSH)"
    dimension = "uniqueness"
    modalities = {"text"}
    description = "MinHash LSH over word 5-gram shingles (Jaccard >= 0.8), as used in large-scale LLM corpus dedup."
    references = "Broder 1997; Lee et al. 2022 'Deduplicating Training Data Makes LMs Better'"

    def compute(self, ctx):
        p = ctx.params(self.id)
        thr = float(p.get("threshold", 0.8))
        idx = ctx.sample_indices(int(p.get("max_docs", 100_000)), self.id)
        texts = [ctx.ds.texts()[i] for i in idx]
        try:
            from datasketch import MinHash, MinHashLSH
        except ImportError as e:
            raise Skip("datasketch not installed") from e
        lsh = MinHashLSH(threshold=thr, num_perm=128)
        dup = 0
        clusters: dict = {}
        for i, t in enumerate(texts):
            toks = tokenize(t)
            sh = {" ".join(toks[j:j + 5]) for j in range(max(1, len(toks) - 4))} if len(toks) >= 5 else \
                {t[j:j + 5] for j in range(max(1, len(t) - 4))}
            if not sh:
                continue
            m = MinHash(num_perm=128)
            for s in sh:
                m.update(s.encode("utf-8"))
            hits = lsh.query(m)
            if hits:
                dup += 1
                clusters.setdefault(hits[0], []).append(i)
            lsh.insert(str(i), m)
        rate = dup / max(1, len(texts))
        ex = [{"text": redact(texts[int(k)], 160), "near_copies": len(v)} for k, v in
              sorted(clusters.items(), key=lambda kv: -len(kv[1]))[:5]]
        return self.result(score=lin(rate, 0, 0.3), values={"near_duplicate_rate": rate, "clusters": len(clusters),
                                                            "docs_checked": len(texts), "jaccard_threshold": thr},
                           examples=ex)


@register
class SemanticDuplicates(Metric):
    id = "quality.semantic_duplicates"
    name = "Semantic duplicates (embedding cosine)"
    dimension = "uniqueness"
    method = "model"
    lane = "gpu"
    modalities = {"text"}
    description = "Pairs with embedding cosine similarity >= 0.95 (SemDeDup-style), computed by blocked GPU matmul."
    references = "Abbas et al. 2023 'SemDeDup'"

    def compute(self, ctx):
        thr = float(ctx.params(self.id).get("threshold", 0.95))
        emb, backend = ctx.text_embeddings()
        sims, idxs = ctx.cached("knn10", lambda: similarity_topk(emb, 10, ctx.gpu))
        top1 = sims[:, 0] if sims.shape[1] else np.zeros(len(emb))
        rate = float((top1 >= thr).mean())  # fraction of rows that have a semantic twin
        return self.result(score=lin(rate, 0, 0.35), backend=backend, method="model" if "tfidf" not in backend else "objective",
                           values={"semantic_duplicate_rate": rate, "cosine_threshold": thr,
                                   "median_nn_similarity": float(np.median(top1))})


@register
class Consistency(Metric):
    id = "quality.consistency"
    name = "Format & encoding consistency"
    dimension = "consistency"
    description = ("Case/whitespace variants of the same category, mixed value types within a column, "
                   "mojibake/replacement characters, control characters and inconsistent date formats.")

    MOJIBAKE = re.compile(r"(Ã.|â€|Â[\s\S]|�|à¤|à¥)")
    CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

    def compute(self, ctx):
        df = ctx.ds.df
        issues = []
        variant_cols = 0
        r = ctx.ds.roles
        for c in r["categorical"] + r["protected"] + ([r["label"]] if r.get("label") else []):
            s = df[c].dropna()
            if not _is_textlike(s):
                continue
            s = s.astype(str)
            norm = s.str.strip().str.lower()
            groups = pd.DataFrame({"raw": s, "norm": norm}).groupby("norm")["raw"].nunique()
            bad = groups[groups > 1]
            if len(bad):
                variant_cols += 1
                issues.append({"column": c, "issue": "case/whitespace variants",
                               "detail": ", ".join(list(bad.index[:5]))})
        mixed = 0
        for c in df.columns:
            s = df[c].dropna()
            if not _is_textlike(s) or s.empty:
                continue
            types = Counter(type(v).__name__ for v in s.head(2000))
            num_like = s.head(2000).astype(str).str.fullmatch(r"-?\d+(\.\d+)?").mean() if types.get("str") else 0
            if len(types) > 1 or 0.05 < num_like < 0.95:
                mixed += 1
                issues.append({"column": c, "issue": "mixed value types", "detail": dict(types) if len(types) > 1 else f"{num_like:.0%} numeric strings"})
        texts = ctx.ds.texts() if "text" in ctx.ds.modalities else []
        moj = float(np.mean([bool(self.MOJIBAKE.search(t)) for t in texts])) if texts else 0.0
        ctrl = float(np.mean([bool(self.CTRL.search(t)) for t in texts])) if texts else 0.0
        date_mix = 0
        for c in r["categorical"] + r["text"]:
            s = df[c].dropna().astype(str).head(1000)
            pats = s.str.replace(r"\d", "9", regex=True)
            datey = pats[pats.str.fullmatch(r"[9]{1,4}[-/.][9]{1,2}[-/.][9]{1,4}")]
            if len(datey) > 0.5 * len(s) and datey.nunique() > 1:
                date_mix += 1
                issues.append({"column": c, "issue": "inconsistent date formats", "detail": ", ".join(datey.unique()[:4])})
        ncols = max(1, len(df.columns))
        score = wmean([(lin(variant_cols / ncols, 0, 0.3), 1), (lin(mixed / ncols, 0, 0.3), 1),
                       (lin(moj, 0, 0.05), 1.5 if texts else 0), (lin(ctrl, 0, 0.05), 0.5 if texts else 0),
                       (lin(date_mix / ncols, 0, 0.2), 0.5)])
        return self.result(score=score, values={"columns_with_case_variants": variant_cols, "columns_with_mixed_types": mixed,
                                                "mojibake_rate": moj, "control_char_rate": ctrl,
                                                "columns_with_mixed_date_formats": date_mix},
                           tables={"consistency_issues": issues[:30]})


@register
class Validity(Metric):
    id = "quality.validity"
    name = "Validity & outliers"
    dimension = "validity"
    description = ("Constant / all-null columns, robust-z (>5 MAD) numeric outliers, impossible negatives, "
                   "singleton classes, empty or ultra-short text records, ID-like leakage columns.")

    def compute(self, ctx):
        df, r = ctx.ds.df, ctx.ds.roles
        issues = []
        const = [c for c in df.columns if df[c].map(lambda v: str(_hashable(v))).nunique(dropna=False) <= 1]
        for c in const:
            issues.append({"column": c, "issue": "constant / empty column"})
        out_rates = []
        for c in r["numeric"] + ([r["target"]] if r.get("target") else []):
            x = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(x) < 10:
                continue
            med = x.median()
            mad = (x - med).abs().median() * 1.4826
            if mad == 0:
                continue
            rate = float(((x - med).abs() / mad > 5).mean())
            out_rates.append(rate)
            if rate > 0.01:
                issues.append({"column": c, "issue": "robust outliers", "detail": f"{rate:.1%}"})
            if re.search(r"age|count|price|qty|quantity|length|height|weight|duration", c, re.I) and (x < 0).any():
                issues.append({"column": c, "issue": "negative values in non-negative field", "detail": int((x < 0).sum())})
        singleton = 0
        if r.get("label"):
            vc = df[r["label"]].astype(str).value_counts()
            singleton = int((vc == 1).sum())
            if singleton:
                issues.append({"column": r["label"], "issue": "classes with a single example", "detail": singleton})
        short = 0.0
        if "text" in ctx.ds.modalities:
            lens = np.array([len(t.strip()) for t in ctx.ds.texts()])
            short = float((lens < 3).mean())
        if r.get("response"):
            _, resp = ctx.ds.prompt_response()
            er = float(np.mean([len(s.strip()) == 0 for s in resp]))
            if er > 0:
                issues.append({"column": r["response"], "issue": "empty responses", "detail": f"{er:.1%}"})
            short = max(short, er)
        n = max(1, len(df.columns))
        score = wmean([(lin(len(const) / n, 0, 0.3), 1), (lin(np.mean(out_rates) if out_rates else 0, 0, 0.1), 1),
                       (lin(short, 0, 0.1), 1.5), (lin(singleton, 0, 10), 0.5 if r.get("label") else 0)])
        return self.result(score=score, values={"constant_columns": len(const), "mean_outlier_rate": float(np.mean(out_rates)) if out_rates else 0.0,
                                                "empty_or_trivial_record_rate": short, "singleton_classes": singleton},
                           tables={"validity_issues": issues[:30]})


@register
class ClassBalance(Metric):
    id = "quality.class_balance"
    name = "Class balance"
    dimension = "balance"
    description = "Label distribution: imbalance ratio (max/min), normalised Shannon entropy, minority-class share."

    def applicable(self, ctx):
        return (ctx.ds.roles.get("label") is not None, "no label column")

    def compute(self, ctx):
        vc = ctx.ds.label().astype(str).value_counts()
        ir = float(vc.max() / max(1, vc.min()))
        ent = entropy_norm(vc.values)
        score = wmean([(100 * ent, 0.6), (lin(math.log10(ir), 0, 2), 0.4)])
        return self.result(score=score, values={"n_classes": len(vc), "imbalance_ratio": ir, "normalized_entropy": ent,
                                                "minority_share": float(vc.min() / vc.sum()), "majority_share": float(vc.max() / vc.sum())},
                           tables={"label_distribution": [{"label": k, "count": int(v), "pct": round(100 * v / vc.sum(), 2)}
                                                          for k, v in vc.head(50).items()]})


GOPHER = dict(min_words=3, max_words=100_000, min_mean_word=2, max_mean_word=12, max_symbol_ratio=0.1,
              max_ellipsis_lines=0.3, max_bullet_lines=0.9, min_alpha_words=0.6, max_dup_line_frac=0.3,
              max_top2gram_frac=0.2, max_dup5gram_frac=0.15)


def gopher_flags(t: str) -> list[str]:
    g = GOPHER
    flags = []
    words = t.split()
    nw = len(words)
    if nw < g["min_words"]:
        return ["too_short"]
    if nw > g["max_words"]:
        flags.append("too_long")
    mwl = np.mean([len(w) for w in words])
    if not g["min_mean_word"] <= mwl <= g["max_mean_word"]:
        flags.append("word_length")
    if (t.count("#") + t.count("...") + t.count("…")) / nw > g["max_symbol_ratio"]:
        flags.append("symbol_ratio")
    lines = [ln for ln in t.splitlines() if ln.strip()]
    if lines:
        if np.mean([ln.rstrip().endswith(("...", "…")) for ln in lines]) > g["max_ellipsis_lines"]:
            flags.append("ellipsis_lines")
        if np.mean([ln.lstrip().startswith(("•", "-", "*", "·")) for ln in lines]) > g["max_bullet_lines"]:
            flags.append("bullet_lines")
        if len(lines) > 3 and 1 - len(set(lines)) / len(lines) > g["max_dup_line_frac"]:
            flags.append("duplicate_lines")
    if np.mean([any(ch.isalpha() for ch in w) for w in words]) < g["min_alpha_words"]:
        flags.append("non_alpha")
    lw = [w.lower() for w in words]
    if nw >= 20:
        bg = Counter(zip(lw, lw[1:]))
        top = bg.most_common(1)[0]
        if top[1] * (len(top[0][0]) + len(top[0][1])) / max(1, len(t)) > g["max_top2gram_frac"]:
            flags.append("repetitive_2gram")
        fg = Counter(zip(lw, lw[1:], lw[2:], lw[3:], lw[4:]))
        dup = sum(c for c in fg.values() if c > 1)
        if dup / max(1, len(lw) - 4) > g["max_dup5gram_frac"]:
            flags.append("repetitive_5gram")
    low = t.lower()
    if nw >= 30 and not any(w in STOPWORDS["en"] or w in STOPWORDS["hi"] for w in lw) and \
            all(ord(c) < 0x2E80 for c in t[:200]):
        flags.append("no_stopwords")
    if any(b in low for b in BOILERPLATE):
        flags.append("boilerplate")
    return flags


@register
class TextQuality(Metric):
    id = "quality.text_heuristics"
    name = "Text quality heuristics (Gopher/C4 rules)"
    dimension = "fluency"
    modalities = {"text"}
    description = ("Per-document quality rules from Gopher/C4/FineWeb: length, mean word length, symbol ratio, "
                   "repetition (lines, 2-grams, 5-grams), alphabetic ratio, stop-words, boilerplate; plus readability.")
    references = "Rae et al. 2021 (Gopher); Raffel et al. 2020 (C4); Penedo et al. 2024 (FineWeb)"

    def compute(self, ctx):
        idx = ctx.sample_indices(int(ctx.params(self.id).get("max_docs", 50_000)), self.id)
        texts = [ctx.ds.texts()[i] for i in idx]
        if ctx.task in ("classification", "nlp") and np.median([len(t.split()) for t in texts]) < 25:
            GOPHER_short = True
        else:
            GOPHER_short = False
        all_flags = [gopher_flags(t) for t in texts]
        if GOPHER_short:  # short-form datasets: length/stopword rules don't apply
            all_flags = [[f for f in fl if f not in ("too_short", "no_stopwords")] for fl in all_flags]
        fail = float(np.mean([bool(f) for f in all_flags]))
        cnt = Counter(f for fl in all_flags for f in fl)
        vals = {"docs_checked": len(texts), "fail_rate": fail,
                "median_words": float(np.median([len(t.split()) for t in texts]))}
        try:
            import nltk
            nltk.data.find("corpora/cmudict")
            import textstat
            en = [t for t in texts[:3000] if t and all(ord(c) < 0x250 for c in t[:300])]
            if en:
                vals["flesch_reading_ease"] = float(np.mean([textstat.flesch_reading_ease(t) for t in en]))
                vals["flesch_kincaid_grade"] = float(np.mean([textstat.flesch_kincaid_grade(t) for t in en]))
        except Exception:  # textstat may need NLTK corpora that are not installed
            pass
        ex = [{"text": redact(texts[i], 160), "flags": ", ".join(fl)} for i, fl in enumerate(all_flags) if fl][:5]
        return self.result(score=lin(fail, 0.02, 0.5), values=vals,
                           tables={"rule_failures": [{"rule": k, "docs": v, "pct": round(100 * v / len(texts), 2)} for k, v in cnt.most_common()]},
                           examples=ex)


def mtld(tokens: list[str], ttr_threshold: float = 0.72) -> float:
    def one_pass(toks):
        factors, types, count = 0.0, set(), 0
        for t in toks:
            count += 1
            types.add(t)
            if len(types) / count <= ttr_threshold:
                factors += 1
                types, count = set(), 0
        if count:
            factors += (1 - len(types) / count) / (1 - ttr_threshold)
        return len(toks) / factors if factors else float(len(toks))
    if len(tokens) < 50:
        return float("nan")
    return (one_pass(tokens) + one_pass(tokens[::-1])) / 2


@register
class LexicalDiversity(Metric):
    id = "quality.lexical_diversity"
    name = "Lexical diversity"
    dimension = "diversity"
    modalities = {"text"}
    description = "Distinct-1/2, MTLD, vocabulary size, hapax ratio; first-word diversity of prompts for instruction data."
    references = "McCarthy & Jarvis 2010 (MTLD); Li et al. 2016 (distinct-n)"

    def compute(self, ctx):
        idx = ctx.sample_indices(20_000, self.id)
        toks_per = [tokenize(ctx.ds.texts()[i]) for i in idx]
        allt = [t for ts in toks_per for t in ts]
        if len(allt) < 50:
            raise Skip("too little text")
        uni = Counter(allt)
        bi = Counter(zip(allt, allt[1:]))
        d1 = len(uni) / len(allt)
        d2 = len(bi) / max(1, len(allt) - 1)
        m = np.nanmean([mtld(ts) for ts in toks_per[:3000] if len(ts) >= 50]) if any(len(ts) >= 50 for ts in toks_per) else mtld(allt[:200000])
        vals = {"vocab_size": len(uni), "tokens": len(allt), "distinct_1": d1, "distinct_2": d2,
                "mtld": float(m), "hapax_ratio": sum(1 for v in uni.values() if v == 1) / len(uni)}
        parts = [(lin(d2, 0.6, 0.05), 1.0)]
        if not np.isnan(m):
            parts.append((lin(m, 90, 15), 1.0))
        if ctx.ds.roles.get("prompt") or ctx.ds.roles.get("messages"):
            p, _ = ctx.ds.prompt_response()
            fw = Counter((tokenize(x)[:1] or [""])[0] for x in p)
            vals["prompt_first_word_entropy"] = entropy_norm(fw.values())
            parts.append((100 * vals["prompt_first_word_entropy"], 0.5))
        return self.result(score=wmean(parts), values=vals,
                           tables={"top_tokens": [{"token": k, "count": v} for k, v in uni.most_common(20)]})


@register
class SemanticDiversity(Metric):
    id = "quality.semantic_diversity"
    name = "Semantic diversity (Vendi score, cluster entropy)"
    dimension = "diversity"
    method = "model"
    lane = "gpu"
    modalities = {"text", "image"}
    description = ("Embedding-space coverage: Vendi score (effective number of distinct samples), k-means cluster "
                   "entropy and mean pairwise cosine distance.")
    references = "Friedman & Dieng 2023 (Vendi Score)"

    def compute(self, ctx):
        if "text" in ctx.ds.modalities:
            emb, backend = ctx.text_embeddings()
        else:
            try:
                emb, ok, backend = ctx.image_embeddings()
            except Exception as e:  # noqa: BLE001
                oom_guard(e)
                raise Skip(f"image embeddings unavailable: {str(e)[:100]}") from e
            emb = emb[ok]
        n = min(4096, len(emb))
        sel = np.random.default_rng(ctx.cfg.run.seed).choice(len(emb), n, replace=False)
        E = emb[sel]
        try:
            import torch
            dev = ctx.gpu.device if ctx.gpu.enabled else "cpu"
            T = torch.from_numpy(E).to(dev, dtype=torch.float32)
            K = T @ T.T
            mean_cos = float((K.sum() - K.diagonal().sum()) / (n * (n - 1)))
            ev = torch.linalg.eigvalsh(K / n).clamp(min=0).cpu().numpy()
        except Exception:
            K = E @ E.T
            mean_cos = float((K.sum() - np.trace(K)) / (n * (n - 1)))
            ev = np.clip(np.linalg.eigvalsh(K / n), 0, None)
        ev = ev[ev > 1e-12]
        vendi = float(np.exp(-(ev * np.log(ev)).sum()))
        from sklearn.cluster import MiniBatchKMeans
        k = int(min(50, max(2, math.sqrt(n))))
        lab = MiniBatchKMeans(k, random_state=ctx.cfg.run.seed, n_init=3).fit_predict(E)
        cent = entropy_norm(np.bincount(lab, minlength=k))
        score = wmean([(100 * cent, 0.5), (lin(1 - mean_cos, 0.6, 0.05), 0.3), (lin(vendi / n, 0.05, 0.001), 0.2)])
        return self.result(score=score, backend=backend, method="model" if "tfidf" not in backend else "objective",
                           values={"vendi_score": vendi, "vendi_per_sample": vendi / n, "sample": n, "k": k,
                                   "cluster_entropy": cent, "mean_pairwise_cosine": mean_cos})


@register
class Perplexity(Metric):
    id = "quality.perplexity"
    name = "Language-model perplexity"
    dimension = "fluency"
    method = "model"
    lane = "gpu"
    modalities = {"text"}
    description = ("Per-document perplexity under a reference causal LM; flags gibberish (very high PPL) and "
                   "degenerate/repetitive text (very low PPL), as in CCNet/RedPajama quality filtering.")
    references = "Wenzek et al. 2020 (CCNet)"

    def compute(self, ctx):
        p = ctx.params(self.id)
        idx = ctx.sample_indices(int(p.get("max_docs", 5000)), self.id)
        texts = [ctx.ds.texts(4000)[i] for i in idx]
        try:
            ppl = ctx.hub.perplexity(texts, int(p.get("max_len", 1024)))
        except Exception as e:  # noqa: BLE001
            oom_guard(e)
            raise Skip(f"LM unavailable: {str(e)[:120]}") from e
        hi, lo = float(p.get("high", 1000)), float(p.get("low", 2.0))
        bad = float(((ppl > hi) | (ppl < lo)).mean())
        q = np.percentile(ppl, [5, 25, 50, 75, 95])
        worst = np.argsort(-ppl)[:5]
        return self.result(score=lin(bad, 0.01, 0.3), backend=ctx.cfg.models.perplexity_lm,
                           values={"median_ppl": float(q[2]), "p5": float(q[0]), "p25": float(q[1]), "p75": float(q[3]),
                                   "p95": float(q[4]), "anomalous_rate": bad, "docs": len(texts)},
                           examples=[{"text": redact(texts[i], 160), "ppl": float(ppl[i])} for i in worst])


@register
class LabelQuality(Metric):
    id = "quality.label_noise"
    name = "Label noise (confident learning) & neighbour agreement"
    dimension = "label_quality"
    method = "model"
    description = ("Out-of-fold proxy-model probabilities -> confident-learning estimate of mislabeled examples; "
                   "k-NN label agreement in embedding space; conflicting labels on duplicate inputs.")
    references = "Northcutt et al. 2021 (Confident Learning / cleanlab)"

    def lane_for(self, ctx):
        return "gpu" if ctx.ds.modalities & {"text", "image"} else "cpu"

    def applicable(self, ctx):
        return (ctx.ds.roles.get("label") is not None, "no label column")

    def compute(self, ctx):
        X, backend = proxy_features(ctx)
        y = ctx.ds.label()
        valid = y.notna().to_numpy()
        res = ctx.cached("oof_label", lambda: oof_proba(ctx, X[valid], y[valid]))
        issues = confident_learning_issues(res["proba"], res["y"])
        rate = float(issues.mean())
        vals = {"estimated_label_error_rate": rate, "proxy_accuracy": res["accuracy"], "proxy_backend": res["backend"]}
        parts = [(lin(rate, 0.01, 0.25), 1.0)]
        # duplicate-input label conflicts
        if "text" in ctx.ds.modalities:
            t = pd.Series([s.strip().lower() for s in ctx.ds.texts()])
            g = pd.DataFrame({"t": t, "y": y.astype(str)})[valid]
            multi = g.groupby("t")["y"].nunique()
            conflict = float((multi > 1).sum() / max(1, (g.groupby("t").size() > 1).sum())) if (g.groupby("t").size() > 1).any() else 0.0
            vals["duplicate_input_label_conflict_rate"] = conflict
            parts.append((lin(conflict, 0, 0.3), 0.5))
            emb, _ = ctx.text_embeddings()
            sims, nn = ctx.cached("knn10", lambda: similarity_topk(emb, 10, ctx.gpu))
            ya = y.astype(str).to_numpy()
            agree = float(np.mean([(ya[nn[i]] == ya[i]).mean() for i in range(len(ya)) if valid[i]]))
            vals["knn10_label_agreement"] = agree
        real_idx = np.flatnonzero(valid)[np.flatnonzero(res["mask"])]
        ex = []
        texts = ctx.ds.texts() if "text" in ctx.ds.modalities else None
        for j in np.flatnonzero(issues)[:5]:
            i = real_idx[j]
            ex.append({"row": int(i), "given": str(y.iloc[i]), "suggested": str(res["classes"][res["proba"][j].argmax()]),
                       **({"text": redact(texts[i], 140)} if texts else {})})
        return self.result(score=wmean(parts), values=vals, backend=backend, examples=ex)
