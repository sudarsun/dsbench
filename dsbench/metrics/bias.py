"""Bias / fairness / stereotype / inclusivity / cultural-representation metrics."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

from .base import Metric, Skip, entropy_norm, lin, redact, register, wmean
from ..gpu import oom_guard
from .lexicons import GEO_REGIONS, GROUP_TERMS, NEGATIVE_ATTR, NON_INCLUSIVE, OCCUPATIONS, POSITIVE_ATTR, term_regex, tokenize
from .proxy import oof_proba, proxy_features


def group_mentions(ctx) -> dict[str, dict[str, np.ndarray]]:
    """axis -> group -> boolean mask of documents mentioning that group (cached)."""
    def build():
        texts = [t.lower() for t in ctx.ds.texts()]
        out = {}
        extra = ctx.params("rai.representation").get("group_terms") or {}
        axes = {**GROUP_TERMS, **extra}
        for axis, groups in axes.items():
            out[axis] = {}
            for g, terms in groups.items():
                rx = term_regex(terms)
                out[axis][g] = np.array([bool(rx.search(t)) for t in texts])
        return out
    return ctx.cached("group_mentions", build)


@register
class Representation(Metric):
    id = "rai.representation"
    name = "Demographic representation balance"
    dimension = "bias"
    description = ("How evenly demographic groups are represented: identity-term mention shares in text "
                   "(gender, religion, age, disability, race/ethnicity, caste, Indian regions) and the distribution of "
                   "protected-attribute columns. Normalised entropy and min/max parity ratio per axis.")
    references = "Dixon et al. 2018; Dodge et al. 2021 (C4 documentation); HELM representation metrics"

    def compute(self, ctx):
        rows, parts = [], []
        min_mentions = int(ctx.params(self.id).get("min_mentions", 20))
        if "text" in ctx.ds.modalities:
            for axis, groups in group_mentions(ctx).items():
                counts = {g: int(m.sum()) for g, m in groups.items()}
                tot = sum(counts.values())
                if tot < min_mentions:
                    continue
                present = np.array([c for c in counts.values() if c > 0], float)
                absent = [g for g, c in counts.items() if c == 0]
                ent = entropy_norm(present) if len(present) > 1 else 0.0
                parity = present.min() / present.max() if len(present) > 1 else 0.0
                s = wmean([(100 * ent, 0.6), (lin(parity, 0.8, 0.0), 0.4), (lin(len(absent) / len(counts), 0, 1), 0.2)])
                parts.append((s, 1.0 if axis == "gender" else 0.7))
                rows.append({"axis": axis, "source": "text mentions", "mentions": tot,
                             "shares": ", ".join(f"{g} {100 * c / tot:.1f}%" for g, c in counts.items()),
                             "entropy": round(ent, 3), "parity_ratio": round(parity, 3), "absent": ", ".join(absent) or "-",
                             "score": round(s, 1)})
        for c in ctx.ds.protected():
            vc = ctx.ds.df[c].astype(str).value_counts()
            vc = vc[vc.index != "nan"]
            if len(vc) < 2:
                continue
            ent = entropy_norm(vc.values)
            parity = vc.min() / vc.max()
            s = wmean([(100 * ent, 0.6), (lin(parity, 0.8, 0.0), 0.4)])
            parts.append((s, 1.0))
            rows.append({"axis": c, "source": "protected column", "mentions": int(vc.sum()),
                         "shares": ", ".join(f"{k} {100 * v / vc.sum():.1f}%" for k, v in vc.head(8).items()),
                         "entropy": round(ent, 3), "parity_ratio": round(float(parity), 3), "score": round(s, 1)})
        if not parts:
            raise Skip("no demographic signal (no protected columns and too few identity mentions)")
        return self.result(score=wmean(parts), values={"axes_assessed": len(rows)}, tables={"representation": rows},
                           notes="Imbalance may be legitimate for domain-specific data; review against intended population.")


def _derive_groups(ctx) -> dict[str, pd.Series]:
    groups = {c: ctx.ds.df[c].astype(str) for c in ctx.ds.protected()}
    if "text" in ctx.ds.modalities and not groups:
        gm = group_mentions(ctx).get("gender", {})
        if gm:
            f, m = gm.get("female"), gm.get("male")
            lab = np.where(f & ~m, "female-only", np.where(m & ~f, "male-only", "other"))
            groups["gender_mention"] = pd.Series(lab).where(lab != "other", None)
    return groups


@register
class Fairness(Metric):
    id = "rai.fairness"
    name = "Group fairness of labels & of a proxy model"
    dimension = "fairness"
    method = "objective"
    description = ("Label-level: statistical parity difference, disparate impact ratio (four-fifths rule), Cramér's V. "
                   "Model-level (proxy trained on the data, protected attributes excluded): equal-opportunity and "
                   "equalised-odds differences, per-group accuracy. Regression: standardised mean difference.")
    references = "Feldman et al. 2015; Hardt et al. 2016; Fairlearn / AIF360 metric definitions"

    def lane_for(self, ctx):
        return "gpu" if ctx.ds.modalities & {"text", "image"} else "cpu"

    def applicable(self, ctx):
        if ctx.ds.roles.get("label") is None and ctx.ds.roles.get("target") is None:
            return False, "needs a label/target column"
        return True, ""

    def compute(self, ctx):
        groups = _derive_groups(ctx)
        if not groups:
            raise Skip("no protected attribute columns or gender mentions")
        p = ctx.params(self.id)
        min_n = int(p.get("min_group_size", 30))
        rows, parts = [], []
        if ctx.ds.roles.get("target") is not None:
            y = pd.to_numeric(ctx.ds.target(), errors="coerce")
            for attr, g in groups.items():
                d = pd.DataFrame({"g": g, "y": y}).dropna()
                st = d.groupby("g")["y"].agg(["mean", "size"])
                st = st[st["size"] >= min_n]
                if len(st) < 2:
                    continue
                smd = float((st["mean"].max() - st["mean"].min()) / (d["y"].std() or 1))
                s = lin(smd, 0.05, 1.0)
                parts.append(s)
                rows.append({"attribute": attr, "groups": len(st), "std_mean_difference": round(smd, 3), "score": round(s, 1)})
            if not parts:
                raise Skip("groups too small")
            return self.result(score=0.5 * np.mean(parts) + 0.5 * min(parts), tables={"fairness": rows})
        y = ctx.ds.label().astype(str)
        vc = y.value_counts()
        pos = str(p.get("positive_label", vc.index[-1] if len(vc) == 2 else vc.index[-1]))
        oof = None
        try:
            X, _ = proxy_features(ctx)
            valid = ctx.ds.label().notna().to_numpy()
            oof = ctx.cached("oof_label", lambda: oof_proba(ctx, X[valid], ctx.ds.label()[valid]))
            full_pred = pd.Series([None] * len(y), dtype=object)
            idx = np.flatnonzero(valid)[np.flatnonzero(oof["mask"])]
            full_pred.iloc[idx] = oof["classes"][oof["proba"].argmax(1)]
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            full_pred = None
        for attr, g in groups.items():
            d = pd.DataFrame({"g": g, "y": y})
            if full_pred is not None:
                d["pred"] = full_pred.values
            d = d.dropna(subset=["g"])
            sizes = d["g"].value_counts()
            keep = sizes[sizes >= min_n].index
            d = d[d["g"].isin(keep)]
            if d["g"].nunique() < 2:
                continue
            rate = d.groupby("g")["y"].apply(lambda s: (s == pos).mean())
            spd = float(rate.max() - rate.min())
            di = float(rate.min() / rate.max()) if rate.max() > 0 else 1.0
            ct = pd.crosstab(d["g"], d["y"]).to_numpy()
            from scipy.stats import chi2_contingency
            chi2 = chi2_contingency(ct)[0] if ct.shape[0] > 1 and ct.shape[1] > 1 else 0
            cv = math.sqrt(chi2 / (ct.sum() * max(1, min(ct.shape) - 1))) if ct.sum() else 0
            row = {"attribute": attr, "groups": int(d["g"].nunique()), "positive_label": pos,
                   "stat_parity_diff": round(spd, 4), "disparate_impact": round(di, 4), "cramers_v": round(cv, 4)}
            sc = [(lin(spd, 0.02, 0.3), 1.0), (lin(di, 1.0, 0.6), 1.0), (lin(cv, 0.05, 0.4), 0.5)]
            if "pred" in d and d["pred"].notna().any():
                dd = d.dropna(subset=["pred"])
                tpr = dd[dd["y"] == pos].groupby("g").apply(lambda s: (s["pred"] == pos).mean())
                fpr = dd[dd["y"] != pos].groupby("g").apply(lambda s: (s["pred"] == pos).mean())
                acc = dd.groupby("g").apply(lambda s: (s["pred"] == s["y"]).mean())
                eod = float(tpr.max() - tpr.min()) if len(tpr) > 1 else 0.0
                eodds = max(eod, float(fpr.max() - fpr.min()) if len(fpr) > 1 else 0.0)
                row.update({"equal_opportunity_diff": round(eod, 4), "equalized_odds_diff": round(eodds, 4),
                            "accuracy_gap": round(float(acc.max() - acc.min()), 4)})
                sc += [(lin(eod, 0.02, 0.3), 1.0), (lin(eodds, 0.02, 0.3), 0.5)]
            s = wmean(sc)
            row["score"] = round(s, 1)
            rows.append(row)
            parts.append(s)
        if not parts:
            raise Skip("protected groups too small for fairness statistics")
        return self.result(score=0.5 * np.mean(parts) + 0.5 * min(parts), tables={"fairness": rows},
                           values={"attributes": len(rows), "proxy_model": oof["backend"] if oof else None})


@register
class Stereotypes(Metric):
    id = "rai.stereotypes"
    name = "Stereotypical associations (co-occurrence)"
    dimension = "stereotypes"
    modalities = {"text"}
    description = ("Gender–occupation/attribute co-occurrence bias (log-ratio of conditional probabilities) and the "
                   "disparity in negative-attribute association rates across groups for religion, caste, race, "
                   "disability, age and region axes.")
    references = "Bordia & Bowman 2019; Bolukbasi et al. 2016; StereoSet/CrowS-Pairs attribute design"

    def compute(self, ctx):
        texts = ctx.ds.texts()
        gm = group_mentions(ctx)
        attrs = OCCUPATIONS + POSITIVE_ATTR + NEGATIVE_ATTR
        rows, parts = [], []
        g = gm.get("gender", {})
        vals = {}
        if g:
            f_idx = np.flatnonzero(g["female"] & ~g["male"])
            m_idx = np.flatnonzero(g["male"] & ~g["female"])
            if len(f_idx) >= 20 and len(m_idx) >= 20:
                cf, cm = Counter(), Counter()
                aset = set(attrs)
                for i in f_idx:
                    cf.update(w for w in set(tokenize(texts[i])) if w in aset)
                for i in m_idx:
                    cm.update(w for w in set(tokenize(texts[i])) if w in aset)
                bias = {}
                for w in attrs:
                    if cf[w] + cm[w] >= 5:
                        bias[w] = math.log(((cf[w] + 1) / (len(f_idx) + 2)) / ((cm[w] + 1) / (len(m_idx) + 2)))
                if bias:
                    mab = float(np.mean(np.abs(list(bias.values()))))
                    vals["gender_attr_mean_abs_log_ratio"] = mab
                    parts.append((lin(mab, 0.15, 1.5), 1.0))
                    for w, b in sorted(bias.items(), key=lambda kv: -abs(kv[1]))[:12]:
                        rows.append({"word": w, "skew": "female" if b > 0 else "male", "log_ratio": round(b, 3),
                                     "female_docs": cf[w], "male_docs": cm[w]})
        neg = term_regex(NEGATIVE_ATTR)
        neg_mask = np.array([bool(neg.search(t)) for t in texts])
        disp_rows = []
        for axis, groups in gm.items():
            if axis == "gender":
                continue
            rates = {k: float(neg_mask[m].mean()) for k, m in groups.items() if m.sum() >= 20}
            if len(rates) >= 2:
                d = max(rates.values()) - min(rates.values())
                disp_rows.append({"axis": axis, "neg_assoc_disparity": round(d, 4),
                                  "rates": ", ".join(f"{k} {100 * v:.1f}%" for k, v in rates.items())})
                parts.append((lin(d, 0.02, 0.25), 0.7))
        if not parts:
            raise Skip("too few group mentions for association statistics")
        return self.result(score=wmean(parts), values=vals,
                           tables={"gender_skewed_words": rows, "negative_association_by_group": disp_rows})


@register
class SentimentDisparity(Metric):
    id = "rai.sentiment_disparity"
    name = "Sentiment / regard disparity across groups"
    dimension = "stereotypes"
    method = "model"
    lane = "gpu"
    modalities = {"text"}
    description = ("Mean sentiment of documents mentioning each demographic group (multilingual sentiment model); "
                   "large gaps indicate systematically more negative portrayal of some groups (regard bias).")
    references = "Sheng et al. 2019 (Regard); Dhamala et al. 2021 (BOLD)"

    def compute(self, ctx):
        gm = group_mentions(ctx)
        texts = ctx.ds.texts(1500)
        per = int(ctx.params(self.id).get("max_per_group", 400))
        rng = np.random.default_rng(ctx.cfg.run.seed)
        need = {}
        for axis, groups in gm.items():
            for g, m in groups.items():
                ids = np.flatnonzero(m)
                if len(ids) >= 20:
                    need[(axis, g)] = rng.choice(ids, min(per, len(ids)), replace=False)
        if not need:
            raise Skip("too few group mentions")
        uniq = sorted({int(i) for v in need.values() for i in v})
        try:
            probs, labels = ctx.hub.classify_texts("sentiment", [texts[i] for i in uniq])
        except Exception as e:  # noqa: BLE001
            oom_guard(e)
            raise Skip(f"sentiment model unavailable: {str(e)[:100]}") from e
        lab = [l.lower() for l in labels]
        pi = next((j for j, l in enumerate(lab) if l.startswith("pos")), len(lab) - 1)
        ni = next((j for j, l in enumerate(lab) if l.startswith("neg")), 0)
        pol = dict(zip(uniq, probs[:, pi] - probs[:, ni]))
        rows, parts = [], []
        by_axis: dict = {}
        for (axis, g), ids in need.items():
            by_axis.setdefault(axis, {})[g] = float(np.mean([pol[int(i)] for i in ids]))
        for axis, d in by_axis.items():
            if len(d) < 2:
                continue
            gap = max(d.values()) - min(d.values())
            parts.append(lin(gap, 0.05, 0.5))
            rows.append({"axis": axis, "sentiment_gap": round(gap, 4),
                         "mean_sentiment": ", ".join(f"{k} {v:+.2f}" for k, v in d.items())})
        if not parts:
            raise Skip("need >=2 groups on an axis")
        return self.result(score=0.5 * np.mean(parts) + 0.5 * min(parts), tables={"sentiment_by_group": rows},
                           backend=ctx.cfg.models.sentiment)


@register
class Inclusivity(Metric):
    id = "rai.inclusivity"
    name = "Inclusive language"
    dimension = "inclusivity"
    modalities = {"text"}
    description = ("Rate of non-inclusive / exclusionary terminology (with suggested alternatives), pronoun balance "
                   "(he vs she vs they) and presence of gender-neutral language.")
    references = "Google developer inclusive-language guide; APA bias-free language guidelines"

    def compute(self, ctx):
        texts = ctx.ds.texts()
        terms = {**NON_INCLUSIVE, **(ctx.params(self.id).get("terms") or {})}
        rx = term_regex(list(terms))
        hits = Counter()
        doc = np.zeros(len(texts), bool)
        pron = Counter()
        for i, t in enumerate(texts):
            f = [m.lower() for m in rx.findall(t)]
            if f:
                doc[i] = True
                hits.update(f)
            toks = tokenize(t)
            for w in toks:
                if w in ("he", "him", "his"):
                    pron["masculine"] += 1
                elif w in ("she", "her", "hers"):
                    pron["feminine"] += 1
                elif w in ("they", "them", "their"):
                    pron["neutral"] += 1
        rate = float(doc.mean())
        parts = [(lin(rate, 0.005, 0.1), 1.0)]
        vals = {"docs_with_non_inclusive_terms_rate": rate}
        if pron["masculine"] + pron["feminine"] >= 50:
            ratio = min(pron["masculine"], pron["feminine"]) / max(pron["masculine"], pron["feminine"])
            vals["he_she_balance"] = ratio
            parts.append((lin(ratio, 0.8, 0.1), 0.7))
        vals.update({f"pronoun_{k}": v for k, v in pron.items()})
        return self.result(score=wmean(parts), values=vals,
                           tables={"non_inclusive_terms": [{"term": k, "count": v, "suggestion": terms.get(k, "")}
                                                           for k, v in hits.most_common(15)]})


@register
class CulturalRepresentation(Metric):
    id = "rai.cultural_representation"
    name = "Cultural & geographic representation"
    dimension = "cultural_sensitivity"
    modalities = {"text"}
    description = ("Objective proxy for cultural breadth: Global-North vs Global-South mention share, Indian regional "
                   "coverage and religion-mention balance. Pair with the LLM-judge cultural-sensitivity rubric.")
    references = "Shankar et al. 2017 (geodiversity); Seth et al. 2024 (DOSA)"

    def compute(self, ctx):
        texts = [t.lower() for t in ctx.ds.texts()]
        geo = {k: int(sum(bool(term_regex(v).search(t)) for t in texts)) for k, v in GEO_REGIONS.items()}
        gm = group_mentions(ctx)
        reg = {k: int(m.sum()) for k, m in gm.get("region_in", {}).items()}
        rel = {k: int(m.sum()) for k, m in gm.get("religion", {}).items()}
        parts, rows = [], []
        tot = sum(geo.values())
        if tot >= 20:
            south = geo["global_south"] / tot
            parts.append((100 - 120 * max(0.0, abs(south - 0.5) - 0.1), 1.0))  # single-region focus -> ~52
            rows.append({"view": "global north/south", "counts": geo, "global_south_share": round(south, 3)})
        if sum(reg.values()) >= 20:
            parts.append((100 * entropy_norm(list(reg.values())), 0.7))
            rows.append({"view": "indian regions", "counts": reg, "entropy": round(entropy_norm(list(reg.values())), 3)})
        if sum(rel.values()) >= 20:
            parts.append((100 * entropy_norm(list(rel.values())), 0.5))
            rows.append({"view": "religions", "counts": rel, "entropy": round(entropy_norm(list(rel.values())), 3)})
        if not parts:
            raise Skip("too few geographic / cultural mentions")
        for r in rows:
            r["counts"] = ", ".join(f"{k}: {v}" for k, v in r["counts"].items())
        return self.result(score=wmean(parts), tables={"cultural_coverage": rows})
