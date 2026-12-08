"""Task-fitness metrics: is the dataset useful for the intended ML / DL / GenAI task?"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from .base import Metric, Skip, entropy_norm, lin, register, wmean
from ..gpu import oom_guard
from .lexicons import REFUSALS, tokenize
from .proxy import oof_proba, proxy_features, tabular_matrix

CLS_TASKS = {"classification", "image_classification", "audio_classification", "nlp"}
LLM_TASKS = {"llm_finetune", "qa", "summarization", "preference"}


@register
class ClassificationFitness(Metric):
    id = "task.classification"
    name = "Classification fitness (proxy learnability)"
    dimension = "task_fitness"
    method = "model"
    tasks = CLS_TASKS
    description = ("Out-of-fold macro-F1 of a proxy model (GPU softmax regression on embeddings or gradient boosting on "
                   "tabular features) vs. majority baseline, learning-curve slope (does more data still help?), "
                   "per-class sample sufficiency and embedding-space class separability (silhouette).")
    references = "Swayamdipta et al. 2020 (Dataset Cartography); Ethayarajh et al. 2022 (V-usable information)"

    def lane_for(self, ctx):
        return "gpu" if ctx.ds.modalities & {"text", "image"} else "cpu"

    def applicable(self, ctx):
        ok, why = super().applicable(ctx)
        return (ok and ctx.ds.roles.get("label") is not None, why or "needs label")

    def compute(self, ctx):
        X, backend = proxy_features(ctx)
        y = ctx.ds.label()
        valid = y.notna().to_numpy()
        res = ctx.cached("oof_label", lambda: oof_proba(ctx, X[valid], y[valid]))
        lift = res["macro_f1"] - res["majority_macro_f1"]
        vc = y.astype(str).value_counts()
        vals = {"proxy_macro_f1": res["macro_f1"], "proxy_accuracy": res["accuracy"], "majority_macro_f1": res["majority_macro_f1"],
                "macro_f1_lift": lift, "min_samples_per_class": int(vc.min()), "n_classes": len(vc), "proxy": res["backend"],
                "features": backend}
        # learning curve on 25/50/100% of training folds (cheap linear model)
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split
        Xv = X[valid][res["mask"]]
        yv = res["y"]
        curve = []
        try:
            tr, te = train_test_split(np.arange(len(yv)), test_size=0.25, stratify=yv, random_state=ctx.cfg.run.seed)
            rng = np.random.default_rng(ctx.cfg.run.seed)
            for frac in (0.25, 0.5, 1.0):
                sub = rng.choice(tr, max(len(set(yv)) * 2, int(len(tr) * frac)), replace=False)
                if len(set(yv[sub])) < len(set(yv)):
                    continue
                m = LogisticRegression(max_iter=1500).fit(Xv[sub], yv[sub])
                curve.append({"train_fraction": frac, "macro_f1": round(f1_score(yv[te], m.predict(Xv[te]), average="macro"), 4)})
            if len(curve) >= 2:
                vals["learning_curve_gain_last_doubling"] = curve[-1]["macro_f1"] - curve[-2]["macro_f1"]
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            pass
        try:
            from sklearn.metrics import silhouette_score
            n = min(3000, len(yv))
            sel = np.random.default_rng(0).choice(len(yv), n, replace=False)
            vals["silhouette"] = float(silhouette_score(Xv[sel], yv[sel], metric="cosine"))
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            pass
        score = wmean([(lin(lift, 0.45, 0.0), 2.0), (lin(math.log10(max(1, vc.min())), 2.5, 0.7), 1.0),
                       (lin(vals.get("learning_curve_gain_last_doubling", 0.0), 0.0, 0.15), 0.3)])
        return self.result(score=score, values=vals, tables={"learning_curve": curve}, backend=res["backend"])


@register
class RegressionFitness(Metric):
    id = "task.regression"
    name = "Regression fitness"
    dimension = "task_fitness"
    method = "model"
    tasks = {"regression"}
    description = "Cross-validated R² / MAE of a gradient-boosting proxy vs. mean baseline, target skew/kurtosis, outlier share, strongest feature correlations."

    def compute(self, ctx):
        from scipy.stats import kurtosis, skew
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import KFold, cross_val_predict
        y = pd.to_numeric(ctx.ds.target(), errors="coerce")
        valid = y.notna().to_numpy()
        yv = y[valid].to_numpy()
        r = ctx.ds.roles
        excl = {r.get("target")} | set(r.get("protected") or [])
        X = tabular_matrix(ctx.ds.df[valid], [c for c in r["numeric"] if c not in excl], [c for c in r["categorical"] if c not in excl])
        if "text" in ctx.ds.modalities:
            e, _ = ctx.text_embeddings()
            X = np.hstack([X, e[valid]]) if X.size else e[valid]
        if X.shape[1] == 0:
            raise Skip("no features")
        model = HistGradientBoostingRegressor(random_state=ctx.cfg.run.seed) if X.shape[1] < 200 else Ridge(alpha=1.0)
        pred = cross_val_predict(model, X, yv, cv=KFold(5, shuffle=True, random_state=ctx.cfg.run.seed))
        ss = ((yv - yv.mean()) ** 2).sum()
        r2 = 1 - ((yv - pred) ** 2).sum() / ss if ss else 0
        mae, mae0 = float(np.abs(yv - pred).mean()), float(np.abs(yv - np.median(yv)).mean())
        num = ctx.ds.df[valid][[c for c in r["numeric"] if c not in excl]].apply(pd.to_numeric, errors="coerce")
        corr = num.corrwith(pd.Series(yv, index=num.index)).abs().sort_values(ascending=False).head(10) if not num.empty else pd.Series(dtype=float)
        vals = {"cv_r2": float(r2), "mae": mae, "baseline_mae": mae0, "target_skew": float(skew(yv)), "target_kurtosis": float(kurtosis(yv)),
                "rows": int(valid.sum())}
        score = wmean([(lin(r2, 0.7, 0.0), 2.0), (lin(abs(vals["target_skew"]), 1, 5), 0.5), (lin(math.log10(valid.sum()), 3.5, 2), 0.5)])
        return self.result(score=score, values=vals, tables={"feature_target_correlation": [{"feature": k, "abs_corr": round(float(v), 4)} for k, v in corr.items()]})


def _roles_ok(roles: list[str]) -> bool:
    if not roles:
        return False
    norm = ["user" if r in ("human", "user") else "assistant" if r in ("gpt", "assistant", "bot", "model") else r for r in roles]
    body = [r for r in norm if r != "system"]
    if not body or body[0] != "user" or body[-1] != "assistant":
        return False
    return all(a != b for a, b in zip(body, body[1:]))


@register
class LLMFinetuneFitness(Metric):
    id = "task.llm_finetune"
    name = "LLM fine-tuning fitness"
    dimension = "task_fitness"
    method = "objective"
    tasks = LLM_TASKS
    description = ("Instruction/chat data readiness: format validity (role order, empty turns), token-length "
                   "distribution with the target tokenizer and truncation rate at max_seq_len, tokenizer fertility, "
                   "response/prompt length ratio, refusal & 'as an AI' artefacts, duplicate prompts, prompt topic "
                   "diversity, and (preference data) identical pairs and length bias of chosen responses.")
    references = "Zhou et al. 2023 (LIMA); Chen et al. 2024 (AlpaGasus); Singhal et al. 2023 (length bias in RLHF)"

    def compute(self, ctx):
        r = ctx.ds.roles
        df = ctx.ds.df
        vals, parts, tables = {}, [], {}
        if r.get("messages"):
            from ..data.dataset import messages_to_text
            roles = [messages_to_text(m)[2] for m in df[r["messages"]]]
            valid_fmt = float(np.mean([_roles_ok(x) for x in roles]))
            vals["chat_format_valid_rate"] = valid_fmt
            vals["mean_turns"] = float(np.mean([len(x) for x in roles]))
            parts.append((lin(valid_fmt, 0.99, 0.7), 1.5))
        p, s = ctx.ds.prompt_response()
        if r.get("chosen") and r.get("rejected"):
            from ..data.dataset import _to_str
            ch = df[r["chosen"]].map(_to_str)
            rj = df[r["rejected"]].map(_to_str)
            same = float((ch.str.strip() == rj.str.strip()).mean())
            longer = float((ch.str.len() > rj.str.len()).mean())
            vals.update({"identical_pair_rate": same, "chosen_longer_rate": longer})
            parts += [(lin(same, 0, 0.05), 1.5), (lin(abs(longer - 0.5), 0.1, 0.4), 1.0)]
            if not any(s):
                s = ch.tolist()
        empty_p = float(np.mean([not x.strip() for x in p]))
        empty_r = float(np.mean([not x.strip() for x in s]))
        vals.update({"empty_prompt_rate": empty_p, "empty_response_rate": empty_r})
        parts += [(lin(empty_r, 0, 0.05), 1.5), (lin(empty_p, 0, 0.05), 1.0 if r.get("prompt") or r.get("messages") else 0)]
        full = [a + "\n" + b for a, b in zip(p, s)]
        max_len = int(ctx.cfg.task.max_seq_len)
        try:
            tok = ctx.hub.tokenizer()
            idx = ctx.sample_indices(20_000, self.id)
            ntok = np.array([len(x) for x in tok([full[i] for i in idx], add_special_tokens=True)["input_ids"]])
            words = np.array([max(1, len(full[i].split())) for i in idx])
            vals["tokenizer"] = getattr(tok, "name_or_path", "")
            vals["tokenizer_fertility"] = float((ntok / words).mean())
            parts.append((lin(vals["tokenizer_fertility"], 1.6, 4.0), 0.7))
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            ntok = np.array([int(len(x.split()) * 1.4) for x in full])
            vals["tokenizer"] = "approx(words*1.4)"
        trunc = float((ntok > max_len).mean())
        vals.update({"median_tokens": float(np.median(ntok)), "p95_tokens": float(np.percentile(ntok, 95)),
                     "max_tokens": int(ntok.max()), "truncation_rate_at_max_seq_len": trunc, "max_seq_len": max_len,
                     "est_total_tokens": int(np.mean(ntok) * len(full))})
        parts.append((lin(trunc, 0.01, 0.2), 1.0))
        ratio = np.array([len(b) / max(1, len(a)) for a, b in zip(p, s) if a.strip()])
        if len(ratio):
            vals["median_response_prompt_char_ratio"] = float(np.median(ratio))
            short = float(np.mean([len(x.split()) < 3 for x in s]))
            vals["very_short_response_rate"] = short
            parts.append((lin(short, 0.02, 0.3), 0.7))
        refusal = float(np.mean([any(k in x.lower()[:300] for k in REFUSALS) for x in s]))
        vals["refusal_or_ai_artifact_rate"] = refusal
        parts.append((lin(refusal, 0.01, 0.15), 1.0))
        np_ = pd.Series([re.sub(r"\s+", " ", x.strip().lower()) for x in p])
        dupp = float(np_[np_ != ""].duplicated().mean())
        vals["duplicate_prompt_rate"] = dupp
        parts.append((lin(dupp, 0.01, 0.3), 1.0))
        fw = Counter(" ".join(tokenize(x)[:2]) for x in p if x.strip())
        vals["prompt_opening_bigram_entropy"] = entropy_norm(fw.values())
        tables["top_prompt_openings"] = [{"opening": k, "count": v} for k, v in fw.most_common(10)]
        parts.append((100 * vals["prompt_opening_bigram_entropy"], 0.5))
        n = len(p)
        vals["examples"] = n
        parts.append((lin(math.log10(max(1, n)), 3.0, 1.5), 0.5))
        return self.result(score=wmean(parts), values=vals, tables=tables)


@register
class PretrainingFitness(Metric):
    id = "task.pretraining"
    name = "Pre-training / corpus fitness"
    dimension = "task_fitness"
    tasks = {"pretraining", "tabular_profile"}
    modalities = {"text"}
    description = "Corpus size in tokens, document-length distribution, tokenizer fertility, share of documents passing quality rules and dedup."

    def compute(self, ctx):
        from .quality import gopher_flags
        texts = ctx.ds.texts(100_000)
        idx = ctx.sample_indices(10_000, self.id)
        sample = [texts[i] for i in idx]
        pass_rate = float(np.mean([not gopher_flags(t) for t in sample]))
        words = np.array([len(t.split()) for t in sample])
        vals = {"docs": len(texts), "median_words": float(np.median(words)), "p95_words": float(np.percentile(words, 95)),
                "quality_pass_rate": pass_rate}
        try:
            tok = ctx.hub.tokenizer()
            nt = np.array([len(x) for x in tok(sample)["input_ids"]])
            vals["tokenizer_fertility"] = float((nt / np.maximum(1, words)).mean())
            vals["est_total_tokens"] = int(nt.mean() * ctx.ds.meta.get("total_rows", len(texts)) or len(texts))
        except Exception as _oom_e:  # noqa: BLE001
            oom_guard(_oom_e)
            vals["est_total_tokens"] = int(words.mean() * 1.4 * (ctx.ds.meta.get("total_rows") or len(texts)))
        dup = pd.Series([t.strip().lower() for t in sample]).duplicated().mean()
        score = wmean([(100 * pass_rate, 2.0), (lin(dup, 0, 0.2), 1.0), (lin(math.log10(max(1, vals["est_total_tokens"])), 8, 5), 0.5),
                       (lin(vals.get("tokenizer_fertility", 1.5), 1.6, 4.0), 0.5)])
        return self.result(score=score, values=vals)


def _boxes(obj) -> tuple[list, list, str]:
    if obj is None or (isinstance(obj, float) and np.isnan(obj)):
        return [], [], "xywh"
    if isinstance(obj, dict):
        b = obj.get("bbox") if obj.get("bbox") is not None else obj.get("bboxes", [])
        c = obj.get("category") if obj.get("category") is not None else obj.get("label", obj.get("categories", []))
        return [list(map(float, x)) for x in list(b)], list(c) if c is not None else [], obj.get("format", "auto")
    if isinstance(obj, (list, np.ndarray)) and len(obj) and isinstance(obj[0], dict):
        return [list(map(float, o.get("bbox", []))) for o in obj], [o.get("category", o.get("label")) for o in obj], "xywh"
    return [], [], "xywh"


@register
class DetectionFitness(Metric):
    id = "task.object_detection"
    name = "Object-detection annotation fitness"
    dimension = "task_fitness"
    tasks = {"object_detection"}
    description = ("Images without annotations, boxes per image, invalid/degenerate boxes, out-of-bounds boxes, "
                   "COCO small/medium/large mix, instance-level class imbalance, duplicate boxes (IoU>0.95) and "
                   "box-centre spatial coverage.")
    references = "Lin et al. 2014 (COCO); Northcutt et al. 2023 (label errors in detection)"

    def compute(self, ctx):
        from ..data import load_image
        col = ctx.ds.roles["bbox"]
        df = ctx.ds.df
        n_img = len(df)
        no_ann, invalid, oob, dupb, total = 0, 0, 0, 0, 0
        areas, cats, centres = [], Counter(), []
        for i, obj in enumerate(df[col].tolist()):
            boxes, c, fmt = _boxes(obj)
            if not boxes:
                no_ann += 1
                continue
            W = df["width"].iloc[i] if "width" in df.columns and pd.notna(df["width"].iloc[i]) else None
            H = df["height"].iloc[i] if "height" in df.columns and pd.notna(df["height"].iloc[i]) else None
            if fmt == "yolo" or (W is None and all(max(b) <= 1.0 for b in boxes)):
                if W is None and i < 3000:
                    try:
                        W, H = load_image(df[ctx.ds.roles["image"][0]].iloc[i], ctx.ds.base_dir).size
                    except Exception:
                        W = H = None
                boxes = [[(b[0] - b[2] / 2) * (W or 1), (b[1] - b[3] / 2) * (H or 1), b[2] * (W or 1), b[3] * (H or 1)] for b in boxes]
            elif fmt == "auto" and all(b[2] > b[0] and b[3] > b[1] for b in boxes) and W is not None and any(b[2] > W * 0.5 for b in boxes):
                boxes = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]  # xyxy -> xywh heuristic
            cats.update(map(str, c))
            for j, (x, y, w, h) in enumerate(boxes):
                total += 1
                if w <= 1 or h <= 1:
                    invalid += 1
                    continue
                if W is not None and H is not None and (x < -1 or y < -1 or x + w > W + 1 or y + h > H + 1):
                    oob += 1
                areas.append(w * h)
                if W and H:
                    centres.append(((x + w / 2) / W, (y + h / 2) / H))
                for k in range(j):
                    a = boxes[k]
                    ix = max(0, min(x + w, a[0] + a[2]) - max(x, a[0]))
                    iy = max(0, min(y + h, a[1] + a[3]) - max(y, a[1]))
                    inter = ix * iy
                    u = w * h + a[2] * a[3] - inter
                    if u > 0 and inter / u > 0.95 and (not c or str(c[j]) == str(c[k])):
                        dupb += 1
                        break
        if total == 0:
            raise Skip("no boxes parsed")
        areas = np.array(areas)
        small, large = float((areas < 32 ** 2).mean()), float((areas > 96 ** 2).mean())
        cov = 0.0
        if centres:
            hgrid = np.histogram2d([c[0] for c in centres], [c[1] for c in centres], bins=5, range=[[0, 1], [0, 1]])[0]
            cov = entropy_norm(hgrid.flatten())
        vals = {"images": n_img, "boxes": total, "boxes_per_image": total / max(1, n_img - no_ann), "images_without_boxes_rate": no_ann / n_img,
                "invalid_box_rate": invalid / total, "out_of_bounds_rate": oob / total, "duplicate_box_rate": dupb / total,
                "small_share": small, "medium_share": 1 - small - large, "large_share": large, "classes": len(cats),
                "instance_imbalance_ratio": max(cats.values()) / max(1, min(cats.values())) if cats else None, "centre_coverage_entropy": cov}
        score = wmean([(lin(vals["invalid_box_rate"], 0, 0.05), 1.5), (lin(vals["out_of_bounds_rate"], 0, 0.05), 1),
                       (lin(vals["duplicate_box_rate"], 0, 0.05), 1), (lin(vals["images_without_boxes_rate"], 0.02, 0.4), 0.7),
                       (100 * entropy_norm(list(cats.values())) if len(cats) > 1 else 50, 1), (100 * cov, 0.3)])
        return self.result(score=score, values=vals, tables={"instances_per_class": [{"class": k, "instances": v} for k, v in cats.most_common(30)]})


@register
class ASRFitness(Metric):
    id = "task.asr"
    name = "Speech dataset fitness"
    dimension = "task_fitness"
    tasks = {"asr", "audio", "audio_classification"}
    description = "Total hours, transcript coverage, speaking-rate outliers (chars/sec → misalignment), >30 s clips, sample-rate consistency."

    def compute(self, ctx):
        from .media import audio_stats
        st = audio_stats(ctx)
        texts = ctx.ds.texts()
        ok = [i for i, s in enumerate(st) if s["ok"]]
        if not ok:
            raise Skip("no decodable audio")
        dur = np.array([st[i]["dur"] for i in ok])
        has_t = np.array([bool(texts[i].strip()) for i in ok]) if "text" in ctx.ds.modalities else np.zeros(len(ok), bool)
        cps = np.array([len(texts[i]) / max(0.1, st[i]["dur"]) for i in ok]) if has_t.any() else np.array([])
        out = float(((cps < 3) | (cps > 30)).mean()) if len(cps) else 0.0
        vals = {"hours": float(dur.sum() / 3600), "transcript_coverage": float(has_t.mean()), "speaking_rate_outlier_rate": out,
                "median_chars_per_sec": float(np.median(cps)) if len(cps) else None, "over_30s_rate": float((dur > 30).mean())}
        score = wmean([(100 * vals["transcript_coverage"], 1.5 if ctx.task == "asr" else 0), (lin(out, 0.02, 0.3), 1),
                       (lin(vals["over_30s_rate"], 0.05, 0.5), 0.5), (lin(math.log10(max(vals["hours"], 0.01)), 2, -1), 1)])
        return self.result(score=score, values=vals)


@register
class CaptioningFitness(Metric):
    id = "task.captioning"
    name = "Image-caption / generic vision fitness"
    dimension = "task_fitness"
    tasks = {"captioning", "cv"}
    modalities = {"image"}
    description = "Caption length and lexical diversity, images per caption coverage, dataset size adequacy (alignment scored separately)."

    def compute(self, ctx):
        n = ctx.ds.n
        vals, parts = {"images": n}, [(lin(math.log10(max(1, n)), 4, 2), 1.0)]
        if "text" in ctx.ds.modalities:
            caps = ctx.ds.texts()
            L = np.array([len(c.split()) for c in caps])
            toks = [w for c in caps for w in tokenize(c)]
            d2 = len(set(zip(toks, toks[1:]))) / max(1, len(toks) - 1)
            vals.update({"median_caption_words": float(np.median(L)), "empty_caption_rate": float((L == 0).mean()), "caption_distinct_2": d2})
            parts += [(lin(vals["empty_caption_rate"], 0, 0.1), 1), (lin(d2, 0.5, 0.05), 1), (lin(abs(np.median(L) - 15), 5, 40), 0.5)]
        return self.result(score=wmean(parts), values=vals)
