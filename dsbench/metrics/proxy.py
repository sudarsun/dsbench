"""Proxy-model utilities: feature building and out-of-fold predictions (GPU softmax regression or sklearn)."""
from __future__ import annotations

import logging

import numpy as np

from ..gpu import oom_guard
import pandas as pd

log = logging.getLogger("dsbench.proxy")


def tabular_matrix(df: pd.DataFrame, numeric: list[str], categorical: list[str], max_levels: int = 50) -> np.ndarray:
    parts = []
    if numeric:
        X = df[numeric].apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median()).fillna(0.0)
        sd = X.std().replace(0, 1)
        parts.append(((X - X.mean()) / sd).to_numpy(np.float32))
    for c in categorical:
        s = df[c].astype(str)
        top = s.value_counts().index[:max_levels]
        parts.append(pd.get_dummies(s.where(s.isin(top), "__other__")).to_numpy(np.float32))
    return np.hstack(parts) if parts else np.zeros((len(df), 0), np.float32)


def proxy_features(ctx) -> tuple[np.ndarray, str]:
    def build():
        ds = ctx.ds
        mats, names = [], []
        if "text" in ds.modalities:
            e, b = ctx.text_embeddings()
            mats.append(e)
            names.append(b)
        if "image" in ds.modalities:
            try:
                e, ok, b = ctx.image_embeddings()
                mats.append(e)
                names.append(b)
            except Exception as ex:  # noqa: BLE001
                oom_guard(ex)
                log.info("image embeddings unavailable: %s", ex)
        r = ds.roles
        excl = {r.get("label"), r.get("target")} | set(r.get("protected") or [])
        num = [c for c in r["numeric"] if c not in excl]
        cat = [c for c in r["categorical"] if c not in excl]
        if num or cat:
            mats.append(tabular_matrix(ds.df, num, cat))
            names.append("tabular")
        if not mats:
            from .base import Skip
            raise Skip("no features available for a proxy model (install torch/transformers for image/text embeddings)")
        return np.hstack(mats).astype(np.float32), "+".join(names)
    return ctx.cached("proxy_features", build)


def _torch_softmax_oof(X, y, n_classes, folds, seed, gpu, epochs=150):
    import torch
    dev = gpu.device
    Xt = torch.from_numpy(X).to(dev)
    yt = torch.from_numpy(y).to(dev)
    n = len(y)
    perm = np.random.default_rng(seed).permutation(n)
    out = np.zeros((n, n_classes), np.float32)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        tr_t, te_t = torch.from_numpy(tr).to(dev), torch.from_numpy(te).to(dev)
        lin = torch.nn.Linear(X.shape[1], n_classes).to(dev)
        opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=epochs, history_size=20, line_search_fn="strong_wolfe")
        xtr, ytr = Xt[tr_t], yt[tr_t]
        with torch.enable_grad():
            def closure():
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(lin(xtr), ytr) + 1e-3 * lin.weight.pow(2).sum()
                loss.backward()
                return loss
            opt.step(closure)
        with torch.no_grad():
            out[te] = torch.softmax(lin(Xt[te_t]), -1).cpu().numpy()
    return out


def oof_proba(ctx, X: np.ndarray, y_raw: pd.Series, folds: int = 5) -> dict:
    """Out-of-fold class probabilities + summary metrics."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    y_str = y_raw.astype(str).to_numpy()
    classes, y = np.unique(y_str, return_inverse=True)
    counts = np.bincount(y)
    keep = counts[y] >= folds
    X, y, y_str = X[keep], y[keep], y_str[keep]
    classes, y = np.unique(y_str, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("need >=2 classes with enough samples")
    seed = int(ctx.cfg.run.seed)
    dense_like = X.shape[1] >= 64 and ctx.gpu.enabled
    if dense_like:
        try:
            proba = _torch_softmax_oof(X, y.astype(np.int64), len(classes), folds, seed, ctx.gpu)
            backend = "gpu-softmax-regression"
        except Exception as e:  # noqa: BLE001
            from ..gpu import is_oom
            if not is_oom(e):
                raise
            log.warning("GPU OOM in proxy model - falling back to CPU logistic regression")
            ctx.gpu.free()
            dense_like = False
    if not dense_like:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=2000, C=1.0) if X.shape[1] >= 64 else HistGradientBoostingClassifier(random_state=seed)
        proba = cross_val_predict(model, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
                                  method="predict_proba", n_jobs=min(folds, ctx.gpu.cpu_workers))
        backend = type(model).__name__
    pred = proba.argmax(1)
    maj = np.bincount(y).argmax()
    return {"proba": proba, "y": y, "classes": classes, "mask": keep, "backend": backend,
            "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "majority_accuracy": float((y == maj).mean()),
            "majority_macro_f1": f1_score(y, np.full_like(y, maj), average="macro")}


def confident_learning_issues(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Northcutt et al. (2021) confident-learning: boolean mask of likely label errors."""
    k = proba.shape[1]
    thr = np.array([proba[y == j, j].mean() if (y == j).any() else 1.0 for j in range(k)])
    above = proba >= thr[None, :]
    masked = np.where(above, proba, -1)
    conf_label = masked.argmax(1)
    has_conf = above.any(1)
    return has_conf & (conf_label != y) & (proba[np.arange(len(y)), y] < thr[y])
