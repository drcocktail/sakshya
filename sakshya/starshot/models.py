"""Pure-NumPy selective risk models: standardized L2 Logistic Regression and Gradient-Boosted Trees.

Zero external dependencies beyond numpy so every Starshot model reproduces cleanly in `evaluate.sh`.
"""

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_logreg(X, y, l2=2.0, max_iter=60):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    # Set intercept to empirical log-odds for fast, stable convergence on 0.1%-2% rare-error classes.
    rate = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
    w[0] = np.log(rate / (1.0 - rate))
    pen = np.eye(len(w)) * l2
    pen[0, 0] = 1e-3

    def obj(v):
        z = Z @ v
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * v @ pen @ v)

    for _ in range(max_iter):
        p = _sigmoid(Z @ w)
        g = Z.T @ (p - y) + pen @ w
        H = Z.T @ ((p * (1.0 - p))[:, None] * Z) + pen
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-4 * np.eye(len(w)), g, rcond=None)[0]
        if np.linalg.norm(step) < 1e-7:
            break
        loss0 = obj(w)
        alpha = 1.0
        while alpha > 1e-4 and obj(w - alpha * step) > loss0:
            alpha *= 0.5
        w -= alpha * step
    return dict(kind="logreg", mu=mu.tolist(), sd=sd.tolist(), w=w.tolist())


def predict_logreg(model, X):
    X = np.asarray(X, dtype=float)
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    w = np.asarray(model["w"], dtype=float)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return _sigmoid(Z @ w)


def _fit_tree(X, g, h, max_depth=3, min_child_hess=5.0, lam=5.0, n_bins=16, feat_idx=None):
    """Fit one second-order gradient boosting tree (XGBoost-style exact split gain over quantile bins)."""
    n, d = X.shape
    cols = np.arange(d) if feat_idx is None else np.asarray(feat_idx, dtype=int)

    def node_weight(idx):
        return float(-g[idx].sum() / (h[idx].sum() + lam))

    def build(idx, depth):
        G_tot = float(g[idx].sum())
        H_tot = float(h[idx].sum())
        val = float(-G_tot / (H_tot + lam))
        if depth >= max_depth or len(idx) < 20 or H_tot < 2.0 * min_child_hess:
            return {"leaf": val}
        base_score = (G_tot * G_tot) / (H_tot + lam)
        best_gain = 1e-6
        best_split = None
        Xc = X[idx]
        gc = g[idx]
        hc = h[idx]
        for j in cols:
            col = Xc[:, j]
            cmin, cmax = col.min(), col.max()
            if cmax - cmin < 1e-12:
                continue
            qs = np.unique(np.quantile(col, np.linspace(0.05, 0.95, n_bins)))
            for thr in qs:
                mask = col <= thr
                hl = float(hc[mask].sum())
                hr = H_tot - hl
                if hl < min_child_hess or hr < min_child_hess:
                    continue
                gl = float(gc[mask].sum())
                gr = G_tot - gl
                gain = (gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - base_score
                if gain > best_gain:
                    best_gain = gain
                    best_split = (int(j), float(thr))
        if best_split is None:
            return {"leaf": val}
        j, thr = best_split
        mask = Xc[:, j] <= thr
        return {
            "feat": j,
            "thr": thr,
            "left": build(idx[mask], depth + 1),
            "right": build(idx[~mask], depth + 1),
        }

    return build(np.arange(n), 0)


def _eval_tree(tree, X):
    out = np.empty(len(X), dtype=float)
    def walk(node, idx):
        if len(idx) == 0:
            return
        if "leaf" in node:
            out[idx] = node["leaf"]
            return
        mask = X[idx, node["feat"]] <= node["thr"]
        walk(node["left"], idx[mask])
        walk(node["right"], idx[~mask])
    walk(tree, np.arange(len(X)))
    return out


def fit_gbdt(X, y, n_trees=60, lr=0.08, max_depth=3, min_child_hess=4.0, lam=8.0, subsample=0.8, colsample=0.75, seed=0):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    rate = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
    init = float(np.log(rate / (1.0 - rate)))
    f = np.full(len(X), init, dtype=float)
    trees = []
    n, d = X.shape
    for _ in range(n_trees):
        p = _sigmoid(f)
        g = p - y
        h = np.maximum(p * (1.0 - p), 1e-5)
        r_idx = rng.choice(n, size=max(1, int(subsample * n)), replace=False) if subsample < 1.0 else np.arange(n)
        c_idx = np.sort(rng.choice(d, size=max(1, int(colsample * d)), replace=False)) if colsample < 1.0 else np.arange(d)
        tree = _fit_tree(X[r_idx], g[r_idx], h[r_idx], max_depth=max_depth, min_child_hess=min_child_hess, lam=lam, feat_idx=c_idx)
        f += lr * _eval_tree(tree, X)
        trees.append(tree)
    return dict(kind="gbdt", init=init, lr=lr, trees=trees)


def predict_gbdt(model, X):
    X = np.asarray(X, dtype=float)
    f = np.full(len(X), float(model["init"]), dtype=float)
    lr = float(model["lr"])
    for tree in model["trees"]:
        f += lr * _eval_tree(tree, X)
    return _sigmoid(f)


def predict(model, X):
    if model["kind"] == "logreg":
        return predict_logreg(model, X)
    if model["kind"] == "gbdt":
        return predict_gbdt(model, X)
    if model["kind"] == "blend":
        p = np.zeros(len(X), dtype=float)
        for w, m in zip(model["weights"], model["models"]):
            p += float(w) * predict(m, X)
        return p
    raise ValueError(f"Unknown model kind: {model['kind']}")
