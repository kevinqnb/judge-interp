"""Low-rank bilinear pair probe and its subset aggregators (used by ``relation_set_detection.py``).

A pair is (x, y): the activations of two subset members in the parent's prompt, x the one shown first. The model is
    logit P(valid | x, y) = x_p^T U V^T y_p + b,      x_p = (x - mean) @ comps / scale,
with U, V of shape (k, r) and ``comps`` the top-k principal directions of the TRAIN member activations. The form is
asymmetric (U != V in general): the later member has attended to the earlier one, so the pair is ordered.

Fit (deterministic, no random init):
  1. full-rank W (k, k): L2-regularised logistic regression, convex, L-BFGS.
  2. truncate W to rank r by SVD (U = P_r sqrt(S_r), V = Q_r sqrt(S_r)).
  3. refine (U, V, b) by L-BFGS on the factored objective, started from step 2.
Hyperparameters (rank, l2) are chosen by document-grouped cross-validation on the TRAIN pairs only.

A subset of m members is scored from its m(m-1)/2 pairs (each member pair in shown order):
  ``prod`` = product of the pair probabilities, ``min`` = their minimum.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

AGGREGATORS = ("prod", "min")


def _log_sigmoid(z: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -z)


def _nll(z: np.ndarray, t: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean logistic loss and its gradient w.r.t. the logits (``t`` in {0, 1})."""
    loss = float(np.mean(np.logaddexp(0.0, z) - t * z))
    return loss, (1.0 / (1.0 + np.exp(-z)) - t) / len(z)


def _lbfgs(fun, x0: np.ndarray, max_iter: int, tol: float, what: str) -> np.ndarray:
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "maxfun": 2 * max_iter, "gtol": tol, "ftol": 0.0})   # maxfun is scipy's own cap (default 15000): tie it to max_iter
    assert res.success, f"{what}: L-BFGS did not converge ({res.message}, {res.nit} iterations)"
    return res.x


class Bilinear:
    """A fitted pair model: PCA (``mean``, ``comps`` (d, k), ``scale``) and the bilinear factors ``U``, ``V`` (k, r), ``b``.
    (A plain class: sibling modules are loaded by path without ``sys.modules`` registration, which breaks ``@dataclass``.)"""

    def __init__(self, mean: np.ndarray, comps: np.ndarray, scale: float, U: np.ndarray, V: np.ndarray, b: float):
        self.mean, self.comps, self.scale, self.U, self.V, self.b = mean, comps, scale, U, V, b

    def project(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) @ self.comps / self.scale

    def logit(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Logit of P(valid) for each pair (x[i], y[i]); x the member shown first."""
        assert x.shape == y.shape and x.ndim == 2 and x.shape[1] == self.mean.shape[0], (x.shape, y.shape)
        return np.sum((self.project(x) @ self.U) * (self.project(y) @ self.V), axis=1) + self.b


def fit_pca(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Top-k principal directions of ``x``: ``(mean, comps (d, k), scale)``; ``scale`` = sqrt(mean variance of the k components).
    Signs are fixed (largest-magnitude loading positive) so the result is deterministic."""
    assert x.ndim == 2 and 0 < k <= min(x.shape), (x.shape, k)
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=0)
    xc = x64 - mean
    vals, vecs = np.linalg.eigh(xc.T @ xc / len(xc))
    order = np.argsort(vals)[::-1][:k]
    comps = vecs[:, order]
    comps = comps * np.sign(comps[np.argmax(np.abs(comps), axis=0), np.arange(k)])
    scale = float(np.sqrt(vals[order].mean()))
    assert scale > 0 and np.isfinite(scale)
    return mean, comps, scale


def _fit_full(xp: np.ndarray, yp: np.ndarray, t: np.ndarray, l2: float, max_iter: int, tol: float) -> tuple[np.ndarray, float]:
    k = xp.shape[1]

    def fun(w):
        W, b = w[:-1].reshape(k, k), w[-1]
        loss, dz = _nll(np.sum((xp @ W) * yp, axis=1) + b, t)
        gW = (xp * dz[:, None]).T @ yp + 2 * l2 * W
        return loss + l2 * float(np.sum(W * W)), np.append(gW.ravel(), dz.sum())

    w = _lbfgs(fun, np.zeros(k * k + 1), max_iter, tol, "full-rank stage")
    return w[:-1].reshape(k, k), float(w[-1])


def _refine(xp, yp, t, U0, V0, b0, l2, max_iter, tol) -> tuple[np.ndarray, np.ndarray, float]:
    k, r = U0.shape

    def fun(w):
        U, V, b = w[:k * r].reshape(k, r), w[k * r:2 * k * r].reshape(k, r), w[-1]
        xu, yv = xp @ U, yp @ V
        loss, dz = _nll(np.sum(xu * yv, axis=1) + b, t)
        gU = xp.T @ (dz[:, None] * yv) + l2 * U
        gV = yp.T @ (dz[:, None] * xu) + l2 * V
        return loss + 0.5 * l2 * float(np.sum(U * U) + np.sum(V * V)), np.concatenate([gU.ravel(), gV.ravel(), [dz.sum()]])

    w = _lbfgs(fun, np.concatenate([U0.ravel(), V0.ravel(), [b0]]), max_iter, tol, "factored stage")
    return w[:k * r].reshape(k, r), w[k * r:2 * k * r].reshape(k, r), float(w[-1])


def fit_bilinear(x: np.ndarray, y: np.ndarray, t: np.ndarray, rank: int, l2: float, pca: tuple, max_iter: int, tol: float) -> Bilinear:
    """Fit on pairs (x[i], y[i]) with labels ``t`` (True = valid) in the given PCA basis ``pca = (mean, comps, scale)``."""
    mean, comps, scale = pca
    k = comps.shape[1]
    assert 0 < rank <= k and l2 > 0 and x.shape == y.shape == (len(t), mean.shape[0]) and t.dtype == bool and t.any() and (~t).any()
    model = Bilinear(mean, comps, scale, np.zeros((k, rank)), np.zeros((k, rank)), 0.0)
    xp, yp, tf = model.project(x), model.project(y), t.astype(np.float64)
    W, b = _fit_full(xp, yp, tf, l2, max_iter, tol)
    P, S, Qt = np.linalg.svd(W)
    sq = np.sqrt(S[:rank])
    model.U, model.V, model.b = _refine(xp, yp, tf, P[:, :rank] * sq, Qt[:rank].T * sq, b, l2, max_iter, tol)
    return model


def log_loss(model: Bilinear, x: np.ndarray, y: np.ndarray, t: np.ndarray) -> float:
    return _nll(model.logit(x, y), t.astype(np.float64))[0]


def doc_folds(docs: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold index per row, whole documents per fold (shuffled by ``seed``)."""
    uniq = np.unique(docs)
    assert len(uniq) >= n_folds >= 2, (len(uniq), n_folds)
    fold_of = dict(zip(np.random.default_rng(seed).permutation(uniq).tolist(), (np.arange(len(uniq)) % n_folds).tolist()))
    return np.array([fold_of[d] for d in docs.tolist()], dtype=np.int64)


def select_hparams(x, y, t, docs, pca, ranks, l2s, n_folds, max_iter, tol, seed) -> tuple[int, float, dict]:
    """The (rank, l2) with the lowest mean held-out log loss over document-grouped folds. The PCA is fitted once on all
    train members (unsupervised; labels never enter it). Returns ``(rank, l2, {(rank, l2): loss})``."""
    folds = doc_folds(docs, n_folds, seed)
    grid = {}
    for r, l2 in itertools.product(ranks, l2s):
        losses = []
        for f in range(n_folds):
            tr, va = folds != f, folds == f
            m = fit_bilinear(x[tr], y[tr], t[tr], r, l2, pca, max_iter, tol)
            losses.append(log_loss(m, x[va], y[va], t[va]))
        grid[(r, l2)] = float(np.mean(losses))
    best = min(grid, key=grid.get)
    return best[0], best[1], grid


# ------------------------------------------------------------------------ subsets
def pair_index(rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All member pairs of each subset, in shown order: ``(first, second, starts)`` -- span indices of the first / second
    member of every pair, and the offset of each subset's pairs (``np.add.reduceat``-ready)."""
    assert all(len(r) >= 2 for r in rows), "a subset of fewer than two members"
    first, second, starts = [], [], []
    for r in rows:
        starts.append(len(first))
        for a, c in itertools.combinations(range(len(r)), 2):
            first.append(r[a]), second.append(r[c])
    return np.array(first), np.array(second), np.array(starts)


def subset_scores(model: Bilinear, xs: np.ndarray, rows: list[np.ndarray], swap: bool = False) -> dict:
    """Aggregate pair scores per subset: ``log_prod`` (sum of log pair probabilities), ``min_logit`` (smallest pair
    logit), ``pair_logit`` (all pair logits) and ``starts``. ``swap`` feeds every pair as (second, first)."""
    a, c, starts = pair_index(rows)
    if swap:
        a, c = c, a
    z = model.logit(xs[a], xs[c])
    return {"log_prod": np.add.reduceat(_log_sigmoid(z), starts), "min_logit": np.minimum.reduceat(z, starts),
            "pair_logit": z, "starts": starts}


def prob_prod(s: dict) -> np.ndarray:
    return np.exp(s["log_prod"])


def prob_min(s: dict) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-s["min_logit"]))


def fit_platt(feature: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression:
    """1-D logistic recalibration (scale and intercept) of an aggregator's log-score."""
    clf = LogisticRegression(C=C, max_iter=1000).fit(feature[:, None], y)
    assert list(clf.classes_) == [False, True]
    return clf


# ------------------------------------------------------------------------ training driver
CONFIG_KEYS = ("pca_dim", "ranks", "l2s", "cv_folds", "max_iter", "tol", "platt_C")


def train(xs: np.ndarray, first: np.ndarray, second: np.ndarray, t: np.ndarray, docs: np.ndarray, rows_all: list[np.ndarray],
          y_all: np.ndarray, docs_all: np.ndarray, cfg: dict, seed: int) -> dict:
    """Everything fitted on the train side.

    Args:
        xs: ``(n_spans, d)`` train activations.
        first, second: span indices of the first / second member of each TRAIN PAIR (the balanced size-2 rows).
        t: each pair's label (valid); docs: each pair's document.
        rows_all, y_all, docs_all: member spans, label and document of every train subset (all sizes), for the Platt
            recalibration of the aggregators.
        cfg: ``params.bilinear`` (exactly ``CONFIG_KEYS``).
        seed: seeds the document folds.

    Returns:
        ``model`` (``Bilinear`` fitted on all pairs), ``rank``, ``l2``, ``grid`` (CV log loss per (rank, l2)), ``pca``,
        ``platt`` (``{"prod": clf, "min": clf}``, fitted on OUT-OF-FOLD aggregator scores of the train subsets: the
        model that scores a subset never saw its document) and ``oof`` (the out-of-fold ``log_prod`` / ``min_logit``).
    """
    assert sorted(cfg) == sorted(CONFIG_KEYS), f"bilinear keys {sorted(cfg)} != {sorted(CONFIG_KEYS)}"
    assert len(first) == len(second) == len(t) == len(docs) and len(rows_all) == len(y_all) == len(docs_all)
    assert max(cfg["ranks"]) <= cfg["pca_dim"], "a rank above pca_dim"
    x, y = xs[first], xs[second]
    pca = fit_pca(np.concatenate([x, y]), cfg["pca_dim"])
    opt = dict(max_iter=cfg["max_iter"], tol=cfg["tol"])
    rank, l2, grid = select_hparams(x, y, t, docs, pca, cfg["ranks"], cfg["l2s"], cfg["cv_folds"], cfg["max_iter"], cfg["tol"], seed)
    model = fit_bilinear(x, y, t, rank, l2, pca, **opt)
    folds_all = doc_folds(docs_all, cfg["cv_folds"], seed)
    fold_of_doc = dict(zip(docs_all.tolist(), folds_all.tolist()))
    assert set(docs.tolist()) <= set(fold_of_doc), "a pair document with no train subset"
    pair_fold = np.array([fold_of_doc[d] for d in docs.tolist()])
    log_prod, min_logit = np.full(len(rows_all), np.nan), np.full(len(rows_all), np.nan)
    for f in range(cfg["cv_folds"]):
        keep, held = pair_fold != f, np.flatnonzero(folds_all == f)
        m = fit_bilinear(x[keep], y[keep], t[keep], rank, l2, pca, **opt)
        s = subset_scores(m, xs, [rows_all[i] for i in held])
        log_prod[held], min_logit[held] = s["log_prod"], s["min_logit"]
    assert np.isfinite(log_prod).all() and np.isfinite(min_logit).all(), "a train subset with no out-of-fold score"
    platt = {"prod": fit_platt(log_prod, y_all, cfg["platt_C"]), "min": fit_platt(min_logit, y_all, cfg["platt_C"])}
    return {"model": model, "rank": rank, "l2": l2, "grid": grid, "pca": pca, "platt": platt,
            "oof": {"log_prod": log_prod, "min_logit": min_logit}}
