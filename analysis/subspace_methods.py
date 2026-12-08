"""Per-extraction subspace fitting and scoring for ``analysis/relation_subspace.py`` (numpy / scipy only, no data).

An extraction is ``X`` (n x d, its entities' activations) and ``Y`` (n x k, 0/1, every column with a member, every
row with a label). Multi-label scatter (Wang, Ding & Huang 2010, unnormalised indicator weights), with
``c_i = sum_k Y_ik``, ``n_k = sum_i Y_ik``, ``N = sum_i c_i``, ``mu_k = sum_i Y_ik x_i / n_k``, ``m = sum_i c_i x_i / N``:

    S_w = sum_k sum_i Y_ik (x_i - mu_k)(x_i - mu_k)^T = X^T A_w X,   A_w = diag(c) - P,   P = Y diag(1/n_k) Y^T
    S_b = sum_k n_k (mu_k - m)(mu_k - m)^T            = X^T A_b X,   A_b = P - c c^T / N
    S_w + S_b = S_t = sum_k sum_i Y_ik (x_i - m)(x_i - m)^T.

``A_w`` and ``A_b`` have zero row sums, so both scatters (and supervised PCA's ``X^T H L H X``, ``L = Y Y^T``) live in
``span(H X)`` (``H`` centres the n rows; dimension r <= n - 1). Everything is computed in an orthonormal basis ``Q``
(d x r) of that span, the "core": a fitted subspace is ``W = Q V`` with ``V`` (r x p) orthonormal.

Objective (regularised multi-label LDA), ``W`` orthonormal (d x p):

    J(W) = tr( (W^T S_w W + lam I)^{-1} W^T S_b W ),   lam = lam_rel * (mean nonzero eigenvalue of S_w).

For orthonormal ``W``, ``W^T S_w W + lam I = W^T (S_w + lam I) W``: ``J`` depends on ``span(W)`` only, and its
maximum over p-dimensional subspaces is the sum of the top-p generalised eigenvalues of ``(S_b, S_w + lam I)``
(attained by MLDA; off the core both scatters vanish, so the maximiser lies in it).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg

METHODS = ("mlda", "spca")


def label_matrices(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(A_w, A_b, L)`` (each n x n, float64) for a 0/1 label matrix ``y`` (n x k).

    Raises:
        AssertionError: not 0/1, a column without a member, or a row without a label.
    """
    assert y.ndim == 2 and y.shape[1] > 0 and np.isin(y, (0, 1)).all(), y
    y = y.astype(np.float64)
    nk, c = y.sum(axis=0), y.sum(axis=1)
    assert (nk > 0).all(), "a label column without a member"
    assert (c > 0).all(), "an entity without a label"
    p = (y / nk) @ y.T
    return np.diag(c) - p, p - np.outer(c, c) / c.sum(), y @ y.T


def scatter(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(S_w, S_b, S_t)`` (d x d) by their defining sums (the reference the matrix forms are tested against)."""
    y = y.astype(np.float64)
    x = x.astype(np.float64)
    nk, c = y.sum(axis=0), y.sum(axis=1)
    mu = (y.T @ x) / nk[:, None]
    m = (c @ x) / c.sum()
    d = x.shape[1]
    s_w, s_b, s_t = np.zeros((d, d)), np.zeros((d, d)), np.zeros((d, d))
    for k in range(y.shape[1]):
        s_b += nk[k] * np.outer(mu[k] - m, mu[k] - m)
        for i in range(x.shape[0]):
            if y[i, k]:
                s_w += np.outer(x[i] - mu[k], x[i] - mu[k])
                s_t += np.outer(x[i] - m, x[i] - m)
    return s_w, s_b, s_t


def n_above(eig: np.ndarray, scale: float, floor: float) -> int:
    """How many of ``eig`` exceed ``floor * scale``."""
    assert scale > 0
    return int((eig > floor * scale).sum())


def core_basis(x: np.ndarray, floor: float) -> dict:
    """``{Q (d x r), z (n x r) = H X Q, r}``: an orthonormal basis of the extraction's centred span (directions whose
    squared singular value exceeds ``floor`` times ``||H X||_F^2``).

    Raises:
        AssertionError: fewer than two entities, or all entities identical.
    """
    n = x.shape[0]
    assert x.ndim == 2 and n >= 2
    xc = x.astype(np.float64)
    xc -= xc.mean(axis=0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    tot = float((s ** 2).sum())
    assert tot > 0, "an extraction whose entities are all identical"
    r = n_above(s ** 2, tot, floor)
    return {"Q": vt[:r].T.copy(), "z": u[:, :r] * s[:r], "r": r}


def label_part(z: np.ndarray, y: np.ndarray, lam_rel: float, floor: float) -> dict:
    """The label-dependent part of an extraction in its core coordinates ``z`` (``core_basis``).

    Returns:
        ``{s_w, s_b, l_core (r x r: S_w, S_b and X^T H L H X in the core), lam (None if S_w = 0), rank_b, rank_spca,
        st = tr(S_t)}``. Ranks count eigenvalues above ``floor`` times ``tr(S_t)`` (scatters) and ``N tr(S_t)``
        (supervised PCA: ``||L|| <= N``).
    """
    assert z.shape[0] == y.shape[0]
    a_w, a_b, lk = label_matrices(y)

    def sym(m_):
        return (m_ + m_.T) / 2

    s_w, s_b, l_core = sym(z.T @ a_w @ z), sym(z.T @ a_b @ z), sym(z.T @ lk @ z)
    st = float(np.trace(s_w) + np.trace(s_b))
    assert st > 0, "zero total scatter"
    ew = np.linalg.eigvalsh(s_w)
    nz = ew[ew > floor * st]
    return {"s_w": s_w, "s_b": s_b, "l_core": l_core, "lam": float(lam_rel * nz.mean()) if len(nz) else None,
            "rank_b": n_above(np.linalg.eigvalsh(s_b), st, floor),
            "rank_spca": n_above(np.linalg.eigvalsh(l_core), float(y.sum()) * st, floor), "st": st}


def fittable(lab: dict, p: int) -> bool:
    """Both methods give a p-dimensional subspace: ``S_w != 0`` (``lam`` defined), ``rank S_b >= p``, ``rank Q >= p``."""
    return lab["lam"] is not None and lab["rank_b"] >= p and lab["rank_spca"] >= p


def fit(method: str, lab: dict, p: int) -> tuple[np.ndarray, np.ndarray]:
    """``(V, eigenvalues)``: the method's top-p directions in the core (r x p, orthonormal columns) and their
    eigenvalues (descending; MLDA: generalised eigenvalues of ``(S_b, S_w + lam I)``; SPCA: of ``l_core``).

    Raises:
        AssertionError: an unknown method or ``not fittable(lab, p)``.
    """
    assert method in METHODS and fittable(lab, p), (method, p, lab["lam"], lab["rank_b"], lab["rank_spca"])
    r = lab["s_w"].shape[0]
    if method == "mlda":
        w, v = scipy.linalg.eigh(lab["s_b"], lab["s_w"] + lab["lam"] * np.eye(r))
    else:
        w, v = np.linalg.eigh(lab["l_core"])
    order = np.argsort(w)[::-1][:p]
    q, _ = np.linalg.qr(v[:, order])
    return q, w[order]


def random_orthonormal(rows: int, p: int, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random (rows x p) matrix with orthonormal columns (QR of a Gaussian, ``R``'s diagonal positive)."""
    assert 0 < p <= rows
    q, r = np.linalg.qr(rng.standard_normal((rows, p)))
    return q * np.sign(np.diag(r))


def objective(g: np.ndarray, s_w: np.ndarray, s_b: np.ndarray, lam: float) -> np.ndarray:
    """``J`` for subspaces given as ``g = W^T Q`` (``(..., p, r)``) against one extraction's core ``s_w``, ``s_b`` (r x r)
    and ``lam``: ``tr((g s_w g^T + lam I)^{-1} g s_b g^T)``, one value per leading index."""
    assert lam > 0 and g.shape[-1] == s_w.shape[0] == s_b.shape[0]
    gt = np.swapaxes(g, -1, -2)
    bw, bb = g @ s_w @ gt, g @ s_b @ gt
    p = g.shape[-2]
    return np.trace(np.linalg.solve(bw + lam * np.eye(p), bb), axis1=-2, axis2=-1)


def similarity(wa: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """Mean squared singular value of ``W_a^T W_b`` (= mean squared cosine of the principal angles), for stacks
    ``wa`` (A x d x p) and ``wb`` (B x d x p) of orthonormal bases: an (A x B) matrix, ``||W_a^T W_b||_F^2 / p``."""
    a, d, p = wa.shape
    b = wb.shape[0]
    assert wb.shape[1:] == (d, p)
    m = wa.transpose(0, 2, 1).reshape(a * p, d) @ wb.transpose(1, 0, 2).reshape(d, b * p)
    return (m.reshape(a, p, b, p) ** 2).sum(axis=(1, 3)) / p
