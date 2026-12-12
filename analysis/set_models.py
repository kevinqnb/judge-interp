"""Neural set probes on variable-length sequences of member activations (used by ``relation_set_detection.py``).

A subset of m members is the sequence of its members' activations (shown order), each projected to ``pca_dim`` by the
top principal directions of the TRAIN member activations (``pca_basis``; unsupervised, labels never enter
it). ``pca_dim`` null = no projection: the raw activations, centred on the train members and divided by one scalar. Two architectures, both permutation-invariant in the members and blind to padding:

  ``deepsets``  (Zaheer et al. 2017)  logit = rho( sum_i phi(x_i) ),  phi / rho MLPs of width ``hidden``. phi's
                outputs are masked BEFORE the sum: phi(0) != 0, so an unmasked padded slot would leak the batch's
                longest set into every row. The pooling is a sum, as in the logistic-regression ``sum`` probe.
                ``linear`` = one linear phi without bias and a linear rho: the same model class as logistic regression
                on the summed (projected) members -- the ablation of the nonlinearity.
  ``settf``     (Lee et al. 2019)  input projection, ``blocks`` self-attention blocks (SAB), pooling by multihead
                attention with one learned seed (PMA), a linear head. Every attention gets the key padding mask.
                No positional encoding: the shown order reaches it only through the activations themselves.

Fit (``fit_select``): the TRAIN documents are split by ``doc_folds`` into ``val_folds`` folds; fold 0
is the validation set and the rest the fitting set. Every grid point (``hidden`` x ``weight_decay``) is trained with
AdamW on the logistic loss, mini-batches shuffled by a seeded generator, and early-stopped on the validation log loss
(``patience`` epochs, best epoch's weights restored). The grid point with the lowest validation loss is kept AS IS (it
was fitted on the fitting folds only; no refit on all train rows). Deterministic: CPU only, seeded,
``torch.use_deterministic_algorithms``; a refit with the same seed gives identical weights.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import torch
from torch import nn

ARCHS = ("deepsets", "settf")
CONFIG_KEYS = ("pca_dim", "device", "val_folds", "batch_size", "max_epochs", "patience", "lr", "n_train_label_shuffles",
               "linear_ablation", "invariance_atol", "deepsets", "settf")
ARCH_KEYS = {"deepsets": ("hidden", "weight_decay", "dropout"),
             "settf": ("hidden", "weight_decay", "dropout", "heads", "blocks")}


# ------------------------------------------------------------------------ architectures
class DeepSets(nn.Module):
    """``rho(sum_i mask_i phi(x_i))``; ``linear``: phi = one bias-free linear map, rho = one linear map."""

    def __init__(self, k: int, hidden: int, dropout: float, linear: bool = False):
        super().__init__()
        if linear:
            self.phi, self.rho = nn.Linear(k, hidden, bias=False), nn.Linear(hidden, 1)
        else:
            self.phi = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())
            self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x ``(B, m, k)``, mask ``(B, m)`` True on a real member -> logits ``(B,)``."""
        h = self.phi(x) * mask.unsqueeze(-1).to(x.dtype)
        return self.rho(h.sum(dim=1)).squeeze(-1)


class MAB(nn.Module):
    """Multihead attention block (Lee et al. 2019, post-norm): ``H = LN(Q + Att(Q, K, K)); out = LN(H + FF(H))``."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        a, _ = self.att(q, kv, kv, key_padding_mask=pad, need_weights=False)   # need_weights=False: no averaged-weights output
        h = self.ln1(q + a)
        return self.ln2(h + self.ff(h))


class SetTransformer(nn.Module):
    """Input projection, ``blocks`` SAB(X) = MAB(X, X), PMA with one seed = MAB(S, X), linear head."""

    def __init__(self, k: int, hidden: int, dropout: float, heads: int, blocks: int):
        super().__init__()
        assert hidden % heads == 0, (hidden, heads)
        self.inp = nn.Linear(k, hidden)
        self.sabs = nn.ModuleList([MAB(hidden, heads, dropout) for _ in range(blocks)])
        self.seed = nn.Parameter(torch.randn(1, 1, hidden) / hidden ** 0.5)
        self.pma = MAB(hidden, heads, dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pad = ~mask
        h = self.inp(x)
        for sab in self.sabs:
            h = sab(h, h, pad)   # padded query rows are computed but never attended to (every key mask hides them)
        return self.head(self.pma(self.seed.expand(len(x), -1, -1), h, pad)[:, 0]).squeeze(-1)


def build(arch: str, k: int, hp: dict, linear: bool = False) -> nn.Module:
    """A fresh model; ``hp`` holds one grid point (``hidden``, ``weight_decay``) and the scalar settings of ``arch``."""
    assert arch in ARCHS, arch
    if arch == "deepsets":
        return DeepSets(k, hp["hidden"], hp["dropout"], linear)
    assert not linear, "the linear ablation is a deepsets model"
    return SetTransformer(k, hp["hidden"], hp["dropout"], hp["heads"], hp["blocks"])


# ------------------------------------------------------------------------ data
def pad_rows(rows: list[np.ndarray], m_max: int | None = None) -> np.ndarray:
    """``(n, m_max)`` member span indices, -1 past each row's end (``m_max`` defaults to the longest row)."""
    assert rows and all(len(r) >= 2 for r in rows), "an empty set or a subset of fewer than two members"
    m = max(len(r) for r in rows) if m_max is None else m_max
    assert m >= max(len(r) for r in rows), (m, max(len(r) for r in rows))
    out = np.full((len(rows), m), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def gather(z: torch.Tensor, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Padded batch from span features ``z`` ``(n_spans, k)`` and padded indices: ``(x (B, m, k), mask (B, m))``;
    padded slots are zero."""
    it = torch.from_numpy(idx)
    mask = it >= 0
    x = z[it.clamp(min=0)] * mask.unsqueeze(-1).to(z.dtype)
    return x, mask


def project(xs: np.ndarray, pca: tuple) -> torch.Tensor:
    """Span activations in the PCA basis ``(mean, comps, scale)`` as a float32 tensor; ``comps`` None (``fit_pca`` with
    ``k`` None): the raw activations, centred and divided by ``scale``."""
    mean, comps, scale = pca
    xc = xs.astype(np.float64) - mean
    zp = ((xc if comps is None else xc @ comps) / scale).astype(np.float32)
    assert np.isfinite(zp).all()
    return torch.from_numpy(zp)


# ------------------------------------------------------------------------ fit / predict
def set_determinism(device: str) -> None:
    """CPU only (the analysis jobs request no GPU; anything else is refused, never a fallback); deterministic kernels."""
    assert device == "cpu", f"set_models.device must be 'cpu' (got {device!r}): analysis jobs have no GPU, and there is no fallback"
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def predict_logits(model: nn.Module, z: torch.Tensor, idx: np.ndarray, batch_size: int) -> np.ndarray:
    """Logits per padded row, in eval mode (no dropout), float64."""
    model.eval()
    out = [model(*gather(z, idx[s:s + batch_size])) for s in range(0, len(idx), batch_size)]
    return torch.cat(out).double().numpy()


def _log_loss(logits: np.ndarray, t: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, logits) - t * logits))


def fit_one(arch: str, z: torch.Tensor, idx_fit: np.ndarray, t_fit: np.ndarray, idx_val: np.ndarray, t_val: np.ndarray,
            hp: dict, cfg: dict, seed: int, linear: bool = False) -> dict:
    """One grid point, early-stopped on the validation log loss.

    Args:
        arch: one of ``ARCHS``.
        z: projected span features ``(n_spans, k)``.
        idx_fit, idx_val: padded member indices (``pad_rows``) of the fitting / validation rows.
        t_fit, t_val: their labels (True = valid).
        hp: the grid point and the architecture's scalar settings.
        cfg: ``params.set_models`` (``lr``, ``batch_size``, ``max_epochs``, ``patience``).
        seed: seeds the initialisation and the batch order.
        linear: the linear deepsets ablation.

    Returns:
        ``model`` (best epoch's weights, eval mode), ``val_log_loss``, ``best_epoch`` (1-based), ``n_epochs`` run, ``seconds``.

    Raises:
        AssertionError: one class missing on either side, or a non-finite loss.
    """
    for t in (t_fit, t_val):
        assert t.dtype == bool and t.any() and (~t).any(), "one class missing in the fitting or the validation rows"
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build(arch, z.shape[1], hp, linear)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=hp["weight_decay"])
    tt = torch.from_numpy(t_fit.astype(np.float32))
    tv = t_val.astype(np.float64)
    best, best_epoch, best_state, epoch = np.inf, 0, None, 0
    t0 = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(idx_fit), generator=gen).numpy()
        for s in range(0, len(order), cfg["batch_size"]):
            b = order[s:s + cfg["batch_size"]]
            loss = nn.functional.binary_cross_entropy_with_logits(model(*gather(z, idx_fit[b])), tt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = _log_loss(predict_logits(model, z, idx_val, cfg["batch_size"]), tv)
        assert np.isfinite(val), f"{arch}: non-finite validation loss at epoch {epoch}"
        if val < best:
            best, best_epoch, best_state = val, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "val_log_loss": best, "best_epoch": best_epoch, "n_epochs": epoch, "seconds": time.perf_counter() - t0}


def doc_folds(docs: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold index per row, whole documents per fold (shuffled by ``seed``)."""
    uniq = np.unique(docs)
    assert len(uniq) >= n_folds >= 2, (len(uniq), n_folds)
    fold_of = dict(zip(np.random.default_rng(seed).permutation(uniq).tolist(), (np.arange(len(uniq)) % n_folds).tolist()))
    return np.array([fold_of[d] for d in docs.tolist()], dtype=np.int64)


def split_fit_val(docs: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """True on the validation rows: fold 0 of ``doc_folds`` (whole train documents, so no document
    has rows on both sides)."""
    val = doc_folds(docs, n_folds, seed) == 0
    assert not (set(docs[val].tolist()) & set(docs[~val].tolist())), "a document on both sides of the validation split"
    return val


def pca_basis(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float]:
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


def fit_pca(xs: np.ndarray, rows: list[np.ndarray], k: int | None) -> tuple:
    """``pca_basis`` on the distinct member spans of the given (train) rows. ``k`` None = NO projection:
    ``(mean, None, scale)`` with ``scale`` = sqrt(mean per-dimension variance), the same single scalar as the PCA's
    (not a per-dimension standardisation)."""
    x = xs[np.unique(np.concatenate(rows))]
    if k is not None:
        return pca_basis(x, k)
    assert x.ndim == 2 and len(x) > 1, x.shape
    x64 = x.astype(np.float64)
    scale = float(np.sqrt(x64.var(axis=0).mean()))
    assert scale > 0 and np.isfinite(scale)
    return x64.mean(axis=0), None, scale


def grid(arch: str, cfg: dict) -> list[dict]:
    """Every (``hidden``, ``weight_decay``) grid point of ``arch``, with its scalar settings."""
    a = cfg[arch]
    assert sorted(a) == sorted(ARCH_KEYS[arch]), f"set_models.{arch} keys {sorted(a)} != {sorted(ARCH_KEYS[arch])}"
    assert isinstance(a["hidden"], list) and isinstance(a["weight_decay"], list) and a["hidden"] and a["weight_decay"]
    scal = {k: v for k, v in a.items() if k not in ("hidden", "weight_decay")}
    return [{**scal, "hidden": h, "weight_decay": wd} for h, wd in itertools.product(a["hidden"], a["weight_decay"])]


def hp_name(hp: dict) -> str:
    return f"h{hp['hidden']}_wd{hp['weight_decay']:g}"


def fit_select(arch: str, z: torch.Tensor, idx: np.ndarray, t: np.ndarray, val: np.ndarray, cfg: dict, seed: int, linear: bool = False) -> dict:
    """Every grid point on the fitting rows (``~val``), the one with the lowest validation loss kept (``linear``: the
    linear deepsets ablation, over the same grid).

    Returns:
        ``fit_one``'s dict for the kept point, plus ``hp`` and ``grid`` (``{hp_name: validation log loss}``).
    """
    assert len(idx) == len(t) == len(val) and val.any() and (~val).any()
    fits = {}
    for hp in grid(arch, cfg):
        fits[hp_name(hp)] = {**fit_one(arch, z, idx[~val], t[~val], idx[val], t[val], hp, cfg, seed, linear), "hp": hp}
    best = min(fits, key=lambda n: fits[n]["val_log_loss"])
    return {**fits[best], "grid": {n: f["val_log_loss"] for n, f in fits.items()}}


def state_arrays(model: nn.Module) -> dict[str, np.ndarray]:
    """The weights as plain arrays (saved with ``np.savez``; never a pickled module)."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
