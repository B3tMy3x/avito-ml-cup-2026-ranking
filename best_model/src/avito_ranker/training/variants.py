"""OURS 27.11: member variants for diversity — dropped dense channels and a PCA basis for the dense MLP.

``drop_dense`` (training recipe, top level) lists groups of the 63 computed dense columns (names below) or
column numbers. A dropped column gets mean 0 and std 1e9 in the stored standardisation, so it is ~0 for the
whole run and in every later prediction from the checkpoint. Pre-computed inputs are dropped through the
model recipe's view instead (as model_popfree_noenc.toml drops popularity).
"""
from __future__ import annotations

import numpy as np
import torch

from avito_ranker.model.dense import dense_features

# Groups of the computed dense columns (avito_ranker.model.dense lists them).
DENSE_GROUPS = {
    "num_f1f4": list(range(0, 12)),
    "num_f5": [12, 13, 14],
    "emb_meta": [15, 16],
    "user_cos": [17, 18, 51, 52],
    "hist_sim": list(range(19, 35)) + list(range(53, 59)),
    "category": list(range(35, 48)) + [59, 60],
    "feed_meta": [48, 49, 50, 61, 62],
}


def drop_columns(spec) -> list[int]:
    cols: list[int] = []
    for item in spec:
        cols += DENSE_GROUPS[item] if isinstance(item, str) else [int(item)]
    return sorted(set(cols))


def apply_drop(model, spec) -> list[int]:
    cols = drop_columns(spec)
    if cols:
        with torch.no_grad():
            model.dense_mean[cols] = 0.0
            model.dense_std[cols] = 1e9
    return cols


@torch.no_grad()
def fit_pca(model, split, feed_ids: np.ndarray, n_batches: int = 30, seed: int = 0) -> np.ndarray:
    """Fit the PCA of the standardised dense block on a sample of ``split`` batches and store it in the model.

    ``config.dense_pca`` -1: all components, whitened (a rotation of the basis); k > 0: the top k, whitened.
    Returns the explained-variance shares of the kept components.
    """
    k = model.config.dense_pca
    if not k:
        return np.zeros(0)
    plan = split.plan_batches(feed_ids, shuffle=True, rng=np.random.default_rng(seed))[:n_batches]
    rows = []
    for feeds in plan:
        batch = split.gather(feeds)
        d = dense_features(batch, model.config.view, extra_v2=model.config.extra_dense_v2)
        d = ((d - model.dense_mean) / model.dense_std).clamp(-6, 6)
        rows.append(d[batch.candidate_mask].double())
    x = torch.cat(rows)
    mean = x.mean(0)
    cov = torch.cov((x - mean).T)
    values, vectors = torch.linalg.eigh(cov)
    order = torch.argsort(values, descending=True)
    values, vectors = values[order].clamp_min(1e-6), vectors[:, order]
    n_out = values.numel() if k < 0 else k
    rotation = vectors[:, :n_out] / values[:n_out].sqrt()
    model.pca_mean.copy_(mean.float())
    model.pca_rotation.copy_(rotation.float())
    return (values[:n_out] / values.sum()).cpu().numpy()


@torch.no_grad()
def fit_ple(model, split, feed_ids: np.ndarray, n_batches: int = 30, seed: int = 0) -> np.ndarray:
    """OURS 03.12: quantile bin edges for PLE of the dense MLP input (after standardisation and the optional PCA).

    ``config.dense_ple`` bins per column, edges at equal-count quantiles of a sample of ``split`` batches; tied
    quantiles (discrete columns) are spread by 1e-3 so every bin has a positive width. Returns the share of
    columns with at least one tied edge.
    """
    t = model.config.dense_ple
    if not t:
        return np.zeros(0)
    plan = split.plan_batches(feed_ids, shuffle=True, rng=np.random.default_rng(seed))[:n_batches]
    rows = []
    for feeds in plan:
        batch = split.gather(feeds)
        d = dense_features(batch, model.config.view, extra_v2=model.config.extra_dense_v2)
        d = ((d - model.dense_mean) / model.dense_std).clamp(-6, 6)
        if model.config.dense_pca:
            d = ((d.float() - model.pca_mean) @ model.pca_rotation).clamp(-6, 6)
        rows.append(d[batch.candidate_mask].float())
    x = torch.cat(rows)
    if x.shape[0] > 2_000_000:
        x = x[torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(seed))[:2_000_000]]
    edges = torch.quantile(x, torch.linspace(0, 1, t + 1), dim=0).T.contiguous()  # [n_cols, t + 1]
    tied = (edges[:, 1:] - edges[:, :-1] < 1e-3).any(1)
    edges = edges + 1e-3 * torch.arange(t + 1, dtype=edges.dtype)  # strictly increasing
    edges = torch.cummax(edges, 1).values
    model.ple_left.copy_(edges[:, :-1])
    model.ple_width.copy_((edges[:, 1:] - edges[:, :-1]).clamp_min(1e-3))
    return tied.float().cpu().numpy()
