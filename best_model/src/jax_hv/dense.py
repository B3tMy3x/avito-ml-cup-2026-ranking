"""Pure-JAX dense feature block (63 base + 24 v2 GPU/TPU-native features) + view rank/z-score.

All operations use static padded shapes [B, M] and [B, K] for zero-recompilation XLA execution on TPU v5e.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

N_BASE_DENSE = 63
N_V2_DENSE = 24
N_V35_DENSE = 8
N_EVENT_TYPES = 10


def _zscore(x: jax.Array, weight: jax.Array, count: jax.Array) -> jax.Array:
    """Z-score of x [B, M] over real candidates (weight [B, M], count [B, 1])."""
    mean = (x * weight).sum(axis=1, keepdims=True) / count
    var = (((x - mean) * weight) ** 2).sum(axis=1, keepdims=True) / count
    return (x - mean) / (jnp.sqrt(var) + 1e-4)


def _percentile_rank(x: jax.Array, mask: jax.Array, count: jax.Array) -> jax.Array:
    """Within-feed percentile rank in [0, 1] with mid-rank for ties."""
    mine = x[:, :, None]
    other = x[:, None, :]
    real = mask[:, None, :]
    below = ((other < mine) & real).sum(axis=-1).astype(jnp.float32)
    equal = ((other == mine) & real).sum(axis=-1).astype(jnp.float32) - 1.0
    return (below + 0.5 * equal) / jnp.maximum(count - 1.0, 1.0)


def compute_dense_features(
    batch: dict[str, jax.Array],
    raw_indices: tuple[int, ...],
    ranked_indices: tuple[int, ...],
    extra_v2: bool = True,
    extra_v35: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute dense block [B, M, D_dense] in float32 AND candidate-history cosine [B, M, K].

    Returns (dense_f32, cosine_f32).
    """
    mask = batch["candidate_mask"]              # [B, M] bool
    weight = mask.astype(jnp.float32)
    count = jnp.maximum(weight.sum(axis=1, keepdims=True), 1.0)  # [B, 1]
    numeric = batch["candidate_numeric"].astype(jnp.float32)     # [B, M, 5]
    cand_emb = batch["candidate_embedding"].astype(jnp.float32)  # [B, M, 128]
    cand_unit = batch["candidate_unit"].astype(jnp.float32)      # [B, M, 128]
    cand_no_emb = batch["candidate_no_embedding"]                # [B, M] bool
    cand_cat = batch["candidate_category"]                       # [B, M] int32
    user_emb = batch["user_embedding"].astype(jnp.float32)       # [B, 128]
    user_unit = batch["user_unit"].astype(jnp.float32)           # [B, 128]
    hist_unit = batch["history_unit"].astype(jnp.float32)        # [B, K, 128]
    hist_mask = batch["history_mask"]                            # [B, K] bool
    hist_has_emb = batch["history_has_embedding"]                # [B, K] bool
    hist_cat = batch["history_category"]                         # [B, K] int32
    hist_et = batch["history_event_type"]                        # [B, K] int32
    hist_es = batch["history_event_source"]                      # [B, K] int32
    hist_len = batch["history_length"].astype(jnp.float32)       # [B]
    is_anon = batch["is_anonymous"].astype(jnp.float32)          # [B]
    inputs = batch["inputs"].astype(jnp.float32)                 # [B, M, n_inputs]

    cols: list[jax.Array] = []

    # 15: f1..f5 raw, z-score, percentile rank
    for k in range(5):
        x = numeric[..., k]
        cols.extend([x, _zscore(x, weight, count), _percentile_rank(x, mask, count)])

    # 2: no-embedding flag, log(1 + norm)
    no_emb_f = cand_no_emb.astype(jnp.float32)
    norm = jnp.linalg.norm(cand_emb, axis=-1)
    cols.extend([no_emb_f, jnp.log1p(norm) * (1.0 - no_emb_f)])

    # 2: cosine and scaled dot product with user embedding (true FP32 on TPU MXU)
    cos_user = jnp.einsum("bmd,bd->bm", cand_unit, user_unit, precision=jax.lax.Precision.HIGHEST)
    dot_user = jnp.einsum("bmd,bd->bm", cand_emb, user_emb, precision=jax.lax.Precision.HIGHEST) / 1e4
    cols.extend([cos_user, dot_user])

    # 16: history similarity (6 aggregates + 10 per event type)
    cosine = jnp.einsum("bmd,bkd->bmk", cand_unit, hist_unit, precision=jax.lax.Precision.HIGHEST)    # [B, M, K]
    absent = -1.5
    hmask_e = hist_has_emb[:, None, :]                           # [B, 1, K]
    masked_cos = jnp.where(hmask_e, cosine, absent)
    n_valid = hist_has_emb.astype(jnp.float32).sum(axis=-1, keepdims=True)  # [B, 1]

    best = masked_cos.max(axis=-1)
    best_8 = masked_cos[:, :, :8].max(axis=-1)
    best_32 = masked_cos[:, :, :32].max(axis=-1)
    mean_cos = (cosine * hmask_e.astype(jnp.float32)).sum(axis=-1) / jnp.maximum(n_valid, 1.0)
    lse_in = jnp.where(hmask_e, 5.0 * cosine, -1e4)
    soft_max = jax.scipy.special.logsumexp(lse_in, axis=-1) / 5.0
    soft_max = jnp.where(n_valid > 0, soft_max - jnp.log(jnp.maximum(n_valid, 1.0)) / 5.0, absent)
    top3 = jax.lax.top_k(masked_cos, min(3, cosine.shape[-1]))[0].mean(axis=-1)

    cols.extend([best, best_8, best_32, mean_cos, soft_max, top3])
    for kind in range(1, N_EVENT_TYPES + 1):
        of_kind = hist_has_emb & (hist_et == kind)
        cols.append(jnp.where(of_kind[:, None, :], cosine, absent).max(axis=-1))

    # 13: category affinity
    same_cat_h = (cand_cat[:, :, None] == hist_cat[:, None, :]) & hist_mask[:, None, :]
    cat_cnt = same_cat_h.astype(jnp.float32).sum(axis=-1)
    log_cat_cnt = jnp.log1p(cat_cnt)
    cols.extend([log_cat_cnt, cat_cnt / jnp.maximum(hist_len[:, None], 1.0)])
    for kind in range(1, N_EVENT_TYPES + 1):
        cols.append(jnp.log1p((same_cat_h & (hist_et == kind)[:, None, :]).astype(jnp.float32).sum(axis=-1)))
    K = cosine.shape[-1]
    slots = jnp.arange(K, dtype=jnp.float32)
    newest_cat = jnp.where(same_cat_h, slots[None, None, :], float(K)).min(axis=-1)
    cols.append(jnp.where(newest_cat < K, 1.0 / (1.0 + newest_cat), 0.0))

    # 3: feed_share, log(M), log(1+H)
    same_cat_f = (cand_cat[:, :, None] == cand_cat[:, None, :]) & mask[:, None, :]
    feed_share = same_cat_f.astype(jnp.float32).sum(axis=-1) / count
    log_m = jnp.broadcast_to(jnp.log(count), feed_share.shape)
    log_h = jnp.broadcast_to(jnp.log1p(hist_len[:, None]), feed_share.shape)
    cols.extend([feed_share, log_m, log_h])

    # 10: within-feed z-score and percentile rank of 5 core signals
    for x in (cos_user, best, soft_max, top3, log_cat_cnt):
        cols.extend([_zscore(x, weight, count), _percentile_rank(x, mask, count)])

    # 2: anonymous session flags
    anon_b = jnp.broadcast_to(is_anon[:, None], feed_share.shape)
    cols.extend([anon_b, anon_b * log_h])

    assert len(cols) == N_BASE_DENSE

    if extra_v2:
        B = cosine.shape[0]
        any_valid = hist_has_emb.any(axis=-1, keepdims=True)  # [B, 1]
        first_valid = jnp.where(hist_has_emb, slots[None, :], float(K)).argmin(axis=-1)  # [B]
        cos_newest = cosine[jnp.arange(B), :, first_valid]  # [B, M]
        cos_newest = jnp.where(any_valid, cos_newest, 0.0)

        # 4: return_intent
        decay16 = (-slots * (0.6931472 / 16.0))[None, None, :]
        lse_g = jax.scipy.special.logsumexp(jnp.where(hmask_e, decay16 + 12.0 * cosine, -1e4), axis=-1) / 12.0
        ri_global = jnp.where(any_valid, lse_g - cos_newest, 0.0)

        same_cat_he = same_cat_h & hmask_e
        any_cat_h = same_cat_he.any(axis=-1)
        lse_c = jax.scipy.special.logsumexp(jnp.where(same_cat_he, decay16 + 12.0 * cosine, -1e4), axis=-1) / 12.0
        ri_cat = jnp.where(any_cat_h, lse_c - cos_newest, 0.0)

        decay4 = (-slots * (0.6931472 / 4.0))[None, None, :]
        decay32 = (-slots * (0.6931472 / 32.0))[None, None, :]
        lse_fast = jax.scipy.special.logsumexp(jnp.where(hmask_e, decay4 + 10.0 * cosine, -1e4), axis=-1) / 10.0
        lse_slow = jax.scipy.special.logsumexp(jnp.where(hmask_e, decay32 + 10.0 * cosine, -1e4), axis=-1) / 10.0
        ri_fast_slow = jnp.where(any_valid, lse_fast - lse_slow, 0.0)

        # 7: same-type & same-source as newest history event + best-match recency + within-cat cos
        rec_w = (1.0 / (1.0 + slots))[None, None, :]
        st_m = (hist_has_emb & (hist_et == hist_et[:, :1]))[:, None, :]
        st_max = jnp.where(st_m, cosine, absent).max(axis=-1)
        st_w = rec_w * st_m.astype(jnp.float32)
        st_wmean = (cosine * st_w).sum(axis=-1) / jnp.maximum(st_w.sum(axis=-1), 1e-4)

        ss_m = (hist_has_emb & (hist_es == hist_es[:, :1]))[:, None, :]
        ss_max = jnp.where(ss_m, cosine, absent).max(axis=-1)
        ss_w = rec_w * ss_m.astype(jnp.float32)
        ss_wmean = (cosine * ss_w).sum(axis=-1) / jnp.maximum(ss_w.sum(axis=-1), 1e-4)

        best_slot = masked_cos.argmax(axis=-1).astype(jnp.float32)
        best_match_rec = jnp.where(any_valid, 1.0 / (1.0 + best_slot), 0.0)
        cat_max_cos = jnp.where(same_cat_he, cosine, absent).max(axis=-1)
        cat_he_cnt = jnp.maximum(same_cat_he.astype(jnp.float32).sum(axis=-1), 1.0)
        cat_pos_share = (same_cat_he & (cosine > 0)).astype(jnp.float32).sum(axis=-1) / cat_he_cnt

        # 10: within-category feed-relative mean diff and percentile rank
        scf_w = same_cat_f.astype(jnp.float32)
        scf_n = jnp.maximum(scf_w.sum(axis=-1), 1.0)
        cat_rel: list[jax.Array] = []
        for x in (numeric[..., 0], numeric[..., 1], numeric[..., 2], numeric[..., 4], best):
            c_mean = (x[:, None, :] * scf_w).sum(axis=-1) / scf_n
            mine = x[:, :, None]
            other = x[:, None, :]
            below = ((other < mine) & same_cat_f).sum(axis=-1).astype(jnp.float32)
            equal = ((other == mine) & same_cat_f).sum(axis=-1).astype(jnp.float32) - 1.0
            c_rank = (below + 0.5 * equal) / jnp.maximum(scf_n - 1.0, 1.0)
            cat_rel.extend([x - c_mean, c_rank])

        # 3: interactions & sharpness
        f1_f5 = numeric[..., 0] * numeric[..., 4]
        f3_f5 = numeric[..., 2] * numeric[..., 4]
        sharp = best - top3

        v2_cols = [
            ri_global, ri_cat, ri_fast_slow, cos_newest,
            st_max, st_wmean, ss_max, ss_wmean, best_match_rec, cat_max_cos, cat_pos_share,
            *cat_rel,
            f1_f5, f3_f5, sharp,
        ]
        assert len(v2_cols) == N_V2_DENSE
        cols.extend(v2_cols)

    if extra_v35:
        # 2: Moscow time-of-day sin/cos
        h_sin = jnp.broadcast_to(batch["hour_sin"].astype(jnp.float32)[:, None], feed_share.shape)
        h_cos = jnp.broadcast_to(batch["hour_cos"].astype(jnp.float32)[:, None], feed_share.shape)
        # 3: cos(cand, feed_centroid) + percentile rank + z-score (ONLY residual feature passing 95% CI on x87+TM!)
        valid_e = (mask & (~cand_no_emb)).astype(jnp.float32)  # [B, M]
        f_sum = (cand_unit * valid_e[:, :, None]).sum(axis=1, keepdims=True)  # [B, 1, 128]
        f_cent = f_sum * jax.lax.rsqrt((f_sum * f_sum).sum(axis=-1, keepdims=True) + 1e-8)
        cos_fcent = jnp.einsum("bmd,bkd->bm", cand_unit, f_cent, precision=jax.lax.Precision.HIGHEST) * valid_e
        cfc_rk = _percentile_rank(cos_fcent, mask, count)
        cfc_z = _zscore(cos_fcent, weight, count)
        # 1: cos(cand, within-category feed centroid)
        sc_ve = (same_cat_f & (~cand_no_emb[:, None, :])).astype(jnp.float32)  # [B, M, M]
        c_sum = jnp.einsum("bmn,bnd->bmd", sc_ve, cand_unit, precision=jax.lax.Precision.HIGHEST)
        c_cent = c_sum * jax.lax.rsqrt((c_sum * c_sum).sum(axis=-1, keepdims=True) + 1e-8)
        cos_ccent = (cand_unit * c_cent).sum(axis=-1) * valid_e
        # 2: within-exact-f2 sub-topic cluster mean-centered cos_user & best_hist
        f2 = numeric[..., 1]
        same_f2 = ((jnp.abs(f2[:, :, None] - f2[:, None, :]) < 1e-6) & (f2[:, :, None] > 1e-6) & mask[:, None, :])
        sf2_w = same_f2.astype(jnp.float32)
        sf2_n = jnp.maximum(sf2_w.sum(axis=-1), 1.0)
        f2_cu_diff = cos_user - (cos_user[:, None, :] * sf2_w).sum(axis=-1) / sf2_n
        f2_bh_diff = best - (best[:, None, :] * sf2_w).sum(axis=-1) / sf2_n
        v35_cols = [h_sin, h_cos, cos_fcent, cfc_rk, cfc_z, cos_ccent, f2_cu_diff, f2_bh_diff]
        assert len(v35_cols) == N_V35_DENSE
        cols.extend(v35_cols)

    # Pre-computed view columns: raw ones, then percentile rank & z-score of ranked ones
    base_block = jnp.stack(cols, axis=-1)
    parts = [base_block]
    if raw_indices:
        parts.append(inputs[..., list(raw_indices)])
    if ranked_indices:
        rel = []
        for j in ranked_indices:
            xj = inputs[..., j]
            rel.extend([_percentile_rank(xj, mask, count), _zscore(xj, weight, count)])
        parts.append(jnp.stack(rel, axis=-1))
    block = jnp.concatenate(parts, axis=-1)
    block = jnp.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)
    return block, cosine * hmask_e.astype(jnp.float32)
