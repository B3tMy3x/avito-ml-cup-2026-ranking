"""V3 Listwise Neural Feed Ranker (JAX, BF16 compute with FP32 scoring heads).

Major upgrades over model.py (hv/v2):
  1. Direct transfer from 450M-event Contrastive Next-Item Pretraining (pretrain_next_item.py):
     - Shift-invariant Causal History Transformer (rel_bias[k-j], 4 SwiGLU layers, d=384)
     - End-to-end differentiable Next-Item Alignment score dot(q_next(h0), k_item(cand)) + feed z-score
  2. Multi-Dimensional Candidate x History Cross-Attention Bias [B, H, M, 1+K]:
     - Uses [cos, same_cat, cos*same_cat, log_recency, hist_valid_emb] + learned per-head (event_type, event_source) bias
     - Fixes the 14% missing-embedding blind spot in cross-attention!
  3. Periodic Linear-ReLU (PLR) Embeddings on continuous f1..f5 + core dense signals:
     - Sharp tree-like resolution on continuous features inside pure neural net!
  4. Full 10-channel Candidate x Candidate Pairwise Attention Bias in set_blocks:
     - [ccos, ndup, scat, df1, df2, df3, df4, df5, d_cos_user, d_best_hist]
  5. Supports both history_arch="causal_tf" (pretrain-compatible!) and "bigru".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from jax_hv.model import (
    EMBEDDING_DIM,
    MAX_HISTORY,
    N_CATEGORIES,
    N_EVENT_SOURCES,
    N_EVENT_TYPES,
    _drop,
    _gru_dir,
    _history_retrieval,
    _init_emb,
    _init_gru_layer,
    _init_linear,
    _init_ln,
    _init_tf_block,
    _lin,
    _ln,
    _tf_block,
)
from jax_hv.pretrain_next_item import (
    N_REL_BUCKETS,
    _causal_hist_block,
    _init_causal_hist_block,
    encode_item_key,
    make_rel_dist_buckets,
    predict_next_query,
)

N_PLR_FEATS = 20
N_PLR_FREQS = 16


@dataclass(frozen=True)
class ModelV3Config:
    n_dense: int
    d_model: int = 384
    n_heads: int = 8
    n_history_layers: int = 4
    n_blocks: int = 4
    ffn_mult: int = 2
    dropout: float = 0.1
    retrieval_slots: int = 16
    history_arch: str = "causal_tf"    # "causal_tf" (pretrain-compatible) | "bigru" | "convmixer"
    use_plr: bool = True
    use_rich_cross_bias: bool = True
    use_next_item_head: bool = True
    use_v35_pair: bool = False
    proj_dim: int = 128
    dcn_layers: int = 2
    pop_dropout: float = 0.15
    pop_col_indices: tuple[int, ...] = ()


def init_v3_params(key: jax.Array, cfg: ModelV3Config) -> dict[str, Any]:
    d = cfg.d_model
    ks = jax.random.split(key, 40)
    p: dict[str, Any] = {
        "category": _init_emb(ks[0], N_CATEGORIES, d, std=0.02),
        "cand_content": _init_linear(ks[1], 2 * EMBEDDING_DIM, d),
        "cand_miss": jnp.zeros((d,), dtype=jnp.float32),
        "dense_fc1": _init_linear(ks[2], cfg.n_dense, 2 * d),
        "dense_fc2": _init_linear(ks[3], 2 * d, d),
        "cand_norm": _init_ln(d),
        "domain": _init_emb(ks[4], 3, d, std=0.02),
        "user_content": _init_linear(ks[5], EMBEDDING_DIM, d),
        "hist_content": _init_linear(ks[6], EMBEDDING_DIM, d),
        "hist_miss": jnp.zeros((d,), dtype=jnp.float32),
        "event_type": _init_emb(ks[7], N_EVENT_TYPES + 1, d, std=0.02),
        "event_source": _init_emb(ks[8], N_EVENT_SOURCES, d, std=0.02),
        "recency": _init_emb(ks[9], MAX_HISTORY, d, std=0.02),
        "hist_norm": _init_ln(d),
        "out_ln": _init_ln(d),
        # TabR-style HistoryRetrieval (top-16)
        "ret_key": _init_linear(ks[10], EMBEDDING_DIM, 64, bias=False),
        "ret_sim_scale": jnp.array(4.0, dtype=jnp.float32),
        "ret_type_bias": {"emb": jnp.zeros((N_EVENT_TYPES + 1, 1), dtype=jnp.float32)},
        "ret_sink": jnp.zeros((1,), dtype=jnp.float32),
        "ret_et": _init_emb(ks[11], N_EVENT_TYPES + 1, d, std=0.02),
        "ret_es": _init_emb(ks[12], N_EVENT_SOURCES, d, std=0.02),
        "ret_rec": _init_emb(ks[13], 9, d, std=0.02),
        "ret_diff_in": _init_linear(ks[14], 64, 128),
        "ret_diff_out": _init_linear(ks[15], 128, d, bias=False),
        "ret_vnorm": _init_ln(d),
        "ret_out": _init_linear(ks[16], d, d, zero=True),
        # Score heads (FP32)
        "head_ln": _init_ln(d),
        "head_fc1": _init_linear(ks[17], d, d),
        "head_fc2": _init_linear(ks[18], d, 1),
        "pos_ln": _init_ln(d),
        "pos_fc1": _init_linear(ks[19], d, d),
        "pos_fc2": _init_linear(ks[20], d, 1),
        "wide": _init_linear(ks[21], cfg.n_dense, 1),
    }

    # History backbone
    if cfg.history_arch == "causal_tf":
        hks = jax.random.split(ks[22], cfg.n_history_layers)
        p["hist_blocks"] = {
            f"b{i}": _init_causal_hist_block(hks[i], d, cfg.n_heads, cfg.ffn_mult)
            for i in range(cfg.n_history_layers)
        }
    elif cfg.history_arch == "bigru":
        gks = jax.random.split(ks[22], cfg.n_history_layers + 2)
        p["gru_layers"] = {f"g{i}": _init_gru_layer(gks[i], d, d // 2) for i in range(cfg.n_history_layers)}
        p["gru_norm"] = _init_ln(d)
        p["gru_user_ln"] = _init_ln(2 * d)
        p["gru_user_proj"] = _init_linear(gks[-1], 2 * d, d)
    elif cfg.history_arch == "convmixer":
        cks = jax.random.split(ks[22], 3 * cfg.n_history_layers + 2)
        # Multi-scale depthwise 1D ConvMixer (kernels 3, 5, 9, 17 across layers) + pointwise SwiGLU!
        p["conv_layers"] = {}
        for i in range(cfg.n_history_layers):
            ksize = (3, 5, 9, 17)[i % 4]
            p["conv_layers"][f"c{i}"] = {
                "ln1": _init_ln(d),
                "dw": jax.random.normal(cks[3 * i], (ksize, 1, d), dtype=jnp.float32) * (1.0 / math.sqrt(ksize)),
                "dw_b": jnp.zeros((d,), dtype=jnp.float32),
                "ln2": _init_ln(d),
                "pw1": _init_linear(cks[3 * i + 1], d, 2 * d),
                "pw2": _init_linear(cks[3 * i + 2], 2 * d, d, zero=True),
            }
        p["conv_norm"] = _init_ln(d)
        p["conv_user_ln"] = _init_ln(2 * d)
        p["conv_user_proj"] = _init_linear(cks[-1], 2 * d, d)
    else:
        raise ValueError(cfg.history_arch)

    # Next-item pretrained alignment branch (directly loaded from pretrain_next_item!)
    if cfg.use_next_item_head:
        p["pred_fc1"] = _init_linear(ks[23], d, d)
        p["pred_fc2"] = _init_linear(ks[24], d, cfg.proj_dim)
        p["pred2_fc"] = _init_linear(ks[25], d, cfg.proj_dim)
        p["key_emb"] = _init_linear(ks[26], EMBEDDING_DIM, d)
        p["key_ln"] = _init_ln(d)
        p["key_fc"] = _init_linear(ks[27], d, cfg.proj_dim)
        p["ni_tok_proj"] = _init_linear(ks[28], 4, d, zero=True)
        p["ni_wide"] = jnp.zeros((4,), dtype=jnp.float32)

    # Cross & Set Transformer blocks
    bks = jax.random.split(ks[29], 2 * cfg.n_blocks)
    p["cross_blocks"] = {
        f"b{i}": _init_tf_block(bks[2 * i], d, cfg.n_heads, cfg.ffn_mult, True, True)
        for i in range(cfg.n_blocks)
    }
    p["set_blocks"] = {
        f"b{i}": _init_tf_block(bks[2 * i + 1], d, cfg.n_heads, cfg.ffn_mult, False, True)
        for i in range(cfg.n_blocks)
    }

    # Rich Multi-Dim Candidate x History Cross-Attention Bias [B, H, M, 1+K]
    if cfg.use_rich_cross_bias:
        # 5 continuous pair features: [cos, same_cat, cos*same_cat, log_rec, hist_has_emb] -> H
        p["ch_fc1"] = _init_linear(ks[30], 5, 16)
        p["ch_fc2"] = _init_linear(ks[31], 16, cfg.n_heads, zero=True)
        p["ch_et_bias"] = {"emb": jnp.zeros((N_EVENT_TYPES + 1, cfg.n_heads), dtype=jnp.float32)}
        p["ch_es_bias"] = {"emb": jnp.zeros((N_EVENT_SOURCES, cfg.n_heads), dtype=jnp.float32)}
        p["ch_user_bias"] = jnp.zeros((cfg.n_heads,), dtype=jnp.float32)
        p["ch_cos_scale"] = jnp.linspace(0.0, 8.0, cfg.n_heads, dtype=jnp.float32)

    # Full 10-channel (or 11-channel V3.5 with same_f2) Candidate x Candidate Pairwise Attention Bias
    n_pair_ch = 11 if cfg.use_v35_pair else 10
    p["pair_fc1"] = _init_linear(ks[32], n_pair_ch, 24)
    p["pair_fc2"] = _init_linear(ks[33], 24, cfg.n_heads, zero=True)

    # PLR Periodic Embeddings for core continuous features (f1..f5 + top dense signals)
    if cfg.use_plr:
        p["plr_freq"] = jax.random.normal(ks[34], (N_PLR_FEATS, N_PLR_FREQS), dtype=jnp.float32) * 0.5
        p["plr_fc1"] = _init_linear(ks[35], N_PLR_FEATS * 2 * N_PLR_FREQS, d)
        p["plr_fc2"] = _init_linear(ks[36], d, d, zero=True)

    # Low-rank DCNv2 on dense block
    if cfg.dcn_layers > 0:
        dks = jax.random.split(ks[37], 2 * cfg.dcn_layers + 1)
        p["dcn"] = {
            f"l{i}": {
                "u": jax.random.uniform(dks[2 * i], (cfg.n_dense, 32), minval=-0.1, maxval=0.1),
                "v": jax.random.uniform(dks[2 * i + 1], (32, cfg.n_dense), minval=-0.1, maxval=0.1),
                "b": jnp.zeros((cfg.n_dense,), dtype=jnp.float32),
            }
            for i in range(cfg.dcn_layers)
        }
        p["dcn_out"] = _init_linear(dks[-1], cfg.n_dense, d, zero=True)

    return p


def load_pretrain_into_v3(v3_params: dict[str, Any], pt_params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Transfer all matching pretrained weights from pretrain_next_item.py into ModelV3 params!"""
    out = dict(v3_params)
    loaded = []
    transfer_keys = [
        "category", "hist_content", "hist_miss", "event_type", "event_source",
        "hist_norm", "hist_blocks", "out_ln",
        "pred_fc1", "pred_fc2", "pred2_fc", "key_emb", "key_ln", "key_fc",
    ]
    for k in transfer_keys:
        if k in out and k in pt_params:
            out[k] = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), pt_params[k])
            loaded.append(k)
    return out, loaded


def forward_v3(
    params: dict[str, Any],
    dense_stats: tuple[jax.Array, jax.Array],
    batch: dict[str, jax.Array],
    dense_raw: jax.Array,
    cosine: jax.Array,
    cfg: ModelV3Config,
    rng: jax.Array | None = None,
    train: bool = False,
    inference_domain: int = 1,
) -> tuple[jax.Array, jax.Array]:
    dtype = jnp.bfloat16
    mean, std = dense_stats
    dense_f32 = jnp.clip((dense_raw - mean) / jnp.maximum(std, 1e-3), -6.0, 6.0)

    ks = jax.random.split(rng, 16 + 4 * cfg.n_history_layers + 4 * cfg.n_blocks) if (train and rng is not None) else None
    ki = 0
    def next_k():
        nonlocal ki
        if ks is None:
            return None
        k = ks[ki]; ki += 1
        return k

    # Per-candidate popularity/covis/exposure dropout (aging-proof!)
    if train and cfg.pop_dropout > 0.0 and cfg.pop_col_indices:
        dm = jax.random.bernoulli(next_k(), cfg.pop_dropout, dense_f32.shape[:2])
        pop_mask = jnp.zeros((cfg.n_dense,), dtype=jnp.bool_).at[jnp.array(cfg.pop_col_indices)].set(True)
        dense_f32 = jnp.where(dm[:, :, None] & pop_mask[None, None, :], 0.0, dense_f32)

    dense_bf = dense_f32.astype(dtype)
    cand_unit = batch["candidate_unit"].astype(dtype)
    user_unit = batch["user_unit"].astype(dtype)
    hist_unit = batch["history_unit"].astype(dtype)
    mask = batch["candidate_mask"]
    B, M = mask.shape
    K = hist_unit.shape[1]

    # Candidate token
    cc_in = jnp.concatenate([cand_unit, cand_unit * user_unit[:, None, :]], axis=-1)
    token = (_lin(params["cand_content"], cc_in)
             + params["category"]["emb"][batch["candidate_category"]].astype(dtype)
             + _lin(params["dense_fc2"], jax.nn.gelu(_lin(params["dense_fc1"], dense_bf)))
             + batch["candidate_no_embedding"][:, :, None].astype(dtype) * params["cand_miss"].astype(dtype))

    # PLR Periodic Embeddings on top 20 core continuous features (indices 0..19: f1..f5 raw/z/rank + emb_norm + cos_user + best)
    if cfg.use_plr:
        x_plr = dense_f32[..., :N_PLR_FEATS]  # [B, M, 20]
        ang = 2.0 * math.pi * x_plr[..., :, None] * params["plr_freq"][None, None, :, :]  # [B, M, 20, F]
        p_feat = jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1).reshape(B, M, -1).astype(dtype)
        token = token + _lin(params["plr_fc2"], jax.nn.gelu(_lin(params["plr_fc1"], p_feat)))

    # Low-rank DCNv2
    if cfg.dcn_layers > 0:
        x0 = dense_bf
        xl = x0
        for i in range(cfg.dcn_layers):
            lp = params["dcn"][f"l{i}"]
            xl = xl + x0 * ((xl @ lp["u"].astype(dtype)) @ lp["v"].astype(dtype) + lp["b"].astype(dtype))
        token = token + _lin(params["dcn_out"], xl)

    token = _ln(params["cand_norm"], token)

    # Domain embedding
    if "domain_mix" in batch and batch["domain_mix"] is not None:
        dom = (batch["domain_mix"].astype(jnp.float32) @ params["domain"]["emb"])[:, None, :].astype(dtype)
    else:
        dom = params["domain"]["emb"][inference_domain][None, None, :].astype(dtype)
    token = token + dom

    # History encoding
    user_tok = _lin(params["user_content"], user_unit)[:, None, :]
    h_tok = (_lin(params["hist_content"], hist_unit)
             + params["category"]["emb"][batch["history_category"]].astype(dtype)
             + params["event_type"]["emb"][batch["history_event_type"]].astype(dtype)
             + params["event_source"]["emb"][batch["history_event_source"]].astype(dtype)
             + (~batch["history_has_embedding"])[:, :, None].astype(dtype) * params["hist_miss"].astype(dtype))
    if cfg.history_arch != "causal_tf":
        h_tok = h_tok + params["recency"]["emb"][jnp.arange(K)][None, :, :].astype(dtype)
    h_tok = _ln(params["hist_norm"], h_tok) * batch["history_mask"][:, :, None].astype(dtype)

    if cfg.history_arch == "causal_tf":
        rel_b = make_rel_dist_buckets(K)
        # Allow causal attention k >= j during history encoding (100% identical to pretraining!)
        c_mask = jnp.triu(jnp.ones((K, K), dtype=jnp.bool_))[None, None, :, :]
        h_enc = h_tok
        for i in range(cfg.n_history_layers):
            h_enc = _causal_hist_block(params["hist_blocks"][f"b{i}"], h_enc, batch["history_mask"],
                                       rel_b, c_mask, cfg.n_heads, cfg.dropout, next_k(), train)
            h_enc = h_enc * batch["history_mask"][:, :, None].astype(dtype)
        h_enc = _ln(params["out_ln"], h_enc) * batch["history_mask"][:, :, None].astype(dtype)
        ctx = jnp.concatenate([user_tok, h_enc], axis=1)
    elif cfg.history_arch == "bigru":
        h_enc = h_tok
        for i in range(cfg.n_history_layers):
            gp = params["gru_layers"][f"g{i}"]
            fwd = _gru_dir(h_enc, gp["wx_fwd"], gp["wh_fwd"], gp["b_fwd"], reverse=False)
            bwd = _gru_dir(h_enc, gp["wx_bwd"], gp["wh_bwd"], gp["b_bwd"], reverse=True)
            h_enc = (h_enc + _drop(jnp.concatenate([fwd, bwd], axis=-1), cfg.dropout, next_k(), train))
            h_enc = h_enc * batch["history_mask"][:, :, None].astype(dtype)
        h_enc = _ln(params["gru_norm"], h_enc) * batch["history_mask"][:, :, None].astype(dtype)
        has_h = (batch["history_length"] > 0)[:, None, None].astype(dtype)
        u_en = user_tok + _drop(_lin(params["gru_user_proj"], _ln(params["gru_user_ln"],
                                jnp.concatenate([user_tok, h_enc[:, :1, :] * has_h], axis=-1))), cfg.dropout, next_k(), train)
        ctx = jnp.concatenate([u_en, h_enc], axis=1)
    else:
        # Multi-scale depthwise 1D ConvMixer over history!
        h_enc = h_tok
        hm_f = batch["history_mask"][:, :, None].astype(dtype)
        for i in range(cfg.n_history_layers):
            cp = params["conv_layers"][f"c{i}"]
            xn = _ln(cp["ln1"], h_enc)
            # Depthwise 1D conv along K axis (NWC layout, feature_group_count=d)
            dw_out = jax.lax.conv_general_dilated(
                xn, cp["dw"].astype(dtype), window_strides=(1,), padding="SAME",
                dimension_numbers=("NWC", "WIO", "NWC"), feature_group_count=cfg.d_model,
            ) + cp["dw_b"].astype(dtype)
            h_enc = (h_enc + _drop(jax.nn.gelu(dw_out), cfg.dropout, next_k(), train)) * hm_f
            pw_out = _lin(cp["pw2"], jax.nn.gelu(_lin(cp["pw1"], _ln(cp["ln2"], h_enc))))
            h_enc = (h_enc + _drop(pw_out, cfg.dropout, next_k(), train)) * hm_f
        h_enc = _ln(params["conv_norm"], h_enc) * hm_f
        has_h = (batch["history_length"] > 0)[:, None, None].astype(dtype)
        u_en = user_tok + _drop(_lin(params["conv_user_proj"], _ln(params["conv_user_ln"],
                                jnp.concatenate([user_tok, h_enc[:, :1, :] * has_h], axis=-1))), cfg.dropout, next_k(), train)
        ctx = jnp.concatenate([u_en, h_enc], axis=1)

    ctx_mask = jnp.concatenate([jnp.ones((B, 1), dtype=jnp.bool_), batch["history_mask"]], axis=1)

    # End-to-end differentiable Next-Item Alignment features!
    ni_f32 = None
    if cfg.use_next_item_head:
        has_h_f = (batch["history_length"] > 0).astype(jnp.float32)[:, None]
        q1, q2 = predict_next_query(params, h_enc[:, 0, :])  # [B, proj_dim] from newest history state!
        k_cand = encode_item_key(params, batch["candidate_unit"], batch["candidate_category"])  # [B, M, proj_dim]
        c_ok = (~batch["candidate_no_embedding"]).astype(jnp.float32) * has_h_f
        s1 = jnp.einsum("bd,bmd->bm", q1, k_cand, preferred_element_type=jnp.float32) * c_ok
        s2 = jnp.einsum("bd,bmd->bm", q2, k_cand, preferred_element_type=jnp.float32) * c_ok
        w_m = mask.astype(jnp.float32)
        cnt = jnp.maximum(w_m.sum(axis=1, keepdims=True), 1.0)
        mu1 = (s1 * w_m).sum(axis=1, keepdims=True) / cnt
        sd1 = jnp.sqrt(((s1 - mu1) ** 2 * w_m).sum(axis=1, keepdims=True) / cnt + 1e-6)
        z1 = jnp.clip((s1 - mu1) / sd1, -6.0, 6.0)
        mu2 = (s2 * w_m).sum(axis=1, keepdims=True) / cnt
        sd2 = jnp.sqrt(((s2 - mu2) ** 2 * w_m).sum(axis=1, keepdims=True) / cnt + 1e-6)
        z2 = jnp.clip((s2 - mu2) / sd2, -6.0, 6.0)
        ni_f32 = jnp.stack([s1, z1, s2, z2], axis=-1)  # [B, M, 4]
        token = token + _lin(params["ni_tok_proj"], ni_f32.astype(dtype))

    # TabR-style HistoryRetrieval (top-16)
    token = token + _history_retrieval(
        params, cand_unit, hist_unit, batch["history_has_embedding"],
        batch["history_event_type"], batch["history_event_source"], cosine,
        batch["candidate_no_embedding"], cfg.retrieval_slots, cfg.dropout, next_k(), train,
    )

    # Rich Multi-Dim Candidate x History Cross-Attention Bias [B, H, M, 1+K]
    cos_u = jnp.einsum("bmd,bd->bm", cand_unit, user_unit, preferred_element_type=jnp.float32)
    if cfg.use_rich_cross_bias:
        scat_ch = (batch["candidate_category"][:, :, None] == batch["history_category"][:, None, :]).astype(jnp.float32)
        log_rec = jnp.broadcast_to((jnp.log1p(jnp.arange(K, dtype=jnp.float32)) / math.log(257.0))[None, None, :], (B, M, K))
        h_has_f = jnp.broadcast_to(batch["history_has_embedding"].astype(jnp.float32)[:, None, :], (B, M, K))
        ch_in = jnp.stack([cosine, scat_ch, cosine * scat_ch, log_rec, h_has_f], axis=-1).astype(dtype)  # [B, M, K, 5]
        ch_mlp = _lin(params["ch_fc2"], jax.nn.gelu(_lin(params["ch_fc1"], ch_in))).astype(jnp.float32)  # [B, M, K, H]
        # Add per-head event_type & event_source bias [B, 1, K, H] + cosine scale
        et_b = params["ch_et_bias"]["emb"][batch["history_event_type"]][:, None, :, :]
        es_b = params["ch_es_bias"]["emb"][batch["history_event_source"]][:, None, :, :]
        b_hist = (ch_mlp + et_b + es_b + cosine[..., None] * params["ch_cos_scale"][None, None, None, :]).transpose(0, 3, 1, 2)  # [B, H, M, K]
        b_user = (cos_u[:, None, :, None] * params["ch_cos_scale"][None, :, None, None]
                  + params["ch_user_bias"][None, :, None, None])  # [B, H, M, 1]
        cross_bias = jnp.concatenate([b_user, b_hist], axis=-1)  # [B, H, M, 1+K]
    else:
        cross_bias = jnp.concatenate([cos_u[:, :, None], cosine], axis=-1)

    # Full 10-channel Candidate x Candidate Pairwise Attention Bias [B, H, M, M]
    ccos = jnp.einsum("bmd,bnd->bmn", cand_unit, cand_unit, preferred_element_type=jnp.float32)
    valid_p = (~batch["candidate_no_embedding"][:, :, None]) & (~batch["candidate_no_embedding"][:, None, :])
    ccos = jnp.where(valid_p, ccos, 0.0)
    ndup = (ccos > 0.90).astype(jnp.float32)
    scat = (batch["candidate_category"][:, :, None] == batch["candidate_category"][:, None, :]).astype(jnp.float32)
    cnum = batch["candidate_numeric"].astype(jnp.float32)
    dfs = [jnp.clip(cnum[:, :, j:j + 1] - cnum[:, None, :, j], -3.0, 3.0) for j in range(5)]
    d_cu = jnp.clip(cos_u[:, :, None] - cos_u[:, None, :], -2.0, 2.0)
    best_h = dense_raw[..., 19]  # best history cosine (index 19 in dense.py!)
    d_bh = jnp.clip(best_h[:, :, None] - best_h[:, None, :], -2.0, 2.0)
    p_chans = [ccos, ndup, scat, *dfs, d_cu, d_bh]
    if cfg.use_v35_pair:
        f2 = cnum[:, :, 1]
        same_f2 = ((jnp.abs(f2[:, :, None] - f2[:, None, :]) < 1e-6) & (f2[:, :, None] > 1e-6)).astype(jnp.float32)
        p_chans.append(same_f2)
    p_in = jnp.stack(p_chans, axis=-1).astype(dtype)
    pair_bias = _lin(params["pair_fc2"], jax.nn.gelu(_lin(params["pair_fc1"], p_in))).transpose(0, 3, 1, 2)

    for i in range(cfg.n_blocks):
        token = _tf_block(params["cross_blocks"][f"b{i}"], token, ctx, ctx_mask, cross_bias,
                          cfg.n_heads, cfg.dropout, True, next_k(), train)
        token = _tf_block(params["set_blocks"][f"b{i}"], token, None, mask, pair_bias,
                          cfg.n_heads, cfg.dropout, True, next_k(), train)
    token = token + dom

    # Heads in TRUE float32 (HIGHEST precision on TPU MXU)
    tok_f32 = token.astype(jnp.float32)
    wide = _lin(params["wide"], dense_f32, high_prec=True)[..., 0]
    if ni_f32 is not None:
        wide = wide + (ni_f32 * params["ni_wide"][None, None, :]).sum(axis=-1)
    score = _lin(params["head_fc2"], jax.nn.gelu(_lin(params["head_fc1"], _ln(params["head_ln"], tok_f32), high_prec=True)), high_prec=True)[..., 0] + wide
    pos_score = _lin(params["pos_fc2"], jax.nn.gelu(_lin(params["pos_fc1"], _ln(params["pos_ln"], tok_f32), high_prec=True)), high_prec=True)[..., 0]
    return score, pos_score
