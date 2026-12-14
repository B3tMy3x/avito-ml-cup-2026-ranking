"""Pure-JAX Multi-Architecture Feed Ranker for TPU v5e (BF16 compute, FP32 heads & reductions).

Supports:
  - history_arch: "transformer" | "bigru" | "conv_mixer"
  - dcn_layers: 0 | 2 | 3 (explicit DCNv2 cross network on dense block)
  - cand_pair_bias: learned [B, H, M, M] candidate-candidate pairwise attention bias in set_blocks
  - pal_exam: PAL + exit-on-click additive examination bias tower (training only, gated by 1 - p_random)
  - use_swiglu: SwiGLU FFN in Transformer blocks
  - pop_dropout: per-candidate dropout of popularity/covis/exposure columns during training
  - n_finetune_extras: optional zero-init residual branch for 5-fold val fine-tuning
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

EMBEDDING_DIM = 128
MAX_HISTORY = 256
N_CATEGORIES = 54
N_EVENT_TYPES = 10
N_EVENT_SOURCES = 32
MAX_POS = 300


@dataclass(frozen=True)
class ModelConfig:
    n_dense: int
    d_model: int = 384
    n_heads: int = 8
    n_history_layers: int = 3
    n_blocks: int = 4
    ffn_mult: int = 2
    dropout: float = 0.1
    retrieval_slots: int = 16
    history_arch: str = "transformer"   # "transformer" | "bigru" | "conv_mixer"
    use_swiglu: bool = True
    cand_pair_bias: bool = True
    pal_exam: bool = True
    dcn_layers: int = 0
    pop_dropout: float = 0.0
    pop_col_indices: tuple[int, ...] = ()
    n_finetune_extras: int = 0


def _pt_linear_init(key, shape):
    """Exact PyTorch nn.Linear default init: U(-1/sqrt(in_features), 1/sqrt(in_features))."""
    bound = 1.0 / math.sqrt(shape[0])
    return jax.random.uniform(key, shape, dtype=jnp.float32, minval=-bound, maxval=bound)


def _init_linear(key, din: int, dout: int, bias: bool = True, zero: bool = False) -> dict[str, jax.Array]:
    if zero:
        d = {"w": jnp.zeros((din, dout), dtype=jnp.float32)}
        if bias:
            d["b"] = jnp.zeros((dout,), dtype=jnp.float32)
    else:
        kw, kb = jax.random.split(key, 2)
        d = {"w": _pt_linear_init(kw, (din, dout))}
        if bias:
            bound = 1.0 / math.sqrt(din)
            d["b"] = jax.random.uniform(kb, (dout,), dtype=jnp.float32, minval=-bound, maxval=bound)
    return d


def _init_ln(d: int) -> dict[str, jax.Array]:
    return {"g": jnp.ones((d,), dtype=jnp.float32), "b": jnp.zeros((d,), dtype=jnp.float32)}


def _init_emb(key, n: int, d: int, std: float = 1.0) -> dict[str, jax.Array]:
    """Matches PyTorch nn.Embedding default N(0, 1) unless std is explicitly passed (e.g. 0.02 for domain/exam)."""
    return {"emb": jax.random.normal(key, (n, d), dtype=jnp.float32) * std}


def _init_tf_block(key, d: int, n_heads: int, ffn_mult: int, sim_bias: bool, use_swiglu: bool) -> dict[str, Any]:
    ks = jax.random.split(key, 9)
    p: dict[str, Any] = {
        "nq": _init_ln(d),
        "nk": _init_ln(d),
        "nf": _init_ln(d),
        "wq": _init_linear(ks[0], d, d),
        "wk": _init_linear(ks[1], d, d),
        "wv": _init_linear(ks[2], d, d),
        "wo": _init_linear(ks[3], d, d),
        "wg": _init_linear(ks[4], d, d),
    }
    if sim_bias:
        p["sim_scale"] = jnp.linspace(0.0, 8.0, n_heads, dtype=jnp.float32)
    h = ffn_mult * d
    if use_swiglu:
        p["ffn_gate"] = _init_linear(ks[5], d, h)
        p["ffn_val"] = _init_linear(ks[6], d, h)
        p["ffn_out"] = _init_linear(ks[7], h, d)
    else:
        p["ffn_in"] = _init_linear(ks[5], d, h)
        p["ffn_out"] = _init_linear(ks[6], h, d)
    return p


def _init_gru_layer(key, din: int, dh: int) -> dict[str, Any]:
    ks = jax.random.split(key, 4)
    return {
        "wx_fwd": _pt_linear_init(ks[0], (din, 3 * dh)),
        "wh_fwd": _pt_linear_init(ks[1], (dh, 3 * dh)),
        "b_fwd": jnp.zeros((3 * dh,), dtype=jnp.float32),
        "wx_bwd": _pt_linear_init(ks[2], (din, 3 * dh)),
        "wh_bwd": _pt_linear_init(ks[3], (dh, 3 * dh)),
        "b_bwd": jnp.zeros((3 * dh,), dtype=jnp.float32),
    }


def init_params(key: jax.Array, cfg: ModelConfig) -> dict[str, Any]:
    d = cfg.d_model
    ks = jax.random.split(key, 32)
    p: dict[str, Any] = {
        "category": _init_emb(ks[0], N_CATEGORIES, d),
        "cand_content": _init_linear(ks[1], 2 * EMBEDDING_DIM, d),
        "cand_miss": jnp.zeros((d,), dtype=jnp.float32),
        "dense_fc1": _init_linear(ks[2], cfg.n_dense, 2 * d),
        "dense_fc2": _init_linear(ks[3], 2 * d, d),
        "cand_norm": _init_ln(d),
        "domain": _init_emb(ks[4], 3, d, std=0.02),
        "user_content": _init_linear(ks[5], EMBEDDING_DIM, d),
        "hist_content": _init_linear(ks[6], EMBEDDING_DIM, d),
        "hist_miss": jnp.zeros((d,), dtype=jnp.float32),
        "event_type": _init_emb(ks[7], N_EVENT_TYPES + 1, d),
        "event_source": _init_emb(ks[8], N_EVENT_SOURCES, d),
        "recency": _init_emb(ks[9], MAX_HISTORY, d),
        "hist_norm": _init_ln(d),
        # TabR-style HistoryRetrieval (top-16)
        "ret_key": _init_linear(ks[10], EMBEDDING_DIM, 64, bias=False),
        "ret_sim_scale": jnp.array(4.0, dtype=jnp.float32),
        "ret_type_bias": {"emb": jnp.zeros((N_EVENT_TYPES + 1, 1), dtype=jnp.float32)},
        "ret_sink": jnp.zeros((1,), dtype=jnp.float32),
        "ret_et": _init_emb(ks[11], N_EVENT_TYPES + 1, d),
        "ret_es": _init_emb(ks[12], N_EVENT_SOURCES, d),
        "ret_rec": _init_emb(ks[13], 9, d),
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

    # History encoder
    if cfg.history_arch == "transformer":
        hks = jax.random.split(ks[22], cfg.n_history_layers)
        p["hist_blocks"] = {
            f"b{i}": _init_tf_block(hks[i], d, cfg.n_heads, cfg.ffn_mult, False, cfg.use_swiglu)
            for i in range(cfg.n_history_layers)
        }
    elif cfg.history_arch == "bigru":
        n_l = max(1, cfg.n_history_layers)
        gks = jax.random.split(ks[22], n_l + 2)
        p["gru_layers"] = {f"g{i}": _init_gru_layer(gks[i], d, d // 2) for i in range(n_l)}
        p["gru_norm"] = _init_ln(d)
        p["gru_user_ln"] = _init_ln(2 * d)
        p["gru_user_proj"] = _init_linear(gks[-1], 2 * d, d)
    elif cfg.history_arch == "conv_mixer":
        n_l = max(1, cfg.n_history_layers)
        cks = jax.random.split(ks[22], n_l * 7 + 2)
        blocks = {}
        for i in range(n_l):
            o = 7 * i
            blocks[f"c{i}"] = {
                "ln1": _init_ln(d),
                "dw3": jax.random.normal(cks[o], (3, 1, d), dtype=jnp.float32) * (1.0 / math.sqrt(3)),
                "dw7": jax.random.normal(cks[o + 1], (7, 1, d), dtype=jnp.float32) * (1.0 / math.sqrt(7)),
                "dw15": jax.random.normal(cks[o + 2], (15, 1, d), dtype=jnp.float32) * (1.0 / math.sqrt(15)),
                "proj": _init_linear(cks[o + 3], 3 * d, d),
                "ln2": _init_ln(d),
                "ffn_gate": _init_linear(cks[o + 4], d, cfg.ffn_mult * d),
                "ffn_val": _init_linear(cks[o + 5], d, cfg.ffn_mult * d),
                "ffn_out": _init_linear(cks[o + 6], cfg.ffn_mult * d, d),
            }
        p["conv_blocks"] = blocks
        p["conv_user_ln"] = _init_ln(2 * d)
        p["conv_user_proj"] = _init_linear(cks[-1], 2 * d, d)
    else:
        raise ValueError(f"Unknown history_arch: {cfg.history_arch}")

    # Cross and Set Transformer blocks
    bks = jax.random.split(ks[23], 2 * cfg.n_blocks)
    p["cross_blocks"] = {
        f"b{i}": _init_tf_block(bks[2 * i], d, cfg.n_heads, cfg.ffn_mult, True, cfg.use_swiglu)
        for i in range(cfg.n_blocks)
    }
    p["set_blocks"] = {
        f"b{i}": _init_tf_block(bks[2 * i + 1], d, cfg.n_heads, cfg.ffn_mult, False, cfg.use_swiglu)
        for i in range(cfg.n_blocks)
    }

    if cfg.cand_pair_bias:
        p["pair_fc1"] = _init_linear(ks[24], 6, 16)
        p["pair_fc2"] = _init_linear(ks[25], 16, cfg.n_heads, zero=True)

    if cfg.pal_exam:
        p["exam_pos"] = _init_emb(ks[26], MAX_POS + 1, 32, std=0.02)
        p["exam_end"] = _init_emb(ks[27], MAX_POS + 1, 32, std=0.02)
        p["exam_fc1"] = _init_linear(ks[28], 70, 64)
        p["exam_fc2"] = _init_linear(ks[29], 64, 1, zero=True)

    if cfg.dcn_layers > 0:
        dks = jax.random.split(ks[30], 2 * cfg.dcn_layers + 1)
        # Low-rank DCNv2 (rank=32) on dense block, zero-init projection into token
        p["dcn"] = {
            f"l{i}": {
                "u": _pt_linear_init(dks[2 * i], (cfg.n_dense, 32)),
                "v": _pt_linear_init(dks[2 * i + 1], (32, cfg.n_dense)),
                "b": jnp.zeros((cfg.n_dense,), dtype=jnp.float32),
            }
            for i in range(cfg.dcn_layers)
        }
        p["dcn_out"] = _init_linear(dks[-1], cfg.n_dense, d, zero=True)

    if cfg.n_finetune_extras > 0:
        f1k, f2k = jax.random.split(ks[31], 2)
        p["ft_fc1"] = _init_linear(f1k, cfg.n_finetune_extras, 2 * d)
        p["ft_fc2"] = _init_linear(f2k, 2 * d, d, zero=True)

    return p


# --------------------------------------------------------------------------- ops
def _lin(p: dict[str, jax.Array], x: jax.Array, high_prec: bool = False) -> jax.Array:
    if high_prec:
        y = jnp.matmul(x, p["w"].astype(x.dtype), precision=jax.lax.Precision.HIGHEST)
    else:
        y = x @ p["w"].astype(x.dtype)
    if "b" in p:
        y = y + p["b"].astype(x.dtype)
    return y


def _ln(p: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    mu = xf.mean(axis=-1, keepdims=True)
    var = ((xf - mu) ** 2).mean(axis=-1, keepdims=True)
    y = (xf - mu) * jax.lax.rsqrt(var + 1e-5)
    return (y * p["g"] + p["b"]).astype(x.dtype)


def _drop(x: jax.Array, rate: float, rng: jax.Array | None, train: bool) -> jax.Array:
    if (not train) or rate <= 0.0 or rng is None:
        return x
    keep = 1.0 - rate
    m = jax.random.bernoulli(rng, keep, x.shape)
    return jnp.where(m, x / keep, 0.0).astype(x.dtype)


def _tf_block(p: dict[str, Any], x: jax.Array, ctx: jax.Array | None, ctx_mask: jax.Array,
              bias: jax.Array | None, n_heads: int, dropout: float, use_swiglu: bool,
              rng: jax.Array | None, train: bool) -> jax.Array:
    k1, k2, k3, k4 = (jax.random.split(rng, 4) if (train and rng is not None) else (None, None, None, None))
    q_in = _ln(p["nq"], x)
    k_in = q_in if ctx is None else _ln(p["nk"], ctx)

    B, N, D = q_in.shape
    K = k_in.shape[1]
    hd = D // n_heads

    q = _lin(p["wq"], q_in).reshape(B, N, n_heads, hd).transpose(0, 2, 1, 3)
    k = _lin(p["wk"], k_in).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)
    v = _lin(p["wv"], k_in).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)

    logits = jnp.einsum("bhnd,bhkd->bhnk", q, k, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(hd))
    if bias is not None:
        if bias.ndim == 4:
            logits = logits + bias.astype(jnp.float32)
        elif "sim_scale" in p:
            logits = logits + bias[:, None, :, :].astype(jnp.float32) * p["sim_scale"][None, :, None, None]
    logits = jnp.where(ctx_mask[:, None, None, :], logits, -1e9)
    attn = jax.nn.softmax(logits, axis=-1).astype(x.dtype)
    attn = _drop(attn, dropout, k1, train)
    out = jnp.einsum("bhnk,bhkd->bhnd", attn, v, preferred_element_type=jnp.float32).astype(x.dtype)
    gate = jax.nn.sigmoid(_lin(p["wg"], q_in)).reshape(B, N, n_heads, hd).transpose(0, 2, 1, 3)
    out = (out * gate).transpose(0, 2, 1, 3).reshape(B, N, D)
    out = _lin(p["wo"], out)
    x = x + _drop(out, dropout, k2, train)

    h = _ln(p["nf"], x)
    if use_swiglu:
        ff = _lin(p["ffn_out"], _drop(jax.nn.silu(_lin(p["ffn_gate"], h)) * _lin(p["ffn_val"], h), dropout, k3, train))
    else:
        ff = _lin(p["ffn_out"], _drop(jax.nn.gelu(_lin(p["ffn_in"], h)), dropout, k3, train))
    return x + _drop(ff, dropout, k4, train)


def _gru_dir(x: jax.Array, wx: jax.Array, wh: jax.Array, b: jax.Array, reverse: bool = False) -> jax.Array:
    """Fast scan GRU over [B, K, D] in bf16 -> [B, K, dh]."""
    B, K, _ = x.shape
    dh = wh.shape[0]
    if reverse:
        x = x[:, ::-1, :]
    x_proj = (x @ wx.astype(x.dtype) + b.astype(x.dtype)).transpose(1, 0, 2)  # [K, B, 3*dh]
    wh_t = wh.astype(x.dtype)

    def step(h, x_t):
        h_proj = h @ wh_t
        xr, xz, xn = jnp.split(x_t, 3, axis=-1)
        hr, hz, hn = jnp.split(h_proj, 3, axis=-1)
        r = jax.nn.sigmoid((xr + hr).astype(jnp.float32)).astype(x.dtype)
        z = jax.nn.sigmoid((xz + hz).astype(jnp.float32)).astype(x.dtype)
        n = jnp.tanh((xn + r * hn).astype(jnp.float32)).astype(x.dtype)
        h_new = (1.0 - z) * n + z * h
        return h_new, h_new

    _, ys = jax.lax.scan(step, jnp.zeros((B, dh), dtype=x.dtype), x_proj)
    ys = ys.transpose(1, 0, 2)  # [B, K, dh]
    return ys[:, ::-1, :] if reverse else ys


def _history_retrieval(p: dict[str, Any], cand_unit: jax.Array, hist_unit: jax.Array,
                       hist_has_emb: jax.Array, hist_et: jax.Array, hist_es: jax.Array,
                       cosine: jax.Array, cand_no_emb: jax.Array, n_slots: int,
                       dropout: float, rng: jax.Array | None, train: bool) -> jax.Array:
    B, M, K = cosine.shape
    ns = min(n_slots, K)
    cos_masked = jnp.where(hist_has_emb[:, None, :], cosine.astype(jnp.float32), -2.0)
    top, slot = jax.lax.top_k(cos_masked, ns)                      # [B, M, ns]
    valid = (top > -1.5) & (~cand_no_emb[:, :, None])

    ck = _lin(p["ret_key"], cand_unit)                             # [B, M, 64]
    hk = _lin(p["ret_key"], hist_unit)                             # [B, K, 64]
    b_idx = jnp.arange(B)[:, None, None]
    nk = hk[b_idx, slot]                                           # [B, M, ns, 64]
    diff = ck[:, :, None, :] - nk
    net = hist_et[b_idx, slot]                                     # [B, M, ns]
    nes = hist_es[b_idx, slot]                                     # [B, M, ns]
    bucket = jnp.clip(jnp.floor(jnp.log2(1.0 + slot.astype(jnp.float32))).astype(jnp.int32), 0, 8)

    logit = -(diff.astype(jnp.float32) ** 2).sum(axis=-1) + p["ret_sim_scale"] * top + p["ret_type_bias"]["emb"][net, 0]
    logit = jnp.where(valid, logit, -1e9)
    sink = jnp.broadcast_to(p["ret_sink"], (B, M, 1))
    weight = jax.nn.softmax(jnp.concatenate([sink, logit], axis=-1), axis=-1)[..., 1:]  # [B, M, ns]

    val = (p["ret_et"]["emb"][net].astype(cand_unit.dtype)
           + p["ret_es"]["emb"][nes].astype(cand_unit.dtype)
           + p["ret_rec"]["emb"][bucket].astype(cand_unit.dtype)
           + _lin(p["ret_diff_out"], _drop(jax.nn.relu(_lin(p["ret_diff_in"], diff)), dropout, rng, train)))
    val = _ln(p["ret_vnorm"], val)
    summary = (weight[..., None].astype(val.dtype) * val).sum(axis=2)
    return _lin(p["ret_out"], summary)


def exam_forward(p: dict[str, Any], position: jax.Array, feed_size: jax.Array, mask: jax.Array) -> jax.Array:
    """PAL + Exit-on-Click additive examination logit [B, M] in float32."""
    pos = jnp.clip(position, 0, MAX_POS).astype(jnp.int32)
    m = jnp.maximum(feed_size[:, None], 1).astype(jnp.int32)
    dist_end = jnp.clip(m - 1 - pos, 0, MAX_POS)
    pos_f = pos.astype(jnp.float32)
    end_f = dist_end.astype(jnp.float32)
    m_f = jnp.broadcast_to(m.astype(jnp.float32), pos_f.shape)
    cont = jnp.stack([
        pos_f / m_f,
        jnp.log1p(pos_f),
        jnp.log1p(end_f),
        (pos == 0).astype(jnp.float32),
        (dist_end == 0).astype(jnp.float32),
        jnp.log(m_f),
    ], axis=-1)
    x = jnp.concatenate([p["exam_pos"]["emb"][pos], p["exam_end"]["emb"][dist_end], cont], axis=-1)
    out = _lin(p["exam_fc2"], jax.nn.gelu(_lin(p["exam_fc1"], x, high_prec=True)), high_prec=True)[..., 0]
    return jnp.where(mask, out, 0.0)


def forward(
    params: dict[str, Any],
    dense_stats: tuple[jax.Array, jax.Array],
    batch: dict[str, jax.Array],
    dense_raw: jax.Array,
    cosine: jax.Array,
    cfg: ModelConfig,
    rng: jax.Array | None = None,
    train: bool = False,
    inference_domain: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Return (relevance_scores [B, M] f32, position_scores [B, M] f32)."""
    dtype = jnp.bfloat16
    mean, std = dense_stats
    dense_f32 = jnp.clip((dense_raw - mean) / jnp.maximum(std, 1e-3), -6.0, 6.0)

    ks = jax.random.split(rng, 10 + 4 * cfg.n_history_layers + 4 * cfg.n_blocks) if (train and rng is not None) else None
    ki = 0
    def next_k():
        nonlocal ki
        if ks is None:
            return None
        k = ks[ki]; ki += 1
        return k

    # Per-candidate popularity/covis/exposure dropout during training (aging-proof regularisation)
    if train and cfg.pop_dropout > 0.0 and cfg.pop_col_indices:
        dm = jax.random.bernoulli(next_k(), cfg.pop_dropout, dense_f32.shape[:2])  # [B, M]
        pop_mask = jnp.zeros((cfg.n_dense,), dtype=jnp.bool_).at[jnp.array(cfg.pop_col_indices)].set(True)
        dense_f32 = jnp.where(dm[:, :, None] & pop_mask[None, None, :], 0.0, dense_f32)

    dense_bf = dense_f32.astype(dtype)
    cand_unit = batch["candidate_unit"].astype(dtype)
    user_unit = batch["user_unit"].astype(dtype)
    hist_unit = batch["history_unit"].astype(dtype)

    # Candidate token
    cc_in = jnp.concatenate([cand_unit, cand_unit * user_unit[:, None, :]], axis=-1)
    token = (_lin(params["cand_content"], cc_in)
             + params["category"]["emb"][batch["candidate_category"]].astype(dtype)
             + _lin(params["dense_fc2"], jax.nn.gelu(_lin(params["dense_fc1"], dense_bf)))
             + batch["candidate_no_embedding"][:, :, None].astype(dtype) * params["cand_miss"].astype(dtype))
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

    if cfg.n_finetune_extras > 0 and "finetune_extras" in batch and batch["finetune_extras"] is not None:
        ft = batch["finetune_extras"].astype(dtype)
        token = token + _lin(params["ft_fc2"], jax.nn.gelu(_lin(params["ft_fc1"], ft)))

    # History encoding
    B, K, _ = hist_unit.shape
    user_tok = _lin(params["user_content"], user_unit)[:, None, :]
    h_tok = (_lin(params["hist_content"], hist_unit)
             + params["event_type"]["emb"][batch["history_event_type"]].astype(dtype)
             + params["event_source"]["emb"][batch["history_event_source"]].astype(dtype)
             + params["category"]["emb"][batch["history_category"]].astype(dtype)
             + params["recency"]["emb"][jnp.arange(K)][None, :, :].astype(dtype)
             + (~batch["history_has_embedding"])[:, :, None].astype(dtype) * params["hist_miss"].astype(dtype))
    h_tok = _ln(params["hist_norm"], h_tok)
    ctx_mask = jnp.concatenate([jnp.ones((B, 1), dtype=jnp.bool_), batch["history_mask"]], axis=1)

    if cfg.history_arch == "transformer":
        ctx = jnp.concatenate([user_tok, h_tok], axis=1)
        for i in range(cfg.n_history_layers):
            ctx = _tf_block(params["hist_blocks"][f"b{i}"], ctx, None, ctx_mask, None,
                            cfg.n_heads, cfg.dropout, cfg.use_swiglu, next_k(), train)
    elif cfg.history_arch == "bigru":
        h = h_tok * batch["history_mask"][:, :, None].astype(dtype)
        for i in range(max(1, cfg.n_history_layers)):
            gp = params["gru_layers"][f"g{i}"]
            fwd = _gru_dir(h, gp["wx_fwd"], gp["wh_fwd"], gp["b_fwd"], reverse=False)
            bwd = _gru_dir(h, gp["wx_bwd"], gp["wh_bwd"], gp["b_bwd"], reverse=True)
            h = (h + _drop(jnp.concatenate([fwd, bwd], axis=-1), cfg.dropout, next_k(), train))
            h = h * batch["history_mask"][:, :, None].astype(dtype)
        h = _ln(params["gru_norm"], h) * batch["history_mask"][:, :, None].astype(dtype)
        has_h = (batch["history_length"] > 0)[:, None, None].astype(dtype)
        u_en = user_tok + _drop(_lin(params["gru_user_proj"], _ln(params["gru_user_ln"], jnp.concatenate([user_tok, h[:, :1, :] * has_h], axis=-1))), cfg.dropout, next_k(), train)
        ctx = jnp.concatenate([u_en, h], axis=1)
    elif cfg.history_arch == "conv_mixer":
        h = h_tok * batch["history_mask"][:, :, None].astype(dtype)
        for i in range(max(1, cfg.n_history_layers)):
            cp = params["conv_blocks"][f"c{i}"]
            hn = _ln(cp["ln1"], h) * batch["history_mask"][:, :, None].astype(dtype)
            # Depthwise 1D convolutions (k=3, 7, 15) along sequence dim K
            c3 = jax.lax.conv_general_dilated(hn, cp["dw3"].astype(dtype), (1,), "SAME",
                                              dimension_numbers=("NWC", "WIO", "NWC"), feature_group_count=cfg.d_model)
            c7 = jax.lax.conv_general_dilated(hn, cp["dw7"].astype(dtype), (1,), "SAME",
                                              dimension_numbers=("NWC", "WIO", "NWC"), feature_group_count=cfg.d_model)
            c15 = jax.lax.conv_general_dilated(hn, cp["dw15"].astype(dtype), (1,), "SAME",
                                               dimension_numbers=("NWC", "WIO", "NWC"), feature_group_count=cfg.d_model)
            h = h + _drop(_lin(cp["proj"], jax.nn.gelu(jnp.concatenate([c3, c7, c15], axis=-1))), cfg.dropout, next_k(), train)
            hn2 = _ln(cp["ln2"], h)
            ff = _lin(cp["ffn_out"], jax.nn.silu(_lin(cp["ffn_gate"], hn2)) * _lin(cp["ffn_val"], hn2))
            h = (h + _drop(ff, cfg.dropout, next_k(), train)) * batch["history_mask"][:, :, None].astype(dtype)
        has_h = (batch["history_length"] > 0)[:, None, None].astype(dtype)
        u_en = user_tok + _drop(_lin(params["conv_user_proj"], _ln(params["conv_user_ln"], jnp.concatenate([user_tok, h[:, :1, :] * has_h], axis=-1))), cfg.dropout, next_k(), train)
        ctx = jnp.concatenate([u_en, h], axis=1)

    # TabR-style HistoryRetrieval
    token = token + _history_retrieval(
        params, cand_unit, hist_unit, batch["history_has_embedding"],
        batch["history_event_type"], batch["history_event_source"], cosine,
        batch["candidate_no_embedding"], cfg.retrieval_slots, cfg.dropout, next_k(), train,
    )

    # Cross-attention prior: [cos(cand, user), cos(cand, hist)]
    cos_u = jnp.einsum("bmd,bd->bm", cand_unit, user_unit, preferred_element_type=jnp.float32)
    prior = jnp.concatenate([cos_u[:, :, None], cosine], axis=-1)  # [B, M, 1+K]

    # Candidate-candidate pairwise attention bias [B, H, M, M]
    pair_bias = None
    if cfg.cand_pair_bias:
        ccos = jnp.einsum("bmd,bnd->bmn", cand_unit, cand_unit, preferred_element_type=jnp.float32)
        valid_p = (~batch["candidate_no_embedding"][:, :, None]) & (~batch["candidate_no_embedding"][:, None, :])
        ccos = jnp.where(valid_p, ccos, 0.0)
        ndup = (ccos > 0.90).astype(jnp.float32)
        scat = (batch["candidate_category"][:, :, None] == batch["candidate_category"][:, None, :]).astype(jnp.float32)
        cnum = batch["candidate_numeric"].astype(jnp.float32)
        df1 = jnp.clip(cnum[:, :, 0:1] - cnum[:, None, :, 0], -3.0, 3.0)
        df4 = jnp.clip(cnum[:, :, 3:4] - cnum[:, None, :, 3], -3.0, 3.0)
        df5 = jnp.clip(cnum[:, :, 4:5] - cnum[:, None, :, 4], -3.0, 3.0)
        p_in = jnp.stack([ccos, ndup, scat, df1, df4, df5], axis=-1).astype(dtype)
        pair_bias = _lin(params["pair_fc2"], jax.nn.gelu(_lin(params["pair_fc1"], p_in))).transpose(0, 3, 1, 2)

    for i in range(cfg.n_blocks):
        token = _tf_block(params["cross_blocks"][f"b{i}"], token, ctx, ctx_mask, prior,
                          cfg.n_heads, cfg.dropout, cfg.use_swiglu, next_k(), train)
        token = _tf_block(params["set_blocks"][f"b{i}"], token, None, batch["candidate_mask"], pair_bias,
                          cfg.n_heads, cfg.dropout, cfg.use_swiglu, next_k(), train)
    token = token + dom

    # Heads in TRUE float32 (HIGHEST precision on TPU MXU — zero bf16 score quantisation!)
    tok_f32 = token.astype(jnp.float32)
    wide = _lin(params["wide"], dense_f32, high_prec=True)[..., 0]
    score = _lin(params["head_fc2"], jax.nn.gelu(_lin(params["head_fc1"], _ln(params["head_ln"], tok_f32), high_prec=True)), high_prec=True)[..., 0] + wide
    pos_score = _lin(params["pos_fc2"], jax.nn.gelu(_lin(params["pos_fc1"], _ln(params["pos_ln"], tok_f32), high_prec=True)), high_prec=True)[..., 0]
    return score, pos_score
