"""Pure-JAX Muon + AdamW hybrid optimiser with WSD (warmup-stable-1-sqrt cooldown) schedule.

Muon applies 5-step Newton-Schulz orthogonalisation in bfloat16 to 2D hidden weight matrices
(matching PyTorch Muon with adjust_lr_fn='match_rms_adamw'), while AdamW updates embeddings,
biases, norms, 1-output heads, and GRU/Conv weights.
"""
from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import optax

FINAL_LR_FRACTION = 0.03


def wsd_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, cooldown_fraction: float) -> float:
    cooldown_start = int(round((1.0 - cooldown_fraction) * total_steps))
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    if step < cooldown_start:
        return peak_lr
    progress = (step - cooldown_start) / max(1, total_steps - cooldown_start)
    return peak_lr * (FINAL_LR_FRACTION + (1.0 - FINAL_LR_FRACTION) * (1.0 - math.sqrt(min(1.0, max(0.0, progress)))))


def wsd_schedule(total_steps: int, peak_lr: float, warmup_steps: int, cooldown_fraction: float):
    cooldown_start = int(round((1.0 - cooldown_fraction) * total_steps))
    cool_len = max(1, total_steps - cooldown_start)

    def fn(step):
        s = step.astype(jnp.float32)
        warm = peak_lr * (s + 1.0) / max(1.0, float(warmup_steps))
        prog = jnp.clip((s - cooldown_start) / float(cool_len), 0.0, 1.0)
        cool = peak_lr * (FINAL_LR_FRACTION + (1.0 - FINAL_LR_FRACTION) * (1.0 - jnp.sqrt(prog)))
        return jnp.where(s < warmup_steps, warm, jnp.where(s < cooldown_start, peak_lr, cool))

    return fn


def newton_schulz5(g: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """5-step Newton-Schulz orthogonalisation (fast TPU MXU matmuls with FP32 norm/add accumulation)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(jnp.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / jnp.maximum(jnp.linalg.norm(x), eps)
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    if transposed:
        x = x.T
    return x


def _scale_by_muon(momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5, eps: float = 1e-7) -> optax.GradientTransformation:
    """Exact match to PyTorch torch.optim._muon._single_tensor_muon with adjust_lr_fn='match_rms_adamw'."""
    def init_fn(params):
        return jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)

    def update_fn(updates, state, params=None):
        def _upd(g, m):
            # PyTorch: buf.lerp_(grad, 1 - momentum)
            m_new = momentum * m + (1.0 - momentum) * g
            # PyTorch: update = grad.lerp(buf, momentum) when nesterov=True else buf
            g_eff = (1.0 - momentum) * g + momentum * m_new if nesterov else m_new
            ortho = newton_schulz5(g_eff, steps=ns_steps, eps=eps)
            # match_rms_adamw scaling: 0.2 * sqrt(max(A, B))
            scale = 0.2 * math.sqrt(max(g.shape[0], g.shape[1]))
            return ortho * scale, m_new

        leaves_u, treedef = jax.tree_util.tree_flatten(updates)
        leaves_m = jax.tree_util.tree_leaves(state)
        out_u, out_m = [], []
        for u, m in zip(leaves_u, leaves_m):
            ou, om = _upd(u, m)
            out_u.append(ou)
            out_m.append(om)
        return treedef.unflatten(out_u), treedef.unflatten(out_m)

    return optax.GradientTransformation(init_fn, update_fn)


PRETRAIN_KEYS = {
    "hist_blocks", "hist_content", "hist_miss", "hist_norm", "out_ln",
    "pred_fc1", "pred_fc2", "pred2_fc", "key_emb", "key_ln", "key_fc",
}


def label_params(params: dict[str, Any], use_pretrain_mult: bool = False) -> dict[str, Any]:
    """Label each leaf as 'muon', 'adamw_decay', or 'adamw_nodecay' (optional 'pt_' prefix for pretrained modules)."""
    def _rec(tree, path=""):
        if isinstance(tree, dict):
            return {k: _rec(v, f"{path}.{k}" if path else k) for k, v in tree.items()}
        top = path.split(".")[0]
        pref = "pt_" if (use_pretrain_mult and top in PRETRAIN_KEYS) else ""
        if tree.ndim == 2 and min(tree.shape) > 1 and ("emb" not in path) and ("gru" not in path) and ("conv" not in path) and ("w_kernel" in path or path.endswith(".w")):
            return f"{pref}muon"
        if tree.ndim >= 2 and (not path.endswith(".b")) and ("norm" not in path):
            return f"{pref}adamw_decay"
        return f"{pref}adamw_nodecay"

    return _rec(params)


def build_optimizer(
    params: dict[str, Any],
    total_steps: int,
    peak_lr: float = 1.5e-3,
    weight_decay: float = 0.02,
    warmup_steps: int = 800,
    cooldown_fraction: float = 0.2,
    grad_clip: float = 1.0,
    pretrain_lr_mult: float = 1.0,
) -> optax.GradientTransformation:
    sched = wsd_schedule(total_steps, peak_lr, warmup_steps, cooldown_fraction)
    use_pt = pretrain_lr_mult < 0.999
    labels = label_params(params, use_pretrain_mult=use_pt)

    def _make_group(lr_mult: float):
        s_fn = (lambda s: sched(s) * lr_mult) if lr_mult < 0.999 else sched
        return (
            optax.chain(
                _scale_by_muon(momentum=0.95, nesterov=True, ns_steps=5),
                optax.add_decayed_weights(weight_decay),
                optax.scale_by_schedule(lambda s, f=s_fn: -f(s)),
            ),
            optax.adamw(learning_rate=s_fn, b1=0.9, b2=0.98, weight_decay=weight_decay),
            optax.adamw(learning_rate=s_fn, b1=0.9, b2=0.98, weight_decay=0.0),
        )

    m_tx, ad_tx, an_tx = _make_group(1.0)
    tx_map = {"muon": m_tx, "adamw_decay": ad_tx, "adamw_nodecay": an_tx}
    if use_pt:
        pm_tx, pad_tx, pan_tx = _make_group(pretrain_lr_mult)
        tx_map.update({"pt_muon": pm_tx, "pt_adamw_decay": pad_tx, "pt_adamw_nodecay": pan_tx})

    return optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.multi_transform(tx_map, labels),
    )
