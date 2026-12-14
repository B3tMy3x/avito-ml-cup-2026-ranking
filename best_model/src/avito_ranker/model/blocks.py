"""Building blocks of the ranker: gated attention, the transformer block, history retrieval."""
from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from avito_ranker.model.config import EMBEDDING_DIM, N_EVENT_SOURCES, N_EVENT_TYPES


@contextlib.contextmanager
def side_stream(index: int) -> Iterator[None]:
    """Initialise a block from its own random stream and leave the main stream untouched.

    The retrieval block and the attention gates joined the model after its
    first version. So that a given seed still gave every older parameter the
    same initial value, with or without the new block, each of them draws its
    weights from a stream seeded with ``seed + 7919 + 1009 * index``. The final
    members were trained this way, and a seeded run reproduces their initial
    weights only if the streams stay as they were.

    ``torch.manual_seed`` also reseeds the GPU generators, and the fork restores
    only the CPU one. After a ranker is built, the GPU stream therefore starts
    from the seed of the last side stream; the dropout masks of a seeded
    training run depend on that.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(torch.initial_seed() + 7919 + 1009 * index)
        yield


def full_precision(tensor: Tensor) -> torch.autocast:
    """Context that switches mixed precision off for the device of ``tensor``."""
    return torch.autocast(tensor.device.type, enabled=False)


@contextlib.contextmanager
def tf32_matmul(enabled: bool, cudnn: bool | None = None) -> Iterator[None]:
    """Set whether float32 matrix products on the GPU may use TF32, and restore the setting afterwards.

    ``cudnn``, when given, sets cuDNN's TF32 flag the same way (the trajectory
    encoder's runs set both).
    """
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    if cudnn is not None:
        torch.backends.cudnn.allow_tf32 = cudnn
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _split_linear(fused: nn.Linear, start: int, stop: int) -> nn.Linear:
    """A linear layer made of rows ``start:stop`` of ``fused``; building it draws no random numbers."""
    part = nn.utils.skip_init(nn.Linear, fused.in_features, stop - start)
    with torch.no_grad():
        part.weight.copy_(fused.weight[start:stop])
        part.bias.copy_(fused.bias[start:stop])
    return part


class GatedAttention(nn.Module):
    """Multi-head attention whose output passes through a learned gate.

    Each head's output is multiplied elementwise by ``sigmoid(W x + b)`` of the
    query token, so a token can damp what it receives.

    With ``similarity_bias`` the block also accepts a prior per (query, key)
    pair, here the cosine between a candidate and a history item, which every
    head adds to its attention logits with its own learned scale. The scales
    start evenly spaced from 0 to 8, so the first head begins as plain
    attention and the last one close to a nearest-neighbour lookup in the
    content space.
    """

    def __init__(self, d: int, n_heads: int, dropout: float, gate_stream: int, similarity_bias: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.query = nn.Linear(d, d)
        # Keys and values are separate matrices because the optimiser
        # orthogonalises each hidden matrix on its own. Their initial values are
        # the two halves of one (2d x d) draw, as in the trained members.
        fused = nn.Linear(d, 2 * d)
        self.key = _split_linear(fused, 0, d)
        self.value = _split_linear(fused, d, 2 * d)
        self.output = nn.Linear(d, d)
        with side_stream(gate_stream):
            self.gate = nn.Linear(d, d)
        if similarity_bias:
            self.similarity_scale = nn.Parameter(torch.linspace(0.0, 8.0, n_heads))

    def forward(self, x: Tensor, context: Tensor, context_mask: Tensor, bias: Tensor | None = None) -> Tensor:
        """Attend from ``x`` [B, N, D] to ``context`` [B, K, D].

        ``context_mask`` [B, K] is True on real keys. ``bias`` [B, N, K] is the
        prior added to the logits; it is used only by blocks built with
        ``similarity_bias``.
        """
        B, N, D = x.shape
        K = context.shape[1]
        h = self.n_heads
        q = self.query(x).view(B, N, h, D // h).transpose(1, 2)
        k = self.key(context).view(B, K, h, D // h).transpose(1, 2)
        v = self.value(context).view(B, K, h, D // h).transpose(1, 2)
        if bias is not None and bias.ndim == 4:
            attention_mask = bias.masked_fill(~context_mask[:, None, None, :], float("-inf")).to(q.dtype)
        elif bias is not None and hasattr(self, "similarity_scale"):
            attention_mask = bias[:, None] * self.similarity_scale[None, :, None, None]
            attention_mask = attention_mask.masked_fill(~context_mask[:, None, None, :], float("-inf")).to(q.dtype)
        else:
            attention_mask = context_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        out = out * torch.sigmoid(self.gate(x)).view(B, N, h, D // h).transpose(1, 2)
        return self.output(out.transpose(1, 2).reshape(B, N, D))


class SwiGLU(nn.Module):
    """OURS 07.12: SwiGLU FFN block (Shazeer 2020), pairs cleanly with Muon."""

    def __init__(self, d: int, hidden: int, dropout: float):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden)
        self.w_val = nn.Linear(d, hidden)
        self.dropout = nn.Dropout(dropout)
        self.w_out = nn.Linear(hidden, d)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_out(self.dropout(F.silu(self.w_gate(x)) * self.w_val(x)))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention, then a feed-forward layer, each with a residual.

    Called without ``context`` it is self-attention over ``x``; with ``context``
    it attends from ``x`` to that other sequence. ``norm_context`` is read only
    in the second case. The self-attention blocks carry it unused (2 d numbers
    each), which keeps the parameter count and the checkpoint layout of the
    trained members.
    """

    def __init__(self, d: int, n_heads: int, dropout: float, ffn_multiplier: int, gate_stream: int,
                 similarity_bias: bool = False, use_swiglu: bool = False):
        super().__init__()
        self.norm_query = nn.LayerNorm(d)
        self.norm_context = nn.LayerNorm(d)
        self.attention = GatedAttention(d, n_heads, dropout, gate_stream, similarity_bias)
        self.norm_ffn = nn.LayerNorm(d)
        if use_swiglu:
            self.ffn = SwiGLU(d, ffn_multiplier * d, dropout)
        else:
            self.ffn = nn.Sequential(nn.Linear(d, ffn_multiplier * d), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(ffn_multiplier * d, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, context_mask: Tensor, context: Tensor | None = None,
                bias: Tensor | None = None) -> Tensor:
        query = self.norm_query(x)
        keys = query if context is None else self.norm_context(context)
        x = x + self.dropout(self.attention(query, keys, context_mask, bias))
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class HistoryRetrieval(nn.Module):
    """For each candidate, look up its most similar history items and summarise how they relate to it.

    Attention sees the history through 192-d tokens. This block gives the
    candidate a direct view of its nearest neighbours in the user's history
    (in the style of TabR):

    1. Take the ``n_slots`` history items with the highest cosine to the candidate.
    2. Project the candidate and those items to 64-d keys with one matrix.
    3. Weight each neighbour by a softmax over ``-|key distance|^2 + a * cosine
       + bias[event type]``. A learned "sink" logit competes in the softmax
       and carries no value, so a candidate with no relevant neighbour can
       retrieve nothing.
    4. A neighbour's value is its event type, event source and recency bucket
       plus an MLP of the key difference.
    5. The weighted sum of values goes through an output layer that starts at
       zero, so at initialisation the block changes nothing.
    """

    KEY_DIM = 64
    N_RECENCY_BUCKETS = 9

    def __init__(self, d: int, n_slots: int, dropout: float):
        super().__init__()
        self.n_slots = n_slots
        self.key = nn.Linear(EMBEDDING_DIM, self.KEY_DIM, bias=False)
        self.similarity_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(N_EVENT_TYPES + 1, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(self.N_RECENCY_BUCKETS, d)
        self.difference_in = nn.Linear(self.KEY_DIM, 128)
        self.difference_out = nn.Linear(128, d, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.value_norm = nn.LayerNorm(d)
        self.output = nn.Linear(d, d)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, candidate: Tensor, history: Tensor, history_has_embedding: Tensor, event_type: Tensor,
                event_source: Tensor, cosine: Tensor, candidate_no_embedding: Tensor) -> Tensor:
        """Return the retrieval summary ``[B, M, d]`` that is added to the candidate token.

        ``candidate`` [B, M, 128] and ``history`` [B, K, 128] are unit content
        embeddings and ``cosine`` [B, M, K] their cosine matrix.
        """
        B, M, _ = candidate.shape
        K = history.shape[1]
        n_slots = min(self.n_slots, K)
        top, slot = cosine.float().masked_fill(~history_has_embedding[:, None, :], -2.0).topk(n_slots, -1)
        valid = (top > -1.5) & ~candidate_no_embedding[..., None]

        candidate_key = self.key(candidate)
        history_key = self.key(history)
        flat = (slot + (torch.arange(B, device=candidate.device) * K)[:, None, None]).reshape(-1)
        neighbour_key = history_key.reshape(B * K, -1)[flat].view(B, M, n_slots, -1)
        difference = candidate_key[:, :, None, :] - neighbour_key
        neighbour_type = event_type.reshape(-1)[flat].view(B, M, n_slots)
        neighbour_source = event_source.reshape(-1)[flat].view(B, M, n_slots)
        # Recency bucket of the neighbour: floor(log2(1 + position)), position 0 = newest event.
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.N_RECENCY_BUCKETS - 1)

        with full_precision(candidate):
            logit = -(difference.float() ** 2).sum(-1) + self.similarity_scale * top \
                + self.type_bias(neighbour_type).squeeze(-1)
            logit = logit.masked_fill(~valid, float("-inf"))
            logit = torch.cat([self.sink.expand(B, M, 1), logit], -1)
            weight = torch.softmax(logit, -1)

        value = self.event_type(neighbour_type) + self.event_source(neighbour_source) + self.recency(bucket) \
            + self.difference_out(self.dropout(F.relu(self.difference_in(difference))))
        value = self.value_norm(value)
        summary = (weight[..., 1:, None].to(value.dtype) * value).sum(2)
        return self.output(summary)


class CandPairBias(nn.Module):
    """OURS 07.12: learned per-head pairwise attention bias [B, H, M, M] among candidates in a feed.

    Gives set_blocks direct visibility into near-duplicates (high cosine), same-category rivals,
    and relative f1/f4/f5 dominance. Zero-initialised output layer so it starts neutral.
    """

    def __init__(self, n_heads: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, n_heads))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, cand_unit: Tensor, cand_cat: Tensor, cand_num: Tensor, cand_no_emb: Tensor) -> Tensor:
        cos = torch.einsum("bmd,bnd->bmn", cand_unit, cand_unit)
        valid_pair = (~cand_no_emb[:, :, None]) & (~cand_no_emb[:, None, :])
        cos = torch.where(valid_pair, cos, torch.zeros_like(cos))
        near_dup = (cos > 0.90).to(cos.dtype)
        same_cat = (cand_cat[:, :, None] == cand_cat[:, None, :]).to(cos.dtype)
        df1 = (cand_num[:, :, 0:1] - cand_num[:, None, :, 0]).clamp(-3.0, 3.0)
        df4 = (cand_num[:, :, 3:4] - cand_num[:, None, :, 3]).clamp(-3.0, 3.0)
        df5 = (cand_num[:, :, 4:5] - cand_num[:, None, :, 4]).clamp(-3.0, 3.0)
        feats = torch.stack([cos, near_dup, same_cat, df1, df4, df5], dim=-1)  # [B, M, M, 6]
        return self.net(feats).permute(0, 3, 1, 2).contiguous()  # [B, H, M, M]


class ExamTower(nn.Module):
    """OURS 07.12: Position-Aware Examination & Exit-on-Click additive bias tower (PAL / DLA style).

    Used ONLY in training on production-ordered feeds (gated by ``1 - p_random``), never at inference.
    Models BOTH top-slot position bias (pos=0: 9.2% CTR) AND last-slot exit-on-click bias (pos=M-1: 26-29% CTR).
    """

    MAX_POS = 300

    def __init__(self, emb_dim: int = 32, hidden: int = 64):
        super().__init__()
        self.pos_emb = nn.Embedding(self.MAX_POS + 1, emb_dim)
        self.end_emb = nn.Embedding(self.MAX_POS + 1, emb_dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.end_emb.weight, std=0.02)
        self.mlp = nn.Sequential(nn.Linear(2 * emb_dim + 6, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, position: Tensor, feed_size: Tensor, mask: Tensor) -> Tensor:
        with full_precision(position):
            pos = position.clamp(0, self.MAX_POS).long()
            m = feed_size[:, None].clamp_min(1).long()
            dist_end = (m - 1 - pos).clamp(0, self.MAX_POS)
            pos_f = pos.float()
            end_f = dist_end.float()
            m_f = m.float().expand_as(pos_f)
            cont = torch.stack([
                pos_f / m_f,
                torch.log1p(pos_f),
                torch.log1p(end_f),
                (pos == 0).float(),
                (dist_end == 0).float(),
                torch.log(m_f),
            ], dim=-1)
            x = torch.cat([self.pos_emb(pos), self.end_emb(dist_end), cont], dim=-1)
            out = self.mlp(x).squeeze(-1)
            return out.masked_fill(~mask, 0.0)


class BiGRUHistoryEncoder(nn.Module):
    """OURS 07.12: Bidirectional GRU (optionally with multi-scale Conv1d front-end) history encoder.

    Different sequential inductive bias from self-attention (Bi-GRU outperforms Transformer solo).
    Input: user [B, 1, d], history tokens [B, K, d], history_length [B], history_mask [B, K].
    Output: encoded context [B, 1 + K, d].
    """

    def __init__(self, d: int, n_layers: int = 2, dropout: float = 0.1, use_conv: bool = False):
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.conv3 = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
            self.conv7 = nn.Conv1d(d, d, kernel_size=7, padding=3, groups=d)
            self.conv_proj = nn.Linear(2 * d, d)
            self.conv_norm = nn.LayerNorm(d)
        self.gru = nn.GRU(d, d // 2, num_layers=max(1, n_layers), batch_first=True,
                          bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.out_norm = nn.LayerNorm(d)
        self.user_proj = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, user: Tensor, tokens: Tensor, history_length: Tensor, history_mask: Tensor) -> Tensor:
        B, K, D = tokens.shape
        x = tokens
        if self.use_conv:
            xt = (x * history_mask[..., None].to(x.dtype)).transpose(1, 2)
            c = torch.cat([self.conv3(xt), self.conv7(xt)], dim=1).transpose(1, 2)
            x = self.conv_norm(x + self.dropout(self.conv_proj(F.gelu(c))))
        # Pack non-empty histories on CPU/CUDA; on XLA/TPU use static un-packed GRU with zero-masked padding.
        if x.device.type == "xla":
            gru_out, _ = self.gru(x * history_mask[..., None].to(x.dtype))
        else:
            lengths = history_length.clamp(1, K).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            out_packed, _ = self.gru(packed)
            gru_out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=K)
        h = self.out_norm(x + self.dropout(gru_out))
        h = h * history_mask[..., None].to(h.dtype)
        # Enrich user token with pooled GRU state (newest event h[:, 0] when non-empty)
        has_h = (history_length > 0)[:, None, None].to(h.dtype)
        user_enriched = user + self.dropout(self.user_proj(torch.cat([user, h[:, :1, :] * has_h], dim=-1)))
        return torch.cat([user_enriched, h], dim=1)
