"""The ranker: scores every candidate of a feed against the user's history and against the other candidates.

Tokens, all of width ``d``:

* user token: a linear map of the unit user embedding;
* history tokens: a linear map of the item's unit content embedding plus
  embeddings of event type, event source, category and recency index
  (0 = newest), encoded by one self-attention block over [user, history];
* candidate tokens: a linear map of [content embedding, content embedding x
  user embedding], plus the category embedding and an MLP of the dense block
  (``avito_ranker.model.dense``), plus a domain embedding, plus the retrieval
  summary of the candidate's nearest history items.

Each of the two main blocks lets the candidates attend to [user, history]
(with the content cosine as a per-head attention prior) and then to each other.
The candidates carry no position: val and test feeds are shown in random
order, so the model must not learn one.

The score is an MLP of the final token plus a linear function of the dense
block. A second head of the same shape learns the order in which the
production system showed the candidates; it is an auxiliary target in training
and is never used at inference.

The domain embedding has three rows. Train feeds are a mix of row 0
(production order) and row 1 (feeds that look randomly ordered), weighted by
the probability that the feed is an exploration feed. Val and test feeds are
all randomly ordered: a train-only model scores them with row 1, and the
fine-tune gives them row 2, which starts as a copy of row 1.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from avito_ranker.model.batch import Batch
from avito_ranker.model.blocks import (
    BiGRUHistoryEncoder,
    CandPairBias,
    ExamTower,
    HistoryRetrieval,
    TransformerBlock,
    full_precision,
    side_stream,
)
from avito_ranker.model.config import (
    EMBEDDING_DIM,
    MAX_HISTORY,
    N_CATEGORIES,
    N_COMPUTED_COLUMNS,
    N_EVENT_SOURCES,
    N_EVENT_TYPES,
    N_EXTRA_DENSE_V2,
    RankerConfig,
)
from avito_ranker.model.dense import dense_features

PRODUCTION_ORDER, RANDOM_ORDER, VALIDATION_DAYS = 0, 1, 2  # rows of the domain embedding


def _score_head(d: int) -> nn.Sequential:
    """An MLP from a token to one score."""
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


class BatchEnsembleHead(nn.Module):
    """OURS 27.11: TabM-style score head (idea: Gorishniy et al., "TabM", arXiv 2410.24210, ICLR 2025;
    reference code github.com/yandex-research/tabm, Apache-2.0 — re-implemented here, not copied).

    ``k`` implicit members share LayerNorm and the two linear layers; member i scales the input by r_i,
    the hidden layer by s_i and adds its own bias (BatchEnsemble rank-1 adapters). r_i start as random
    signs, so members differ from step 0. Returns ``[..., k]`` member scores.
    """

    def __init__(self, d: int, k: int):
        super().__init__()
        self.k = k
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d, bias=False)
        self.fc2 = nn.Linear(d, 1, bias=False)
        self.ens_r1 = nn.Parameter(torch.randint(0, 2, (k, d)).float() * 2 - 1)
        self.ens_s1 = nn.Parameter(torch.ones(k, d))
        self.ens_b1 = nn.Parameter(torch.zeros(k, d))
        self.ens_r2 = nn.Parameter(torch.randint(0, 2, (k, d)).float() * 2 - 1)
        self.ens_b2 = nn.Parameter(torch.zeros(k))

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)[..., None, :] * self.ens_r1                      # [..., k, d]
        h = F.gelu(self.fc1(x) * self.ens_s1 + self.ens_b1)
        return self.fc2(h * self.ens_r2).squeeze(-1) + self.ens_b2        # [..., k]


class Ranker(nn.Module):
    """Feed ranker built from a :class:`~avito_ranker.model.config.RankerConfig`.

    The order in which the layers are created below is the order in which they
    draw their initial weights. It is kept as in the trained members, so that a
    seed gives the same starting point.
    """

    def __init__(self, config: RankerConfig):
        super().__init__()
        self.config = config
        d, n_dense = config.d_model, config.n_dense
        block = dict(d=d, n_heads=config.n_heads, dropout=config.dropout, ffn_multiplier=config.ffn_multiplier,
                     use_swiglu=config.use_swiglu)

        # Standardisation of the dense block, measured once on train batches.
        self.register_buffer("dense_mean", torch.zeros(n_dense))
        self.register_buffer("dense_std", torch.ones(n_dense))

        self.category = nn.Embedding(N_CATEGORIES, d)  # shared by candidates and history events
        self.candidate_content = nn.Linear(2 * EMBEDDING_DIM, d)
        self.candidate_missing_vector = nn.Parameter(torch.zeros(d))  # added when the item has no content vector
        self.dense_mlp = nn.Sequential(nn.Linear(config.n_dense_mlp_in, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.candidate_norm = nn.LayerNorm(d)
        with side_stream(1):
            self.retrieval = HistoryRetrieval(d, config.retrieval_slots, config.dropout)
        self.inference_domain = RANDOM_ORDER
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)

        self.user_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_missing_vector = nn.Parameter(torch.zeros(d))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(MAX_HISTORY, d)
        self.history_norm = nn.LayerNorm(d)

        # Side streams 2, 4, .. belonged to a construction step whose draws were
        # discarded, so the gates of the attention blocks use 3, 5, 7, ..
        gate_streams = iter(range(3, 3 + 2 * (config.n_history_layers + 2 * config.n_blocks), 2))
        n_hist_tf = config.n_history_layers if config.history_arch == "transformer" else 0
        self.history_encoder = nn.ModuleList(
            TransformerBlock(**block, gate_stream=next(gate_streams)) for _ in range(n_hist_tf))
        self.cross_blocks = nn.ModuleList(
            TransformerBlock(**block, gate_stream=next(gate_streams), similarity_bias=True)
            for _ in range(config.n_blocks))
        self.set_blocks = nn.ModuleList(
            TransformerBlock(**block, gate_stream=next(gate_streams)) for _ in range(config.n_blocks))

        self.head = _score_head(d)
        self.position_head = _score_head(d)
        self.wide = nn.Linear(n_dense, 1)

        self.finetune_mlp = None
        if config.n_finetune_extras:
            # The last layer starts at zero: when the fine-tune begins, the
            # model with the branch scores exactly like the model without it.
            self.finetune_mlp = nn.Sequential(nn.Linear(config.n_finetune_extras, 2 * d), nn.GELU(),
                                              nn.Linear(2 * d, d))
            nn.init.zeros_(self.finetune_mlp[2].weight)
            nn.init.zeros_(self.finetune_mlp[2].bias)

        # OURS 27.11 variants, created last so that default members draw the same initial weights.
        self.last_member_scores = None
        if config.dense_pca:
            n_out = n_dense if config.dense_pca < 0 else config.dense_pca
            self.register_buffer("pca_mean", torch.zeros(n_dense))
            self.register_buffer("pca_rotation", torch.eye(n_dense)[:, :n_out].contiguous())
        if config.dense_periodic:
            n_base = n_dense if config.dense_pca <= 0 else config.dense_pca
            self.dense_frequency = nn.Parameter(torch.randn(n_base, config.dense_periodic) * 0.3)
        if config.dense_ple:  # OURS 03.12: bin edges are fitted on train batches (training.variants.fit_ple)
            n_base = n_dense if config.dense_pca <= 0 else config.dense_pca
            edges = torch.linspace(-3, 3, config.dense_ple + 1).repeat(n_base, 1)
            self.register_buffer("ple_left", edges[:, :-1].contiguous())
            self.register_buffer("ple_width", (edges[:, 1:] - edges[:, :-1]).contiguous())
        if config.head_ensemble:
            self.head = BatchEnsembleHead(d, config.head_ensemble)
        # OURS 07.12 v2 modules (created last so default members keep exact RNG stream and checkpoint keys)
        self.gru_encoder = None
        if config.history_arch in ("bigru", "conv_gru"):
            self.gru_encoder = BiGRUHistoryEncoder(d, n_layers=max(1, config.n_history_layers),
                                                   dropout=config.dropout, use_conv=(config.history_arch == "conv_gru"))
        self.cand_pair_bias = CandPairBias(config.n_heads) if config.cand_pair_bias else None
        self.exam_tower = ExamTower() if config.pal_exam else None
        # Identify dense column indices corresponding to popularity/covis/exposure view inputs for pop_dropout
        self._pop_cols: list[int] = []
        if config.pop_dropout > 0:
            base_off = N_COMPUTED_COLUMNS + (N_EXTRA_DENSE_V2 if config.extra_dense_v2 else 0)
            pop_prefixes = ("it_hist_", "seq_cv_", "xp_imp_")
            raw_cols = [c for c in config.view.columns if c.keep_raw]
            ranked_cols = [c for c in config.view.columns if c.rank_and_z]
            for idx, col in enumerate(raw_cols):
                if col.file.startswith(pop_prefixes):
                    self._pop_cols.append(base_off + idx)
            r_off = base_off + len(raw_cols)
            for idx, col in enumerate(ranked_cols):
                if col.file.startswith(pop_prefixes):
                    self._pop_cols.extend([r_off + 2 * idx, r_off + 2 * idx + 1])

    def set_dense_scaling(self, mean: Tensor, std: Tensor) -> None:
        """Store the mean and standard deviation used to standardise the dense block."""
        self.dense_mean.copy_(mean)
        self.dense_std.copy_(std.clamp_min(1e-3))

    def use_validation_domain(self) -> None:
        """Prepare the domain embedding for the fine-tune on the validation days.

        Row 2 becomes a copy of the random-order row and is used from now on
        for every batch that carries no domain mix, that is for val and test.
        """
        with torch.no_grad():
            self.domain.weight[VALIDATION_DAYS] = self.domain.weight[RANDOM_ORDER]
        self.inference_domain = VALIDATION_DAYS

    def dense_features(self, batch: Batch) -> Tensor:
        """The raw dense block of a batch for this model's view."""
        return dense_features(batch, self.config.view, extra_v2=self.config.extra_dense_v2)

    def exam_scores(self, batch: Batch) -> Tensor:
        """OURS 07.12: additive position & exit-on-click bias logit [B, M] during training (PAL)."""
        assert self.exam_tower is not None and batch.position is not None
        return self.exam_tower(batch.position, batch.feed_size, batch.candidate_mask)

    def _dense_mlp_input(self, dense: Tensor) -> Tensor:
        """OURS 27.11: the standardised dense block, optionally PCA-whitened and/or with periodic features."""
        if self.config.dense_pca:
            dense = ((dense.float() - self.pca_mean) @ self.pca_rotation).clamp(-6, 6).to(dense.dtype)
        parts = []
        if self.config.dense_ple:  # OURS 03.12: bin t of column j = clamp((x - left_jt) / width_jt, 0, 1)
            parts.append(((dense.float()[..., None] - self.ple_left) / self.ple_width).clamp(0, 1).flatten(-2))
        if self.config.dense_periodic:
            angle = 2 * math.pi * dense.float()[..., None] * self.dense_frequency
            parts += [torch.sin(angle).flatten(-2), torch.cos(angle).flatten(-2)]
        if parts:
            dense = torch.cat([dense.float()] + parts, -1).to(dense.dtype)
        return dense

    def _domain_vector(self, batch: Batch) -> Tensor:
        """Each feed's mix of the domain rows ``[B, 1, d]``; without a mix, the inference domain."""
        mix = batch.domain_mix
        if mix is None:
            n_feeds = batch.candidate_mask.shape[0]
            mix = F.one_hot(torch.full((n_feeds,), self.inference_domain, device=batch.device), 3).float()
        return (mix.float() @ self.domain.weight)[:, None, :]

    def _context(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Encoded [user, history] tokens ``[B, 1 + K, d]`` and their mask."""
        history = batch.history_unit
        n_feeds, n_events = history.shape[:2]
        user = self.user_content(batch.user_unit)[:, None, :]
        tokens = self.history_content(history) + self.event_type(batch.history_event_type) \
            + self.event_source(batch.history_event_source) + self.category(batch.history_category) \
            + self.recency(torch.arange(n_events, device=history.device))[None] \
            + (~batch.history_has_embedding)[..., None].float() * self.history_missing_vector
        tokens = self.history_norm(tokens)
        mask = torch.cat([torch.ones(n_feeds, 1, dtype=torch.bool, device=history.device), batch.history_mask], 1)
        if self.gru_encoder is not None:
            context = self.gru_encoder(user, tokens, batch.history_length, batch.history_mask)
            return context, mask
        context = torch.cat([user, tokens], 1)
        for block in self.history_encoder:
            context = block(context, mask)
        return context, mask

    def forward(self, batch: Batch, dense: Tensor | None = None,
                with_position_scores: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Score the candidates of a batch.

        ``dense`` is the raw dense block. The trainer computes it in float32
        before it enters mixed precision and passes it in; when it is omitted
        the block is computed here, under whatever precision is active.

        Returns float32 scores ``[B, M]`` (higher is better; padded slots hold
        meaningless values). With ``with_position_scores`` it returns the pair
        (scores, scores of the production-position head).
        """
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6, 6)
        if self.training and self.config.pop_dropout > 0 and self._pop_cols:
            drop_m = (torch.rand(dense.shape[:2], device=dense.device) < self.config.pop_dropout)
            dense = dense.clone()
            dense[..., self._pop_cols] = dense[..., self._pop_cols].masked_fill(drop_m[..., None], 0.0)
        candidate, user = batch.candidate_unit, batch.user_unit

        token = self.candidate_content(torch.cat([candidate, candidate * user[:, None, :]], -1))
        token = token + self.category(batch.candidate_category) + self.dense_mlp(self._dense_mlp_input(dense)) \
            + batch.candidate_no_embedding[..., None].float() * self.candidate_missing_vector
        token = self.candidate_norm(token)
        domain = self._domain_vector(batch)
        token = token + domain
        if self.finetune_mlp is not None:
            if batch.finetune_extras is None:
                raise ValueError("this model has a fine-tune branch; attach the extras to the split "
                                 "(SplitTensors.attach_finetune_extras)")
            token = token + self.finetune_mlp(batch.finetune_extras)

        context, context_mask = self._context(batch)

        cosine = torch.einsum("bmd,bkd->bmk", candidate, batch.history_unit) * batch.history_has_embedding[:, None, :]
        token = token + self.retrieval(candidate, batch.history_unit, batch.history_has_embedding,
                                       batch.history_event_type, batch.history_event_source, cosine,
                                       batch.candidate_no_embedding)
        # Attention prior of the cross blocks: cosine to the user (key 0) and to each history item.
        prior = torch.cat([torch.einsum("bmd,bd->bm", candidate, user)[..., None], cosine], -1)
        pair_bias = (self.cand_pair_bias(candidate, batch.candidate_category, batch.candidate_numeric,
                                         batch.candidate_no_embedding)
                     if self.cand_pair_bias is not None else None)
        for cross, among_candidates in zip(self.cross_blocks, self.set_blocks):
            token = cross(token, context_mask, context, prior)
            token = among_candidates(token, batch.candidate_mask, bias=pair_bias)
        token = token + domain

        # The heads run in float32. In bfloat16 the scores are quantised, equal
        # scores appear inside a feed, and the metric orders ties pessimistically.
        # Moving the heads to float32 took an early model from 0.3705 to 0.3736
        # validation NDCG.
        with full_precision(token):
            wide = self.wide(dense.float()).squeeze(-1)
            if self.config.head_ensemble:
                members = self.head(token.float()) + wide[..., None]
                self.last_member_scores = members.float() if self.training else None
                score = members.mean(-1)
            else:
                score = self.head(token.float()).squeeze(-1) + wide
        if with_position_scores:
            return score.float(), self.position_head(token).squeeze(-1).float()
        return score.float()
