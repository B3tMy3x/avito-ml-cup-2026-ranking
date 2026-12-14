"""Model hyper-parameters and the recipe files that hold them."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from avito_ranker.data.flatten import MAX_HISTORY, N_CATEGORIES, N_EVENT_SOURCES, N_EVENT_TYPES
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir

# Sizes fixed by the data (defined in avito_ranker.data.flatten).
EMBEDDING_DIM = 128    # content embeddings of items and of the user
__all__ = ["EMBEDDING_DIM", "MAX_HISTORY", "N_CATEGORIES", "N_COMPUTED_COLUMNS", "N_EVENT_SOURCES", "N_EVENT_TYPES",
           "RankerConfig", "load_recipe"]

# Columns of the dense block that the model computes from the raw feed
# (avito_ranker.model.dense lists them).
N_COMPUTED_COLUMNS = 63
N_EXTRA_DENSE_V2 = 24


@dataclass(frozen=True)
class RankerConfig:
    """Everything needed to build a :class:`~avito_ranker.model.Ranker`.

    ``view`` lists the pre-computed inputs. ``n_finetune_extras`` is 0 while a
    member trains on the train split and 42 during the fine-tune on the
    validation days, where it adds a branch for inputs that exist only for val
    and test rows.
    """

    view: InputView
    d_model: int = 192
    n_heads: int = 4
    n_history_layers: int = 1
    n_blocks: int = 2
    ffn_multiplier: int = 2
    dropout: float = 0.1
    retrieval_slots: int = 16
    n_finetune_extras: int = 0
    # OURS 27.11 variants (0 = off; off values are not written to checkpoints, so old members load unchanged):
    head_ensemble: int = 0    # TabM-style BatchEnsemble score head with this many implicit members
    dense_periodic: int = 0   # PLR-lite: this many periodic frequencies per dense column into the dense MLP
    dense_pca: int = 0        # dense MLP reads PCA-whitened dense block: -1 = full rotation, k > 0 = top-k components
    dense_ple: int = 0        # OURS 03.12: PLE (piecewise-linear encoding, Gorishniy et al. 2022): this many quantile bins per dense column into the dense MLP
    # OURS 07.12 v2 upgrades (default off so all existing checkpoints load unchanged):
    extra_dense_v2: bool = False      # +24 GPU-native dense features: return_intent, same-type/source, within-cat ranks
    pal_exam: bool = False            # PAL + exit-on-click additive examination tower during training (dropped at inference)
    cand_pair_bias: bool = False      # learned pairwise candidate-candidate attention bias in set_blocks
    history_arch: str = "transformer" # "transformer" | "bigru" | "conv_gru"
    use_swiglu: bool = False          # SwiGLU FFN in TransformerBlock
    pop_dropout: float = 0.0          # per-candidate dropout of popularity/covis/exposure view inputs during training

    @property
    def n_dense_mlp_in(self) -> int:
        """Width of the dense MLP input after the optional PCA and periodic transforms."""
        base = self.n_dense if self.dense_pca <= 0 else self.dense_pca
        return base * (1 + 2 * self.dense_periodic + self.dense_ple)

    @property
    def n_dense(self) -> int:
        """Width of the dense block: 104 for the full view, 93 for the popularity-light view."""
        return N_COMPUTED_COLUMNS + (N_EXTRA_DENSE_V2 if self.extra_dense_v2 else 0) + self.view.n_dense_columns

    def with_finetune_extras(self, n_extras: int) -> RankerConfig:
        """The same model with the fine-tune branch for ``n_extras`` inputs."""
        return replace(self, n_finetune_extras=n_extras)

    @classmethod
    def from_dict(cls, table: dict) -> RankerConfig:
        """Build a config from the ``model`` and ``view`` tables of a recipe or a checkpoint."""
        return cls(view=InputView.from_rows(table["view"]["inputs"]), **table["model"])

    def to_dict(self) -> dict:
        """The config as plain dictionaries, in the layout of a recipe file."""
        model = {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_history_layers": self.n_history_layers,
            "n_blocks": self.n_blocks,
            "ffn_multiplier": self.ffn_multiplier,
            "dropout": self.dropout,
            "retrieval_slots": self.retrieval_slots,
            "n_finetune_extras": self.n_finetune_extras,
        }
        for key in ("head_ensemble", "dense_periodic", "dense_pca", "dense_ple",
                    "extra_dense_v2", "pal_exam", "cand_pair_bias", "use_swiglu", "pop_dropout"):
            if getattr(self, key):
                model[key] = getattr(self, key)
        if self.history_arch != "transformer":
            model["history_arch"] = self.history_arch
        return {"model": model, "view": {"inputs": self.view.to_rows()}}


def load_recipe(recipe: str | Path) -> RankerConfig:
    """Read a model recipe.

    ``recipe`` is a path to a TOML file or the short name of one of the stored
    recipes: ``"full"`` reads ``configs/recipes/model_full.toml``.
    """
    file = Path(recipe)
    if file.suffix != ".toml":
        file = recipe_dir() / f"model_{recipe}.toml"
    with file.open("rb") as handle:
        return RankerConfig.from_dict(tomllib.load(handle))
