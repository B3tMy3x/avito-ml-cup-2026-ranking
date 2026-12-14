"""Portable checkpoint unpickler supporting legacy module paths (`factory.jax_hv.*` -> `jax_hv.*`)."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


class _PortableUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "__main__" and name == "PretrainConfig":
            module = "jax_hv.pretrain_next_item"
        elif module.startswith("factory.jax_hv."):
            module = module[len("factory."):]
        return super().find_class(module, name)


def load_v3_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a V3/V3.5/Pretrain checkpoint pickle regardless of whether it was saved under `factory.jax_hv` or `jax_hv`."""
    with open(path, "rb") as f:
        return _PortableUnpickler(f).load()
