"""Load and validate the precomputed HOI relation fields."""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch


def load_hoi_prior_npz(
    path: str | Path,
    *,
    num_frames: int = 49,
    channels: int = 8,
    height: int = 448,
    width: int = 448,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load an HOI prior as [C,T,H,W] and return a sample-level validity mask."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = {"maps", "valid_mask"} - set(data.files)
            if missing:
                raise ValueError(f"HOI prior {path} is missing keys: {sorted(missing)}.")
            maps = np.asarray(data["maps"])
            valid_mask = np.asarray(data["valid_mask"])
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("HOI prior"):
            raise
        raise ValueError(f"Failed to load HOI prior {path}: {exc}") from exc

    expected_shape = (num_frames, channels, height, width)
    if maps.shape != expected_shape:
        raise ValueError(f"HOI prior {path} has maps shape {maps.shape}; expected {expected_shape}.")
    if valid_mask.shape != (num_frames,):
        raise ValueError(
            f"HOI prior {path} has valid_mask shape {valid_mask.shape}; expected {(num_frames,)}."
        )
    if valid_mask.dtype != np.bool_:
        raise ValueError(f"HOI prior {path} valid_mask must be boolean, got {valid_mask.dtype}.")
    if not np.issubdtype(maps.dtype, np.floating):
        raise ValueError(f"HOI prior {path} maps must be floating point, got {maps.dtype}.")
    if not np.isfinite(maps).all():
        raise ValueError(f"HOI prior {path} maps contain NaN or infinite values.")

    maps = maps.copy()
    maps[~valid_mask] = 0
    hoi_prior = torch.from_numpy(maps).permute(1, 0, 2, 3).contiguous()
    return hoi_prior, torch.tensor(bool(valid_mask.any()), dtype=torch.bool)
