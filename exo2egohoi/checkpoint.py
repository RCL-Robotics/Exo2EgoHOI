"""Load Exo2EgoHOI adapter and gate weights for inference.

The original safetensors keys and filenames are retained for compatibility.
"""
from pathlib import Path
from typing import Optional, Tuple

import torch
from diffusers.utils import logging
from safetensors.torch import load_file

from exo2egohoi.models import Exo2EgoHOITransformer

logger = logging.get_logger(__name__)

PRIOR_ADAPTER_FILE = "prior_adapter.safetensors"
HAND_PRIOR_ADAPTER_FILE = "hand_prior_rgb_adapter.safetensors"
EXO_CA_GATE_FILE = "exo_ca_gate.safetensors"


def get_transformer_forward_device_dtype(transformer: Exo2EgoHOITransformer) -> Tuple[torch.device, torch.dtype]:
    ref_weight = transformer.patch_embedding.weight
    return ref_weight.device, ref_weight.dtype


def get_transformer_forward_dtype(transformer: Exo2EgoHOITransformer) -> torch.dtype:
    return get_transformer_forward_device_dtype(transformer)[1]


def resolve_prior_adapter_path(adapter_path: str | Path | None) -> Optional[Path]:
    if adapter_path is None:
        return None

    path = Path(adapter_path).expanduser()
    if path.is_dir():
        canonical_path = path / PRIOR_ADAPTER_FILE
        legacy_path = path / HAND_PRIOR_ADAPTER_FILE
        path = canonical_path if canonical_path.is_file() else legacy_path
    if not path.is_file():
        raise FileNotFoundError(f"Hand prior adapter weights were not found: {path}")
    return path


def resolve_exo_ca_gate_path(gate_path: str | Path | None) -> Optional[Path]:
    if gate_path is None:
        return None

    path = Path(gate_path).expanduser()
    if path.is_dir():
        path = path / EXO_CA_GATE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Exo CA gate weights were not found: {path}")
    return path


def load_exo_ca_gate(
    transformer: Exo2EgoHOITransformer,
    gate_path: str | Path,
    *,
    full_scale: Optional[float] = None,
    env_scale: Optional[float] = None,
    obj_scale: Optional[float] = None,
    ego_scale: Optional[float] = None,
    include_ego_tokens: bool = False,
    exo_ca_full_token_mode: str = "original",
) -> None:
    path = resolve_exo_ca_gate_path(gate_path)
    if path is None:
        raise ValueError("`gate_path` must be provided to load Exo CA gate weights.")
    state_dict = load_file(str(path), device="cpu")
    gate = state_dict.get("exo_ca_gate")
    if gate is None:
        gate = state_dict.get("transformer.exo_ca_gate")
    if gate is None:
        raise ValueError(f"No `exo_ca_gate` tensor found in {path}.")
    gate_device, gate_dtype = get_transformer_forward_device_dtype(transformer)
    transformer.materialize_exo_ca_gate(
        full_scale=full_scale,
        env_scale=env_scale,
        obj_scale=obj_scale,
        ego_scale=ego_scale,
        include_ego_tokens=include_ego_tokens,
        exo_ca_full_token_mode=exo_ca_full_token_mode,
        device=gate_device,
        dtype=gate_dtype,
    )
    if tuple(transformer.exo_ca_gate.shape) != tuple(gate.shape):
        raise ValueError(
            f"Exo CA gate shape {tuple(gate.shape)} does not match transformer gate "
            f"{tuple(transformer.exo_ca_gate.shape)}."
        )
    with torch.no_grad():
        transformer.exo_ca_gate.copy_(
            gate.to(device=transformer.exo_ca_gate.device, dtype=transformer.exo_ca_gate.dtype)
        )
    logger.info(f"Loaded Exo CA gate from {path}")


def load_prior_adapter(transformer: Exo2EgoHOITransformer, adapter_path: str | Path) -> None:
    path = resolve_prior_adapter_path(adapter_path)
    if path is None:
        raise ValueError("`adapter_path` must be provided to load the prior adapter.")
    if getattr(transformer, "prior_adapter", None) is None:
        raise AttributeError("Transformer does not define `prior_adapter`.")

    state_dict = load_file(str(path), device="cpu")
    normalized_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("transformer.prior_adapter."):
            key = key[len("transformer.prior_adapter.") :]
        elif key.startswith("prior_adapter."):
            key = key[len("prior_adapter.") :]
        elif key.startswith("transformer.hand_prior_rgb_adapter."):
            key = key[len("transformer.hand_prior_rgb_adapter.") :]
        elif key.startswith("hand_prior_rgb_adapter."):
            key = key[len("hand_prior_rgb_adapter.") :]
        normalized_state_dict[key] = value

    adapter_device, adapter_dtype = get_transformer_forward_device_dtype(transformer)
    materialize_prior_adapter(transformer, device=adapter_device, dtype=adapter_dtype)
    is_legacy = any(key.startswith("encoder.") for key in normalized_state_dict)
    if is_legacy:
        migrated_state_dict = {}
        for key, value in normalized_state_dict.items():
            migrated_state_dict[f"hand_branch.{key}" if key.startswith("encoder.") else key] = value
        incompatible = transformer.prior_adapter.load_state_dict(migrated_state_dict, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        allowed_missing_prefixes = ("hoi_branch.", "fusion.")
        disallowed_missing = [
            key for key in incompatible.missing_keys if not key.startswith(allowed_missing_prefixes)
        ]
        if unexpected or disallowed_missing:
            raise RuntimeError(
                f"Could not migrate legacy prior adapter; missing={disallowed_missing}, unexpected={unexpected}."
            )
        fusion = transformer.prior_adapter.fusion
        with torch.no_grad():
            fusion.weight.zero_()
            if fusion.bias is not None:
                fusion.bias.zero_()
            channels = fusion.out_channels
            identity_index = torch.arange(channels, device=fusion.weight.device)
            fusion.weight[identity_index, identity_index, 0, 0, 0] = 1
        logger.warning(f"Migrated deprecated hand-only adapter from {path}; HOI branch is newly initialized.")
    else:
        transformer.prior_adapter.load_state_dict(normalized_state_dict, strict=True)
    transformer.prior_adapter.to(device=adapter_device, dtype=adapter_dtype)
    logger.info(f"Loaded prior adapter from {path}")


def disable_prior_adapter(transformer: Exo2EgoHOITransformer) -> None:
    if getattr(transformer, "prior_adapter", None) is None:
        return

    transformer.prior_adapter = None
    logger.info("Disabled prior_adapter for vae_patch hand prior mode.")


def materialize_prior_adapter(
    transformer: Exo2EgoHOITransformer,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> None:
    adapter = getattr(transformer, "prior_adapter", None)
    if adapter is None:
        return

    base_device, base_dtype = get_transformer_forward_device_dtype(transformer)
    device = device if device is not None else base_device
    dtype = dtype if dtype is not None else base_dtype

    has_meta_param = any(getattr(param, "is_meta", False) for param in adapter.parameters(recurse=True))
    has_meta_buffer = any(getattr(buffer, "is_meta", False) for buffer in adapter.buffers(recurse=True))
    if has_meta_param or has_meta_buffer:
        if not hasattr(adapter, "to_empty"):
            raise RuntimeError(
                "prior_adapter contains meta tensors, but this PyTorch version does not provide "
                "`Module.to_empty()` to materialize them."
            )

        adapter.to_empty(device=device)
        if hasattr(adapter, "reset_parameters"):
            adapter.reset_parameters()
        logger.info("Materialized missing prior_adapter weights.")

    adapter.to(device=device, dtype=dtype)
