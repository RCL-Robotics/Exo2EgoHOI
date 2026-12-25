"""Read tensor shape metadata before loading GPU weights.

This does not deserialize Pickle or read tensor payloads. Shapes can validate
architecture settings, but do not identify the original RoPE, token ordering,
loss masks, scheduler, or other runtime choices.
"""
import json
import struct
from pathlib import Path


def tensor_shapes(path):
    """Return name -> shape from a safetensors header."""
    path = Path(path)
    with path.open("rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        length = struct.unpack("<Q", prefix)[0]
        if length > 100_000_000 or length > path.stat().st_size - 8:
            raise ValueError(f"Invalid safetensors header size: {path}")
        header = json.loads(file.read(length))
    return {
        key: tuple(value["shape"])
        for key, value in header.items()
        if key != "__metadata__"
    }


def adapter_channels(path):
    """Return the trained relation input channel count, if present."""
    for key, shape in tensor_shapes(path).items():
        if key.endswith("hoi_branch.encoder.0.weight") and len(shape) == 5:
            return shape[1]
    return None


def gate_shape(path):
    shapes = tensor_shapes(path)
    return shapes.get("exo_ca_gate", shapes.get("transformer.exo_ca_gate"))
