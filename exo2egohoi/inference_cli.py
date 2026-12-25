"""Run Exo2EgoHOI on a manifest of synchronized input clips."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml


def _set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sidecar(lora_path, override, *filenames):
    if override:
        root = Path(override).expanduser()
        if root.is_file():
            return root
    elif lora_path:
        root = Path(lora_path).expanduser()
        if root.is_file():
            root = root.parent
    else:
        return None
    for filename in filenames:
        if (root / filename).is_file():
            return root / filename
    if override:
        raise FileNotFoundError(f"Missing {filenames[0]} at {root}")
    return None


def _adapter(args):
    return _sidecar(
        args.lora_path, args.prior_adapter_path or args.hand_prior_adapter_path,
        "prior_adapter.safetensors", "hand_prior_rgb_adapter.safetensors",
    )


def _gate(args):
    return _sidecar(args.lora_path, args.exo_ca_gate_path, "exo_ca_gate.safetensors")


def _select_indices(total: int, idx: int = -1, start_idx: int = -1, end_idx: int = -1) -> list[int]:
    if idx != -1:
        if idx < 0 or idx >= total:
            raise IndexError(f"`--idx {idx}` is outside metadata range [0, {total}).")
        return [idx]

    start = 0 if start_idx == -1 else start_idx
    end = total if end_idx == -1 else end_idx
    if start < 0 or end < 0:
        raise ValueError("`--start_idx` and `--end_idx` must be -1 or non-negative.")
    if start > end:
        raise ValueError(f"Invalid inference range: start_idx={start_idx}, end_idx={end_idx}.")
    return list(range(min(start, total), min(end, total)))


def load_pipeline(args):
    import torch
    from transformers import CLIPVisionModel

    from .checkpoint import disable_prior_adapter, load_exo_ca_gate, load_prior_adapter
    from .models import Exo2EgoHOITransformer
    from .pipeline import Exo2EgoHOIPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("Video generation requires a CUDA GPU.")
    model_path = Path(args.model_path).expanduser()
    if not (model_path / "model_index.json").is_file():
        raise FileNotFoundError(f"Missing Wan backbone at {model_path}. Set --model_path to its Diffusers directory.")
    dtype = torch.bfloat16
    transformer = Exo2EgoHOITransformer.from_pretrained(
        str(model_path / "transformer"), torch_dtype=dtype, hoi_prior_channels=args.hoi_prior_channels,
    )
    if args.exo_ca_mode == "dual_gate":
        gate_options = dict(
            full_scale=args.exo_ca_full_scale, env_scale=args.exo_ca_env_scale,
            obj_scale=args.exo_ca_obj_scale, ego_scale=args.exo_ca_ego_scale,
            include_ego_tokens=args.exo_ca_include_ego_tokens,
            exo_ca_full_token_mode=args.exo_ca_full_token_mode,
        )
        gate = _gate(args)
        if gate is not None:
            load_exo_ca_gate(transformer, gate, **gate_options)
        else:
            transformer.materialize_exo_ca_gate(**gate_options)
    if args.hand_prior_encode_mode in {"prior_adapter", "rgb_adapter"}:
        adapter = _adapter(args)
        if adapter is None:
            raise FileNotFoundError("Missing prior adapter weights. Set --checkpoint_dir or --prior_adapter_path.")
        load_prior_adapter(transformer, adapter)
    else:
        disable_prior_adapter(transformer)

    image_encoder = CLIPVisionModel.from_pretrained(str(model_path), subfolder="image_encoder", torch_dtype=torch.float32)
    pipe = Exo2EgoHOIPipeline.from_pretrained(
        str(model_path), image_encoder=image_encoder, transformer=transformer, torch_dtype=dtype,
    )
    if args.lora_path:
        pipe.load_lora_weights(args.lora_path, weight_name="pytorch_lora_weights.safetensors")
        pipe.fuse_lora(components=["transformer"], lora_scale=1.0)
    return pipe.to("cuda")


def _resolve_path(value, root):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    relative = root / path
    return relative if relative.exists() or not path.exists() else path


def _read_samples(args):
    manifest = Path(args.meta_data_file).expanduser()
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    entries = doc.get("samples", doc.get("test_datasets")) if isinstance(doc, dict) else doc
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest} must contain a non-empty 'samples' list.")

    required = ["exo_path", "ego_prior_path"]
    if args.hand_prior_encode_mode in {"prior_adapter", "rgb_adapter"}:
        required.extend(["hand_wilor_ego_path", "hoi_prior_path"])
    if args.exo_ca_mode != "none":
        required.append("object_mask")

    samples = []
    for i in _select_indices(len(entries), args.idx, args.start_idx, args.end_idx):
        item = entries[i]
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Sample {i} must have a text prompt.")
        sample = dict(item)
        fields = list(required)
        if item.get("hand_wilor_ego_path") and "hand_wilor_ego_path" not in fields:
            fields.append("hand_wilor_ego_path")
        for key in fields:
            if not item.get(key):
                raise ValueError(f"Sample {i} is missing {key}.")
            path = _resolve_path(item[key], manifest.parent)
            if not path.is_file():
                raise FileNotFoundError(f"Sample {i} requires {key} at {path}.")
            sample[key] = path
        exo = sample["exo_path"]
        name = exo.parent.name or exo.stem
        sample["take_name"] = name
        samples.append(sample)
    if len({s["take_name"] for s in samples}) != len(samples):
        raise ValueError("Use a unique parent directory name for each exo_path to avoid overwriting outputs.")
    return samples


def main(args):
    if args.rope_ego_x_offset is not None:
        if args.latent_layout != "exo_ego":
            raise ValueError("`--rope_ego_x_offset` requires `--latent_layout exo_ego`.")
        if args.rope_ego_x_offset < 0:
            raise ValueError("`--rope_ego_x_offset` must be non-negative.")
    if args.exo_ca_mode != "none" and args.exo_ca_include_ego_tokens and args.latent_layout != "exo_ego":
        raise ValueError("`--exo_ca_include_ego_tokens` requires `--latent_layout exo_ego`.")
    if args.exo_ca_full_token_mode == "global_mask_reordered":
        if args.exo_ca_mode != "dual_gate":
            raise ValueError("`--exo_ca_full_token_mode global_mask_reordered` requires `--exo_ca_mode dual_gate`.")
        if not args.exo_ca_include_ego_tokens:
            raise ValueError("`--exo_ca_full_token_mode global_mask_reordered` requires `--exo_ca_include_ego_tokens`.")

    from .inference import generate_video, load_inputs

    samples = _read_samples(args)
    output_dir = Path(args.out).expanduser()
    pipe = None
    for sample in samples:
        name = sample["take_name"]
        output = output_dir / f"{name}.mp4"
        if args.skip_existing and output.is_file() and output.stat().st_size:
            print(f"Skipping {output}")
            continue

        inputs = load_inputs(sample, args)
        if pipe is None:
            _set_seed(args.seed)
            pipe = load_pipeline(args)
            output_dir.mkdir(parents=True, exist_ok=True)
        generate_video(pipe, inputs, output, args)
        print(f"Saved {output}")
        del inputs


def build_parser():
    parser = argparse.ArgumentParser(description="Exo2EgoHOI video generation")
    parser.add_argument("--idx", type=int, default=-1)
    parser.add_argument("--model_path", type=str, default=None, help="Local Wan Diffusers directory")
    parser.add_argument("--out", type=str, default="outputs/inference", help="Output directory")
    parser.add_argument("--lora_path", type=str, default=None, help="The path of the LoRA weights to be used")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--meta_data_file", type=str, default=None, help="JSON manifest of input clips")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible inference")
    parser.add_argument("--hand_prior_scale", type=float, default=1.0, help="scale for hand prior token residual")
    parser.add_argument("--hand_prior_encode_mode", type=str, choices=["vae_patch", "prior_adapter", "rgb_adapter"], default="vae_patch", help="how to encode hand and HOI priors")
    parser.add_argument("--hoi_prior_channels", type=int, default=8, help="number of channels in NPZ maps")
    parser.add_argument("--prior_adapter_path", type=str, default=None, help="path to prior_adapter.safetensors")
    parser.add_argument("--hand_prior_adapter_path", type=str, default=None, help="path to hand_prior_rgb_adapter.safetensors for rgb_adapter mode")
    parser.add_argument("--latent_layout", type=str, choices=["exo_ego", "ego_only"], default="exo_ego", help="latent layout for denoising")
    parser.add_argument("--rope_ego_x_offset", type=int, default=None, help="optional disjoint RoPE x offset for Ego tokens in exo_ego layout")
    parser.add_argument("--cross_attn_text_only", action=argparse.BooleanOptionalAction, default=False, help="use only text tokens in DiT cross-attention")
    parser.add_argument("--exo_ca_mode", type=str, choices=["none", "concat", "dual_fixed", "dual_gate"], default="none", help="Exo cross-attention disentanglement mode")
    parser.add_argument("--exo_ca_full_token_mode", type=str, choices=["original", "mask_reordered", "global_mask_reordered"], default="original", help="FULL_IMAGE_TOKENS layout for Exo CA")
    parser.add_argument("--exo_ca_env_scale", type=float, default=None, help="environment branch scale for Exo CA")
    parser.add_argument("--exo_ca_obj_scale", type=float, default=None, help="object branch scale for Exo CA")
    parser.add_argument("--exo_ca_full_scale", type=float, default=None, help="Exo full-image branch scale for Exo CA")
    parser.add_argument("--exo_ca_ego_scale", type=float, default=None, help="ego branch scale for Exo CA")
    parser.add_argument("--exo_ca_gate_path", type=str, default=None, help="path to exo_ca_gate.safetensors for dual_gate mode")
    parser.add_argument("--exo_ca_include_ego_tokens", action=argparse.BooleanOptionalAction, default=False, help="append none-style ego image tokens for Exo CA modes")
    parser.add_argument("--start_idx", type=int, default=-1)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--skip_existing", action=argparse.BooleanOptionalAction, default=False, help="skip samples whose output mp4 already exists and is non-empty")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Existing checkpoint directory (LoRA, adapter, and gates).")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional flat YAML/JSON mapping of inference argument names.")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    # A configuration provides defaults; explicit command line options override them.
    argv = list(sys.argv[1:] if argv is None else argv)
    preliminary, _ = parser.parse_known_args(argv)
    config = {}
    if preliminary.config:
        with open(preliminary.config, encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        if not isinstance(config, dict):
            parser.error("The inference configuration must be a mapping.")
        actions = {action.dest: action for action in parser._actions if action.dest not in {"help", "config"}}
        for key, value in config.items():
            action = actions.get(key)
            if action is None:
                parser.error(f"Unknown inference configuration key: {key}")
            if action.choices is not None and value not in action.choices:
                parser.error(f"Invalid configuration value for {key}: {value}")
            if action.type in {int, float} and value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    parser.error(f"Invalid numeric configuration value for {key}: {value!r}")
                if action.type is int and not isinstance(value, int):
                    parser.error(f"{key} must be an integer.")
                config[key] = action.type(value)
            elif action.type is not None and value is not None and not isinstance(value, action.type):
                parser.error(f"Invalid configuration type for {key}: {value!r}")
            if isinstance(action, (argparse._StoreTrueAction, argparse.BooleanOptionalAction)) and not isinstance(value, bool):
                parser.error(f"{key} must be true or false.")
        parser.set_defaults(**config)
    args = parser.parse_args(argv)

    def specified(key):
        option = "--" + key
        return key in config or any(token == option or token.startswith(option + "=") for token in argv)

    if args.hoi_prior_channels is None or args.num_inference_steps is None or min(args.hoi_prior_channels, args.num_inference_steps) <= 0:
        parser.error("Channel count and inference steps must be positive.")
    if args.checkpoint_dir:
        if args.lora_path:
            parser.error("Use --checkpoint_dir or --lora_path, not both.")
        checkpoint = Path(args.checkpoint_dir).expanduser()
        if not (checkpoint / "pytorch_lora_weights.safetensors").is_file():
            parser.error(f"LoRA weights not found in {checkpoint}")
        args.lora_path = str(checkpoint)
        adapter = _adapter(args)
        gate = _gate(args)
        from exo2egohoi.checkpoint_metadata import adapter_channels, gate_shape

        if adapter is not None:
            if not specified("hand_prior_encode_mode"):
                args.hand_prior_encode_mode = "prior_adapter"
            if args.hand_prior_encode_mode not in {"prior_adapter", "rgb_adapter"}:
                parser.error("Checkpoint contains a trained adapter; refusing to ignore it.")
            channels = adapter_channels(adapter)
            if channels is not None:
                if specified("hoi_prior_channels") and channels != args.hoi_prior_channels:
                    parser.error(f"Checkpoint expects {channels} HOI channels, not {args.hoi_prior_channels}.")
                args.hoi_prior_channels = channels
        elif args.hand_prior_encode_mode in {"prior_adapter", "rgb_adapter"}:
            parser.error("The selected prior_adapter configuration requires adapter weights.")
        if gate is not None:
            if not specified("exo_ca_mode"):
                args.exo_ca_mode = "dual_gate"
            if args.exo_ca_mode != "dual_gate":
                parser.error("Checkpoint contains learned gates; refusing to ignore them.")
            shape = gate_shape(gate)
            if shape is None or len(shape) != 2 or shape[1] not in {3, 4}:
                parser.error("Checkpoint has an invalid or unsupported exo_ca_gate tensor.")
            if shape[1] == 3:
                if not specified("exo_ca_full_token_mode"):
                    args.exo_ca_full_token_mode = "global_mask_reordered"
                if not specified("exo_ca_include_ego_tokens") and "--no-exo_ca_include_ego_tokens" not in argv:
                    args.exo_ca_include_ego_tokens = True
                if args.exo_ca_full_token_mode != "global_mask_reordered" or not args.exo_ca_include_ego_tokens:
                    parser.error("Three-way gate weights require global_mask_reordered and ego tokens.")
            elif not specified("exo_ca_full_token_mode") or (
                not specified("exo_ca_include_ego_tokens") and "--no-exo_ca_include_ego_tokens" not in argv
            ):
                parser.error("Four-way gates do not identify token ordering or ego inclusion. Provide the original --exo_ca_full_token_mode and --[no-]exo_ca_include_ego_tokens.")
            elif args.exo_ca_full_token_mode == "global_mask_reordered":
                parser.error("Four-way gate weights are incompatible with global_mask_reordered.")
        elif args.exo_ca_mode == "dual_gate":
            parser.error("The selected learned-gate configuration requires exo_ca_gate.safetensors.")
    if not args.model_path or not args.meta_data_file:
        parser.error("Provide --meta_data_file and --model_path.")
    return args


def cli(argv=None):
    try:
        main(parse_args(argv))
    except (ValueError, IndexError, OSError, yaml.YAMLError) as exc:
        raise SystemExit(f"Exo2EgoHOI: {exc}") from exc
