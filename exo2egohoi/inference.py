"""Load one example and write the generated, unpadded Ego video."""

from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from .data import load_hoi_prior_npz

NUM_FRAMES = 49
HEIGHT = 448
EXO_WIDTH = 784


def _read_video(path, width, *, mask=False):
    # DGCA uses only the first frame of the object mask.
    count = 1 if mask else NUM_FRAMES
    resample = Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC
    frames = []
    with imageio.get_reader(str(path)) as reader:
        for frame in reader:
            image = Image.fromarray(frame).convert("RGB")
            frames.append(image.resize((width, HEIGHT), resample=resample))
            if len(frames) == count:
                break
    if len(frames) != count:
        raise ValueError(f"{path} has {len(frames)} frames, expected at least {count}.")
    return frames


def load_inputs(sample, args):
    """Read a single clip so memory use is independent of the manifest length."""
    data = {
        "prompt": sample["prompt"],
        "exo_video": _read_video(sample["exo_path"], EXO_WIDTH),
        "ego_prior_video": _read_video(sample["ego_prior_path"], HEIGHT),
    }
    if sample.get("hand_wilor_ego_path"):
        data["hand_prior_video"] = _read_video(sample["hand_wilor_ego_path"], HEIGHT)
    if args.hand_prior_encode_mode in {"prior_adapter", "rgb_adapter"}:
        prior, valid = load_hoi_prior_npz(
            sample["hoi_prior_path"], num_frames=NUM_FRAMES, channels=args.hoi_prior_channels,
            height=HEIGHT, width=HEIGHT,
        )
        if not bool(valid):
            raise ValueError(f"No valid HOI frames in {sample['hoi_prior_path']}.")
        data["hoi_prior"] = prior
    if args.exo_ca_mode != "none":
        data["object_mask_video"] = _read_video(sample["object_mask"], EXO_WIDTH, mask=True)
    return data


def generate_video(pipe, inputs, output_path: Path, args):
    """Run one clip with its own seeded generator and write the completed MP4."""
    frames = pipe(
        **inputs,
        num_frames=NUM_FRAMES,
        width=HEIGHT if args.latent_layout == "ego_only" else EXO_WIDTH + HEIGHT,
        height=HEIGHT,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=torch.Generator().manual_seed(args.seed),
        hand_prior_encode_mode=args.hand_prior_encode_mode,
        hand_prior_scale=args.hand_prior_scale,
        latent_layout=args.latent_layout,
        rope_ego_x_offset=args.rope_ego_x_offset,
        exo_ca_mode=args.exo_ca_mode,
        exo_ca_full_token_mode=args.exo_ca_full_token_mode,
        exo_ca_env_scale=args.exo_ca_env_scale,
        exo_ca_obj_scale=args.exo_ca_obj_scale,
        exo_ca_full_scale=args.exo_ca_full_scale,
        exo_ca_ego_scale=args.exo_ca_ego_scale,
        exo_ca_include_ego_tokens=args.exo_ca_include_ego_tokens,
        cross_attn_text_only=args.cross_attn_text_only,
    ).frames[0]

    # A partial encode must never be treated as a finished clip by --skip_existing.
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        video = Path(tmp) / "video.mp4"
        imageio.mimsave(video, np.clip(frames * 255, 0, 255).astype(np.uint8), fps=30)
        video.replace(output_path)
