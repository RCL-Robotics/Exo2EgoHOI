"""Object segmentation, reference crops and CLIP patch-mask utilities."""
from typing import Optional

import numpy as np
import PIL.Image
import torch
from diffusers.image_processor import PipelineImageInput
from transformers import CLIPImageProcessor


def object_mask_to_bool(mask: torch.Tensor, threshold: float = 127.0) -> torch.Tensor:
    if mask.dim() == 3:
        if mask.shape[0] in (1, 3):
            mask = mask.max(dim=0).values
        elif mask.shape[-1] in (1, 3):
            mask = mask.max(dim=-1).values
        else:
            mask = mask.squeeze()
    if mask.dim() != 2:
        raise ValueError(f"Expected object mask with shape [H, W] or [C, H, W], got {tuple(mask.shape)}.")
    mask = mask.float()
    if mask.numel() > 0 and mask.max() <= 1.0:
        return mask > (0.0 if mask.min() < 0.0 else 0.5)
    return mask > threshold


def first_frame_mask_from_input(
    object_mask_video: PipelineImageInput,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    if object_mask_video is None:
        raise ValueError("`object_mask_video` is required when Exo CA is enabled.")
    mask_input = object_mask_video[0] if isinstance(object_mask_video, (list, tuple)) else object_mask_video
    if isinstance(mask_input, torch.Tensor):
        mask = mask_input
        if mask.dim() == 5:
            if mask.shape[1] in (1, 3):
                mask = mask[0, :, 0]
            elif mask.shape[2] in (1, 3):
                mask = mask[0, 0]
            elif mask.shape[-1] in (1, 3):
                mask = mask[0, 0].permute(2, 0, 1)
            else:
                raise ValueError(f"Cannot infer channel dimension for object mask tensor shape {tuple(mask.shape)}.")
        if mask.dim() == 4:
            if mask.shape[0] in (1, 3):
                mask = mask[:, 0]
            elif mask.shape[1] in (1, 3):
                mask = mask[0]
            elif mask.shape[-1] in (1, 3):
                mask = mask[0].permute(2, 0, 1)
            else:
                raise ValueError(f"Cannot infer channel dimension for object mask tensor shape {tuple(mask.shape)}.")
        if mask.dim() == 3 and mask.shape[0] not in (1, 3) and mask.shape[-1] in (1, 3):
            mask = mask.permute(2, 0, 1)
        if mask.shape[-2:] != (height, width):
            mask_for_resize = mask.float()
            if mask_for_resize.dim() == 2:
                mask_for_resize = mask_for_resize.unsqueeze(0).unsqueeze(0)
            elif mask_for_resize.dim() == 3:
                mask_for_resize = mask_for_resize.unsqueeze(0)
            else:
                raise ValueError(f"Expected object mask with 2 or 3 dims before resizing, got {tuple(mask.shape)}.")
            mask = torch.nn.functional.interpolate(
                mask_for_resize,
                size=(height, width),
                mode="nearest",
            ).squeeze(0)
        return object_mask_to_bool(mask).to(device)

    if isinstance(mask_input, PIL.Image.Image):
        resample = getattr(PIL.Image, "Resampling", PIL.Image).NEAREST
        mask_input = mask_input.resize((width, height), resample=resample)
        mask = torch.from_numpy(np.array(mask_input, copy=True))
        return object_mask_to_bool(mask).to(device)

    raise ValueError(f"Unsupported object mask input type: {type(mask_input).__name__}.")


def build_object_crop(image: torch.Tensor, object_mask: torch.Tensor, margin: float = 0.2) -> Optional[torch.Tensor]:
    if not object_mask.any():
        return None
    _, height, width = image.shape
    ys, xs = torch.where(object_mask)
    x1, x2 = int(xs.min().item()), int(xs.max().item()) + 1
    y1, y2 = int(ys.min().item()), int(ys.max().item()) + 1
    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(round(box_w * margin))
    pad_y = int(round(box_h * margin))
    x1 = max(0, x1 - pad_x)
    x2 = min(width, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(height, y2 + pad_y)
    crop = image[:, y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[-2:]
    side = max(crop_h, crop_w)
    padded = crop.new_full((image.shape[0], side, side), 0.5)
    top = (side - crop_h) // 2
    left = (side - crop_w) // 2
    padded[:, top:top + crop_h, left:left + crop_w] = crop
    return padded


def clip_patch_mask_from_object_mask(image_processor: CLIPImageProcessor, object_mask: torch.Tensor) -> torch.Tensor:
    mask_image = object_mask.float().unsqueeze(0).repeat(3, 1, 1)
    processed = image_processor(
        images=mask_image,
        return_tensors="pt",
        do_rescale=False,
        do_normalize=False,
    )
    mask_pixels = processed["pixel_values"][0, 0]
    num_patches = 256
    grid = int(num_patches ** 0.5)
    patch_mask = torch.nn.functional.interpolate(
        mask_pixels.view(1, 1, *mask_pixels.shape),
        size=(grid, grid),
        mode="nearest",
    )
    return (patch_mask.flatten() > 0.5).bool()
