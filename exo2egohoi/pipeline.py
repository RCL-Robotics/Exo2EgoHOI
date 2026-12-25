"""Exo2EgoHOI inference with a cropped, first-person video output."""
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import PIL.Image
import torch
from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    WanImageToVideoPipeline,
)
from diffusers.callbacks import PipelineCallback, MultiPipelineCallbacks
from diffusers.image_processor import PipelineImageInput
from diffusers.pipelines.wan.pipeline_output import WanPipelineOutput
from diffusers.utils import logging
from diffusers.utils.torch_utils import randn_tensor
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel

from exo2egohoi.checkpoint import get_transformer_forward_dtype
from exo2egohoi.models.reference_encoder import (
    build_object_crop,
    clip_patch_mask_from_object_mask,
    first_frame_mask_from_input,
)
from exo2egohoi.models import Exo2EgoHOITransformer

logger = logging.get_logger(__name__)

EGO_PAD_ROWS = 64


class WanWidthConcatImageToVideoPipeline(WanImageToVideoPipeline):
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        text_encoder: UMT5EncoderModel,
        image_encoder: CLIPVisionModel,
        image_processor: CLIPImageProcessor,
        transformer: Exo2EgoHOITransformer,
        vae: AutoencoderKLWan,
        scheduler: FlowMatchEulerDiscreteScheduler,
    ):
        super().__init__(tokenizer, text_encoder, image_encoder, image_processor, transformer, vae, scheduler)
        self._shared_latent_exo_randn = None

    def prepare_latents(
        self,
        ego_prior_video,  # ego prior video for latent condition
        batch_size: int,
        num_channels_latents: int = 16,
        height: int = 480,
        exo_width: int = 784,
        ego_width: int = 448,
        num_frames: int = 49,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        last_images: Optional[torch.Tensor] = None,
        latent_layout: str = "exo_ego",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if latent_layout not in {"exo_ego", "ego_only"}:
            raise ValueError(f"`latent_layout` must be 'exo_ego' or 'ego_only', got {latent_layout!r}.")

        # Calculate latent dimensions for each view type
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        latent_height = height // self.vae_scale_factor_spatial
        ego_latent_width = ego_width // self.vae_scale_factor_spatial
        exo_latent_width = 0 if latent_layout == "ego_only" else exo_width // self.vae_scale_factor_spatial
        total_latent_width = exo_latent_width + ego_latent_width

        shape = (batch_size, num_channels_latents, num_latent_frames, latent_height, total_latent_width)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        # Use shared IC-LoRA latent if available.
        if latent_layout == "exo_ego" and self._shared_latent_exo_randn is not None:
            latents = self._shared_latent_exo_randn.to(device=device, dtype=dtype)

        elif latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)

        # Process ego prior video and replace ego region in shared latent
        # Add batch dimension if missing (video_processor outputs [C, F, H, W], VAE expects [B, C, F, H, W])
        if ego_prior_video.dim() == 4:
            ego_prior_video = ego_prior_video.unsqueeze(0)  # Add batch dimension

        ego_prior_latents = self.encode_video(ego_prior_video.to(device=device, dtype=self.vae.dtype))
        if ego_prior_latents.shape[0] == 1 and batch_size > 1:
            ego_prior_latents = ego_prior_latents.repeat(batch_size, 1, 1, 1, 1)
        elif ego_prior_latents.shape[0] != batch_size:
            raise ValueError(
                f"Ego prior latent batch size {ego_prior_latents.shape[0]} does not match requested batch size {batch_size}."
            )

        if latent_layout == "exo_ego":
            if self._shared_latent_exo_randn is None:
                raise ValueError("Exo-ego latent layout requires `_shared_latent_exo_randn` to be initialized.")

            # Calculate ego region boundaries
            latent_total_width = self._shared_latent_exo_randn.shape[-1]
            ego_latent_width = ego_prior_latents.shape[-1]
            exo_latent_width = latent_total_width - ego_latent_width

            # Create a copy to avoid modifying the shared variable
            video_condition = self._shared_latent_exo_randn.clone()

            # Replace ego region (right part) with ego_prior_latents
            video_condition[:, :, :, :, exo_latent_width:] = ego_prior_latents
        else:
            ego_latent_width = ego_prior_latents.shape[-1]
            exo_latent_width = 0
            video_condition = ego_prior_latents

        # Use video_condition (already encoded latents) directly as latent_condition
        latent_condition = video_condition

        latent_condition = latent_condition.to(device=device, dtype=dtype)

        # Create mask for exo and ego views
        # Use num_frames (target frame count) like the parent class, not frame_num (input frame count)
        mask_lat_size = torch.ones(batch_size, 1, num_frames, latent_height, total_latent_width)

        if latent_layout == "exo_ego":
            # Set exo_view mask (left part) to 1.0 and ego_view mask (right part) to 0.0.
            mask_lat_size[:, :, :, :, :exo_latent_width] = 1.0
            mask_lat_size[:, :, :, :, exo_latent_width:] = 0.0
        else:
            # Ego-only layout has no visible exo latent region.
            mask_lat_size.zero_()

        if last_images is None:
            mask_lat_size[:, :, list(range(1, num_frames))] = 0
        else:
            mask_lat_size[:, :, list(range(1, num_frames - 1))] = 0
        first_frame_mask = mask_lat_size[:, :, 0:1]
        first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=self.vae_scale_factor_temporal) # 1 -> 4
        mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2) # 48 -> 48 + 4
        mask_lat_size = mask_lat_size.view(batch_size, -1, self.vae_scale_factor_temporal, latent_height, total_latent_width) # 1*52 -> 13*4
        mask_lat_size = mask_lat_size.transpose(1, 2)
        mask_lat_size = mask_lat_size.to(latent_condition.device)

        return latents, torch.concat([mask_lat_size, latent_condition], dim=1), (exo_latent_width, ego_latent_width)

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Encode a video and normalize its Wan latents."""
        # shape of input video: [B, C, F, H, W]
        vae = self.vae
        video = video.to(vae.device, dtype=vae.dtype)

        # Ensure video is in [B, C, F, H, W] format
        if video.dim() == 5 and video.shape[1] != 3:
            # If video is [B, F, C, H, W], transpose to [B, C, F, H, W]
            video = video.permute(0, 2, 1, 3, 4)

        latent_dist = vae.encode(video).latent_dist
        latent = latent_dist.sample()
        latents_mean = (
            torch.tensor(vae.config.latents_mean)
            .view(1, vae.config.z_dim, 1, 1, 1)
            .to(latent.device, latent.dtype)
        )
        latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
            latent.device, latent.dtype
        )
        latent = (latent - latents_mean) * latents_std
        return latent

    def prepare_hand_prior_latents(
        self,
        hand_prior_video: PipelineImageInput,
        batch_size: int,
        height: int,
        num_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if hand_prior_video is None:
            return None

        if not isinstance(hand_prior_video, torch.Tensor):
            hand_prior_video = hand_prior_video[:num_frames] if isinstance(hand_prior_video, (list, tuple)) else hand_prior_video
            hand_prior_video = self.video_processor.preprocess(hand_prior_video, height=height, width=height).to(
                device, dtype=torch.float32
            )
        else:
            hand_prior_video = hand_prior_video.to(device, dtype=torch.float32)

        if hand_prior_video.dim() == 4:
            hand_prior_video = hand_prior_video.unsqueeze(0)

        hand_prior_latents = self.encode_video(hand_prior_video.to(device=device, dtype=self.vae.dtype))
        hand_prior_latents = hand_prior_latents.to(device=device, dtype=dtype)

        if hand_prior_latents.shape[0] == 1 and batch_size > 1:
            hand_prior_latents = hand_prior_latents.repeat(batch_size, 1, 1, 1, 1)
        elif hand_prior_latents.shape[0] != batch_size:
            raise ValueError(
                f"Hand prior batch size {hand_prior_latents.shape[0]} does not match generation batch size {batch_size}."
            )

        return hand_prior_latents

    def prepare_hand_prior_pixels(
        self,
        hand_prior_video: PipelineImageInput,
        batch_size: int,
        height: int,
        num_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if hand_prior_video is None:
            return None, None

        if not isinstance(hand_prior_video, torch.Tensor):
            hand_prior_video = hand_prior_video[:num_frames] if isinstance(hand_prior_video, (list, tuple)) else hand_prior_video
            hand_prior_video = self.video_processor.preprocess(hand_prior_video, height=height, width=height).to(
                device, dtype=dtype
            )
        else:
            hand_prior_video = hand_prior_video.to(device, dtype=dtype)

        if hand_prior_video.dim() == 4:
            hand_prior_video = hand_prior_video.unsqueeze(0)
        if hand_prior_video.dim() != 5:
            raise ValueError(
                f"`hand_prior_video` must become a 5D RGB tensor, got shape {tuple(hand_prior_video.shape)}."
            )

        if hand_prior_video.shape[0] == 1 and batch_size > 1:
            hand_prior_video = hand_prior_video.repeat(batch_size, 1, 1, 1, 1)
        elif hand_prior_video.shape[0] != batch_size:
            raise ValueError(
                f"Hand prior batch size {hand_prior_video.shape[0]} does not match generation batch size {batch_size}."
            )

        hand_prior_mask = torch.ones(batch_size, device=device, dtype=torch.bool)
        return hand_prior_video, hand_prior_mask

    def prepare_hoi_prior(
        self,
        hoi_prior: Optional[torch.Tensor],
        batch_size: int,
        num_frames: int,
        height: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if hoi_prior is None:
            return None, None
        hoi_prior = hoi_prior.to(device=device, dtype=dtype)
        if hoi_prior.dim() == 4:
            hoi_prior = hoi_prior.unsqueeze(0)
        hoi_prior_channels = int(getattr(self.transformer.config, "hoi_prior_channels", 8))
        expected_tail = (hoi_prior_channels, num_frames, height, height)
        if hoi_prior.dim() != 5 or tuple(hoi_prior.shape[1:]) != expected_tail:
            raise ValueError(
                f"`hoi_prior` must have shape [B,{','.join(map(str, expected_tail))}], "
                f"got {tuple(hoi_prior.shape)}."
            )
        if hoi_prior.shape[0] == 1 and batch_size > 1:
            hoi_prior = hoi_prior.repeat(batch_size, 1, 1, 1, 1)
        elif hoi_prior.shape[0] != batch_size:
            raise ValueError(
                f"HOI prior batch size {hoi_prior.shape[0]} does not match generation batch size {batch_size}."
            )
        return hoi_prior, torch.ones(batch_size, device=device, dtype=torch.bool)

    def _setup_ic_lora_latent(self, exo_video, generator, device, height, width,
                            num_frames, batch_size=1, num_videos_per_prompt=1):
        """Setup shared latent for IC-LoRA (exo + random ego)"""
        if exo_video is None:
            return

        # Calculate latent dimensions
        latent_height = height // self.vae_scale_factor_spatial
        num_latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1
        num_channels_latents = self.vae.config.z_dim

        # Actual ego = 448 pixels -> 56 latents
        ego_pixel_width = 448
        ego_latent_width = ego_pixel_width // self.vae_scale_factor_spatial

        batch_size = batch_size * num_videos_per_prompt

        # Encode exo_video using encode_video method
        # Add batch dimension if needed: [C, F, H, W] -> [1, C, F, H, W]
        if exo_video.dim() == 4:
            exo_video = exo_video.unsqueeze(0)
        exo_latents = self.encode_video(exo_video)  # [B, C, F, H, exo_latent_width]
        exo_latents = exo_latents.repeat(batch_size, 1, 1, 1, 1)

        # Generate random ego latent
        ego_shape = (batch_size, num_channels_latents, num_latent_frames, latent_height, ego_latent_width)
        # Generate on CPU with generator, then move to device
        ego_latents = torch.randn(ego_shape, generator=generator, dtype=exo_latents.dtype).to(device)

        # Concatenate exo + ego latents
        self._shared_latent_exo_randn = torch.cat([exo_latents, ego_latents], dim=-1)


    def encode_image(
        self,
        exo_video: PipelineImageInput,
        device: Optional[torch.device] = None,
    ):
        """
        Override encode_image to use shared latent for image embedding
        Input: exo video only
        Return: CLIPEncode(decode(encode(exo video first frame)+randn_tensor))
        """
        device = device or self._execution_device

        def first_frame_as_bchw(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor.to(device=device, dtype=torch.float32)
            if tensor.dim() == 5:
                if tensor.shape[1] in (1, 3):  # [B, C, F, H, W]
                    tensor = tensor[:, :, 0, :, :]
                elif tensor.shape[2] in (1, 3):  # [B, F, C, H, W]
                    tensor = tensor[:, 0, :, :, :]
                elif tensor.shape[-1] in (1, 3):  # [B, F, H, W, C]
                    tensor = tensor[:, 0, :, :, :].permute(0, 3, 1, 2)
                else:
                    raise ValueError(f"Cannot infer channel dimension for image/video tensor shape {tuple(tensor.shape)}.")
            elif tensor.dim() == 4:
                if tensor.shape[0] in (1, 3):  # [C, F, H, W]
                    tensor = tensor[:, 0, :, :].unsqueeze(0)
                elif tensor.shape[1] in (1, 3):  # [F, C, H, W]
                    tensor = tensor[0, :, :, :].unsqueeze(0)
                elif tensor.shape[-1] in (1, 3):  # [F, H, W, C]
                    tensor = tensor[0, :, :, :].permute(2, 0, 1).unsqueeze(0)
                else:
                    raise ValueError(f"Cannot infer channel dimension for image/video tensor shape {tuple(tensor.shape)}.")
            elif tensor.dim() == 3:
                if tensor.shape[0] in (1, 3):  # [C, H, W]
                    tensor = tensor.unsqueeze(0)
                elif tensor.shape[-1] in (1, 3):  # [H, W, C]
                    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
                else:
                    raise ValueError(f"Cannot infer channel dimension for image tensor shape {tuple(tensor.shape)}.")
            else:
                raise ValueError(f"Expected exo image/video tensor with 3-5 dims, got {tensor.dim()} dims.")
            return tensor.contiguous()

        if self._shared_latent_exo_randn is None:
            if isinstance(exo_video, torch.Tensor):
                image_tensor = first_frame_as_bchw(exo_video)
                if image_tensor.min() < 0:
                    image_tensor = (image_tensor + 1.0) / 2.0
                image = self.image_processor(images=image_tensor, return_tensors="pt", do_rescale=False).to(device)
            else:
                image_input = exo_video[0] if isinstance(exo_video, (list, tuple)) else exo_video
                if isinstance(image_input, torch.Tensor):
                    image_tensor = first_frame_as_bchw(image_input)
                    if image_tensor.min() < 0:
                        image_tensor = (image_tensor + 1.0) / 2.0
                    image = self.image_processor(images=image_tensor, return_tensors="pt", do_rescale=False).to(device)
                else:
                    image = self.image_processor(images=image_input, return_tensors="pt").to(device)

            image_embeds = self.image_encoder(**image, output_hidden_states=True)
            return image_embeds.hidden_states[-2]

        # Use full latent for temporal consistency (not just first frame)
        full_latent = self._shared_latent_exo_randn  # [B, C, F, H, W]

        # Decode latent back to pixel space
        # Remove VAE normalization first
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(full_latent.device, full_latent.dtype)
        )
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            full_latent.device, full_latent.dtype
        )

        # Denormalize
        denorm_latent = full_latent / latents_std + latents_mean

        # Decode full video for temporal consistency, then extract first frame
        decoded_video = self.vae.decode(denorm_latent.to(self.vae.dtype), return_dict=False)[0]
        decoded_image = decoded_video[:, :, 0, :, :]  # Extract first frame [B, C, H, W]


        # Convert to float32 for CLIP compatibility (BFloat16 not supported by transformers image processor)
        decoded_image = decoded_image.to(dtype=torch.float32)

        # Convert from [-1, 1] to [0, 1] range for CLIP processor
        decoded_image = (decoded_image + 1.0) / 2.0

        # Use decoded image for CLIP encoding - processor handles all normalization
        image = self.image_processor(images=decoded_image, return_tensors="pt", do_rescale=False).to(device)
        image_embeds = self.image_encoder(**image, output_hidden_states=True)
        return image_embeds.hidden_states[-2]

    def encode_none_style_latent_first_frame(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.dim() == 4:
            latent = latent.unsqueeze(0)
        if latent.dim() != 5:
            raise ValueError(f"Expected latent [B, C, F, H, W] or [C, F, H, W], got {tuple(latent.shape)}.")

        latent = latent.to(self.vae.device, dtype=self.vae.dtype)
        with torch.no_grad():
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latent.device, latent.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latent.device, latent.dtype
            )
            denorm_latent = latent / latents_std + latents_mean
            decoded_video = self.vae.decode(denorm_latent, return_dict=False)[0]
            first_frame = decoded_video[:, :, 0].to(dtype=torch.float32)
            first_frame = (first_frame + 1.0) / 2.0

            self.image_encoder = self.image_encoder.to(self._execution_device)
            self.image_encoder.eval()
            processed_image = self.image_processor(
                images=first_frame,
                return_tensors="pt",
                do_rescale=False,
            ).to(self._execution_device)
            image_embeds = self.image_encoder(**processed_image, output_hidden_states=True)
        return image_embeds.hidden_states[-2]

    def encode_exo_ca_image(
        self,
        exo_video: torch.Tensor,
        object_mask_video: PipelineImageInput,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if exo_video.dim() == 5:
            if exo_video.shape[1] in (1, 3):
                exo_image = exo_video[:, :, 0, :, :]
            elif exo_video.shape[2] in (1, 3):
                exo_image = exo_video[:, 0, :, :, :]
            elif exo_video.shape[-1] in (1, 3):
                exo_image = exo_video[:, 0, :, :, :].permute(0, 3, 1, 2)
            else:
                raise ValueError(f"Cannot infer channel dimension for Exo video tensor shape {tuple(exo_video.shape)}.")
        elif exo_video.dim() == 4:
            if exo_video.shape[0] in (1, 3):
                exo_image = exo_video[:, 0, :, :].unsqueeze(0)
            elif exo_video.shape[1] in (1, 3):
                exo_image = exo_video[0, :, :, :].unsqueeze(0)
            elif exo_video.shape[-1] in (1, 3):
                exo_image = exo_video[0, :, :, :].permute(2, 0, 1).unsqueeze(0)
            else:
                raise ValueError(f"Cannot infer channel dimension for Exo video tensor shape {tuple(exo_video.shape)}.")
        else:
            raise ValueError(f"Expected Exo video tensor with 4 or 5 dims, got {tuple(exo_video.shape)}.")
        exo_image = exo_image.to(device=device, dtype=torch.float32)
        if exo_image.min() < 0:
            exo_image = (exo_image + 1.0) / 2.0

        object_mask = first_frame_mask_from_input(
            object_mask_video,
            height=exo_image.shape[-2],
            width=exo_image.shape[-1],
            device=device,
        )

        def encode_tensor(image_tensor: torch.Tensor) -> torch.Tensor:
            image = self.image_processor(images=image_tensor, return_tensors="pt", do_rescale=False).to(device)
            image_embeds = self.image_encoder(**image, output_hidden_states=True)
            return image_embeds.hidden_states[-2]

        full_embedding = encode_tensor(exo_image)
        env_image = exo_image.clone()
        env_image[:, :, object_mask] = 0.5
        env_cls = encode_tensor(env_image)[:, :1]

        object_crop = build_object_crop(exo_image[0], object_mask)
        if object_crop is None:
            obj_cls = torch.zeros_like(env_cls)
        else:
            obj_cls = encode_tensor(object_crop.unsqueeze(0))[:, :1]

        patch_mask = clip_patch_mask_from_object_mask(
            self.image_processor,
            object_mask,
        ).to(device=device).unsqueeze(0)
        region_embedding = torch.cat([env_cls, obj_cls], dim=1)
        return full_embedding, region_embedding, patch_mask

    def check_inputs(
        self,
        prompt,
        negative_prompt,
        exo_video,
        ego_prior_video,
        hand_prior_video,
        height,
        width,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        image_embeds=None,
        callback_on_step_end_tensor_inputs=None,
    ):
        if exo_video is None or ego_prior_video is None:
            raise ValueError(
                "Provide both `exo_video` and `ego_prior_video`."
            )
        if exo_video is not None and not isinstance(exo_video, (torch.Tensor, PIL.Image.Image, list)):
            raise ValueError(f"`exo_video` has to be of type `torch.Tensor`, `PIL.Image.Image`, or `list` but is {type(exo_video)}")
        if ego_prior_video is not None and not isinstance(ego_prior_video, (torch.Tensor, PIL.Image.Image, list)):
            raise ValueError(f"`ego_prior_video` has to be of type `torch.Tensor`, `PIL.Image.Image`, or `list` but is {type(ego_prior_video)}")
        if hand_prior_video is not None and not isinstance(hand_prior_video, (torch.Tensor, PIL.Image.Image, list)):
            raise ValueError(f"`hand_prior_video` has to be of type `torch.Tensor`, `PIL.Image.Image`, or `list` but is {type(hand_prior_video)}")
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 16 but are {height} and {width}.")

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`: {negative_prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        elif negative_prompt is not None and (
            not isinstance(negative_prompt, str) and not isinstance(negative_prompt, list)
        ):
            raise ValueError(f"`negative_prompt` has to be of type `str` or `list` but is {type(negative_prompt)}")

    @torch.no_grad()
    def __call__(
        self,
        exo_video: PipelineImageInput,
        ego_prior_video: PipelineImageInput,
        hand_prior_video: PipelineImageInput = None,
        hoi_prior: Optional[torch.Tensor] = None,
        object_mask_video: PipelineImageInput = None,
        prompt: Union[str, List[str]] = None,
        negative_prompt: Union[str, List[str]] = None,
        height: int = 448,
        width: int = 784+448, #1232
        num_frames: int = 49,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        num_videos_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        image_embeds: Optional[torch.Tensor] = None,
        last_image: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "np",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        hand_prior_scale: float = 1.0,
        hand_prior_encode_mode: str = "vae_patch",
        latent_layout: str = "exo_ego",
        rope_ego_x_offset: Optional[int] = None,
        cross_attn_text_only: bool = False,
        exo_ca_mode: str = "none",
        exo_ca_full_token_mode: str = "original",
        exo_ca_env_scale: Optional[float] = None,
        exo_ca_obj_scale: Optional[float] = None,
        exo_ca_full_scale: Optional[float] = None,
        exo_ca_ego_scale: Optional[float] = None,
        exo_ca_include_ego_tokens: bool = False,
    ):
        """Return the unpadded Ego video, or the original denoising grid for latent output."""
        if output_type != "latent" and height <= 2 * EGO_PAD_ROWS:
            raise ValueError(f"Video height must exceed {2 * EGO_PAD_ROWS} pixels to crop the Ego padding.")

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        device = self._execution_device
        if hand_prior_encode_mode not in {"vae_patch", "prior_adapter", "rgb_adapter"}:
            raise ValueError(
                "`hand_prior_encode_mode` must be 'vae_patch' or 'prior_adapter' "
                f"('rgb_adapter' is a deprecated alias), got {hand_prior_encode_mode!r}."
            )
        if latent_layout not in {"exo_ego", "ego_only"}:
            raise ValueError(f"`latent_layout` must be 'exo_ego' or 'ego_only', got {latent_layout!r}.")
        if rope_ego_x_offset is not None:
            if latent_layout != "exo_ego":
                raise ValueError("`rope_ego_x_offset` requires `latent_layout='exo_ego'`.")
            if rope_ego_x_offset < 0:
                raise ValueError("`rope_ego_x_offset` must be non-negative.")
        if exo_ca_mode not in {"none", "concat", "dual_fixed", "dual_gate"}:
            raise ValueError(f"Invalid exo_ca_mode: {exo_ca_mode!r}.")
        if exo_ca_full_token_mode not in {"original", "mask_reordered", "global_mask_reordered"}:
            raise ValueError(f"Invalid exo_ca_full_token_mode: {exo_ca_full_token_mode!r}.")
        if exo_ca_full_token_mode == "global_mask_reordered":
            if exo_ca_mode != "dual_gate":
                raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires `exo_ca_mode='dual_gate'`.")
            if not exo_ca_include_ego_tokens:
                raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires ego tokens.")
        if exo_ca_mode != "none" and object_mask_video is None:
            raise ValueError("`object_mask_video` is required when Exo CA is enabled.")
        if exo_ca_mode != "none" and exo_ca_include_ego_tokens and latent_layout != "exo_ego":
            raise ValueError("`exo_ca_include_ego_tokens` requires `latent_layout='exo_ego'`.")
        if latent_layout == "ego_only" and width != height:
            raise ValueError("`latent_layout='ego_only'` requires `width == height` for ego-only generation.")

        # Preprocess exo_video for IC-LoRA setup or ego-only CLIP image conditioning.
        if not isinstance(exo_video, torch.Tensor):
            # Truncate frames and convert PipelineImageInput to tensor and resize to exo dimensions
            exo_video_truncated = exo_video[:num_frames] if isinstance(exo_video, (list, tuple)) else exo_video
            if latent_layout == "exo_ego":
                exo_condition_width = width - height
            elif isinstance(exo_video_truncated, (list, tuple)) and len(exo_video_truncated) > 0:
                exo_condition_width = exo_video_truncated[0].size[0]
            else:
                exo_condition_width = 784
            exo_video_processed = self.video_processor.preprocess(
                exo_video_truncated, height=height, width=exo_condition_width
            ).to(device, dtype=torch.float32)
        else:
            exo_video_processed = exo_video.to(device, dtype=torch.float32)

        if latent_layout == "exo_ego":
            # Setup IC-LoRA latent at the beginning.
            self._setup_ic_lora_latent(
                exo_video=exo_video_processed,
                generator=generator,
                device=self._execution_device,
                height=height,
                width=width, # didn't used
                num_frames=num_frames,
                batch_size=1,
                num_videos_per_prompt=num_videos_per_prompt
            )
        else:
            self._shared_latent_exo_randn = None

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            negative_prompt,
            exo_video,
            ego_prior_video,
            hand_prior_video,
            height,
            width,
            prompt_embeds,
            negative_prompt_embeds,
            image_embeds,
            callback_on_step_end_tensor_inputs,
        )

        if num_frames % self.vae_scale_factor_temporal != 1:
            logger.warning(
                f"`num_frames - 1` has to be divisible by {self.vae_scale_factor_temporal}. Rounding to the nearest number."
            )
            num_frames = num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
        num_frames = max(num_frames, 1)

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        # 3. Encode input prompt
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=self.do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )

        # Encode image embedding
        transformer_dtype = get_transformer_forward_dtype(self.transformer)
        prompt_embeds = prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

        exo_ca_region_embeds = None
        exo_ca_patch_mask = None
        exo_ca_ego_embeds = None
        if exo_ca_mode != "none":
            exo_ca_image_embeds, exo_ca_region_embeds, exo_ca_patch_mask = self.encode_exo_ca_image(
                exo_video_processed,
                object_mask_video,
                device,
            )
            if exo_ca_include_ego_tokens:
                if self._shared_latent_exo_randn is None:
                    raise ValueError("`exo_ca_include_ego_tokens` requires initialized exo_ego random latent.")
                ego_latent_width = self._shared_latent_exo_randn.shape[-2]
                random_ego_latent = self._shared_latent_exo_randn[..., -ego_latent_width:]
                exo_ca_ego_embeds = self.encode_none_style_latent_first_frame(random_ego_latent)
            if image_embeds is None:
                image_embeds = exo_ca_image_embeds
        elif image_embeds is None:
            image_condition_input = exo_video_processed if latent_layout == "ego_only" else exo_video
            if last_image is None:
                image_embeds = self.encode_image(image_condition_input, device)
            else:
                image_embeds = self.encode_image([image_condition_input, last_image], device)
        image_embeds = image_embeds.repeat(batch_size, 1, 1)
        image_embeds = image_embeds.to(transformer_dtype)
        if exo_ca_region_embeds is not None:
            exo_ca_region_embeds = exo_ca_region_embeds.repeat(batch_size, 1, 1).to(transformer_dtype)
            exo_ca_patch_mask = exo_ca_patch_mask.repeat(batch_size, 1).to(device)
        if exo_ca_ego_embeds is not None:
            exo_ca_ego_embeds = exo_ca_ego_embeds.repeat(batch_size, 1, 1).to(transformer_dtype)

        # 4. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 5. Prepare latent variables
        num_channels_latents = self.vae.config.z_dim

        # Preprocess ego_prior_video with proper resizing
        if not isinstance(ego_prior_video, torch.Tensor):
            # Truncate frames and convert PipelineImageInput to tensor and resize to ego dimensions
            ego_prior_video_truncated = ego_prior_video[:num_frames] if isinstance(ego_prior_video, (list, tuple)) else ego_prior_video
            ego_prior_video = self.video_processor.preprocess(ego_prior_video_truncated, height=height, width=height).to(device, dtype=torch.float32)
        else:
            ego_prior_video = ego_prior_video.to(device, dtype=torch.float32)

        if last_image is not None:
            last_image = self.video_processor.preprocess(last_image, height=height, width=width).to(
                device, dtype=torch.float32
            )
        # Calculate individual widths from total width.
        exo_width = 0 if latent_layout == "ego_only" else width - height
        ego_width = height

        latents, condition, (exo_latent_width, ego_latent_width) = self.prepare_latents(
            ego_prior_video,
            batch_size * num_videos_per_prompt,
            num_channels_latents,
            height,
            exo_width,
            ego_width,
            num_frames,
            torch.float32,
            device,
            generator,
            latents,
            last_image,
            latent_layout,
        )

        hand_prior_latents = None
        hand_prior_pixels = None
        hand_prior_mask = None
        hoi_prior_mask = None
        if hand_prior_encode_mode == "vae_patch":
            hand_prior_latents = self.prepare_hand_prior_latents(
                hand_prior_video=hand_prior_video,
                batch_size=batch_size * num_videos_per_prompt,
                height=height,
                num_frames=num_frames,
                device=device,
                dtype=transformer_dtype,
            )
        elif hand_prior_encode_mode in {"prior_adapter", "rgb_adapter"}:
            hand_prior_pixels, hand_prior_mask = self.prepare_hand_prior_pixels(
                hand_prior_video=hand_prior_video,
                batch_size=batch_size * num_videos_per_prompt,
                height=height,
                num_frames=num_frames,
                device=device,
                dtype=transformer_dtype,
            )
            hoi_prior, hoi_prior_mask = self.prepare_hoi_prior(
                hoi_prior=hoi_prior,
                batch_size=batch_size * num_videos_per_prompt,
                num_frames=num_frames,
                height=height,
                device=device,
                dtype=transformer_dtype,
            )

        # 6. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                latent_model_input = torch.cat([latents, condition], dim=1).to(transformer_dtype)
                timestep = t.expand(latents.shape[0])

                model_inputs = dict(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states_image=image_embeds,
                    encoder_hidden_states_exo_ca=exo_ca_region_embeds,
                    encoder_hidden_states_exo_ca_ego=exo_ca_ego_embeds,
                    exo_ca_patch_mask=exo_ca_patch_mask,
                    exo_ca_mode=exo_ca_mode,
                    exo_ca_full_token_mode=exo_ca_full_token_mode,
                    exo_ca_env_scale=exo_ca_env_scale,
                    exo_ca_obj_scale=exo_ca_obj_scale,
                    exo_ca_full_scale=exo_ca_full_scale,
                    exo_ca_ego_scale=exo_ca_ego_scale,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                    hand_prior_latents=hand_prior_latents,
                    hand_prior_pixels=hand_prior_pixels,
                    hand_prior_mask=hand_prior_mask,
                    hoi_prior=hoi_prior,
                    hoi_prior_mask=hoi_prior_mask,
                    hand_prior_encode_mode=hand_prior_encode_mode,
                    hand_prior_scale=hand_prior_scale,
                    rope_ego_x_offset=rope_ego_x_offset,
                    cross_attn_text_only=cross_attn_text_only,
                )
                noise_pred = self.transformer(encoder_hidden_states=prompt_embeds, **model_inputs)[0]
                if self.do_classifier_free_guidance:
                    noise_uncond = self.transformer(
                        encoder_hidden_states=negative_prompt_embeds, **model_inputs
                    )[0]
                    noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

                # Set exo region (left part) of noise_pred to 0 to prevent exo latents from being updated.
                if latent_layout == "exo_ego":
                    noise_pred[:, :, :, :, :-ego_latent_width] = 0.0

                # compute the previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()


        self._current_timestep = None

        if output_type != "latent":
            # Exo conditions denoising only. The Ego-only layout has a zero Exo offset.
            latents = latents[..., exo_latent_width:].to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            video = self.vae.decode(latents, return_dict=False)[0]
            # Crop in pixel space after decoding [batch, channels, frames, height, width].
            video = video[..., EGO_PAD_ROWS:-EGO_PAD_ROWS, :]
            video = self.video_processor.postprocess_video(video, output_type=output_type)
        else:
            video = latents

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (video,)

        return WanPipelineOutput(frames=video)


Exo2EgoHOIPipeline = WanWidthConcatImageToVideoPipeline
