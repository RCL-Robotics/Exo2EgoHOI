# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wan video DiT with HOI residual conditioning and gated cross-attention."""

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models.attention import FeedForward
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import PixArtAlphaTextProjection, TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers

from .dgca import (
    CrossAttention,
    SelfAttention,
    WanAttnProcessor2_0,
    _resolve_exo_ca_global_scales,
    _resolve_exo_ca_scales,
)
from .hoi_adapter import PriorAdapter, inject_prior_tokens

logger = logging.get_logger(__name__)


class WanImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, pos_embed_seq_len=None):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn="gelu")
        self.norm2 = FP32LayerNorm(out_features)
        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(-1, 2 * seq_len, embed_dim)
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        return self.project(encoder_hidden_states_image)

    def project(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        ff_dtype = next(iter(self.ff.parameters())).dtype
        hidden_states = self.norm1(encoder_hidden_states_image)
        if hidden_states.dtype != ff_dtype and ff_dtype != torch.int8:
            hidden_states = hidden_states.to(ff_dtype)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        if hidden_states.dtype != ff_dtype and ff_dtype != torch.int8:
            hidden_states = hidden_states.to(ff_dtype)
        return hidden_states


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        image_embed_dim: Optional[int] = None,
        pos_embed_seq_len: Optional[int] = None,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len)

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
    ):
        timestep = self.timesteps_proj(timestep)

        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep)
        time_proj_dtype = self.time_proj.weight.dtype
        if temb.dtype != time_proj_dtype and time_proj_dtype != torch.int8:
            temb = temb.to(time_proj_dtype)
        timestep_proj = self.time_proj(self.act_fn(temb))

        text_embedder_dtype = next(iter(self.text_embedder.parameters())).dtype
        if encoder_hidden_states.dtype != text_embedder_dtype and text_embedder_dtype != torch.int8:
            encoder_hidden_states = encoder_hidden_states.to(text_embedder_dtype)
        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            image_embedder_dtype = next(iter(self.image_embedder.parameters())).dtype
            if encoder_hidden_states_image.dtype != image_embedder_dtype and image_embedder_dtype != torch.int8:
                encoder_hidden_states_image = encoder_hidden_states_image.to(image_embedder_dtype)
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self, attention_head_dim: int, patch_size: Tuple[int, int, int], max_seq_len: int, theta: float = 10000.0
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len

        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim

        freqs = []
        freqs_dtype = torch.float32 if torch.backends.mps.is_available() else torch.float64
        for dim in [t_dim, h_dim, w_dim]:
            freq = get_1d_rotary_pos_embed(
                dim, max_seq_len, theta, use_real=False, repeat_interleave_real=False, freqs_dtype=freqs_dtype
            )
            freqs.append(freq)
        self.freqs = torch.cat(freqs, dim=1)

    def forward(self, hidden_states: torch.Tensor, ego_x_offset: Optional[int] = None) -> torch.Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w

        freqs = self.freqs.to(hidden_states.device)
        freqs = freqs.split_with_sizes(
            [
                self.attention_head_dim // 2 - 2 * (self.attention_head_dim // 6),
                self.attention_head_dim // 6,
                self.attention_head_dim // 6,
            ],
            dim=1,
        )

        freqs_f = freqs[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_h = freqs[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        if ego_x_offset is None:
            freqs_w = freqs[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        else:
            if width <= height:
                raise ValueError("`ego_x_offset` is only valid for exo_ego layouts where width > height.")
            ego_ppw = height // p_w
            exo_ppw = ppw - ego_ppw
            if exo_ppw <= 0 or ego_ppw <= 0:
                raise ValueError(
                    f"Invalid Exo/Ego token split for disjoint RoPE: exo={exo_ppw}, ego={ego_ppw}."
                )
            if ego_x_offset <= exo_ppw:
                raise ValueError(
                    f"`ego_x_offset` must be greater than Exo token width {exo_ppw}; got {ego_x_offset}."
                )
            if ego_x_offset + ego_ppw > self.max_seq_len:
                raise ValueError(
                    f"`ego_x_offset + ego_token_width` must be <= rope max sequence length {self.max_seq_len}; "
                    f"got {ego_x_offset} + {ego_ppw}."
                )
            w_indices = torch.cat(
                [
                    torch.arange(exo_ppw, device=hidden_states.device),
                    torch.arange(ego_x_offset, ego_x_offset + ego_ppw, device=hidden_states.device),
                ]
            )
            freqs_w = freqs[2][w_indices].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        freqs = torch.cat([freqs_f, freqs_h, freqs_w], dim=-1).reshape(1, 1, ppf * pph * ppw, -1)
        return freqs


class WanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
    ):
        super().__init__()

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = SelfAttention(
            query_dim=dim,
            heads=num_heads,
            kv_heads=num_heads,
            dim_head=dim // num_heads,
            qk_norm=qk_norm,
            eps=eps,
            bias=True,
            cross_attention_dim=None,
            out_bias=True,
            processor=WanAttnProcessor2_0(),
        )

        # 2. Cross-attention
        self.attn2 = CrossAttention(
            query_dim=dim,
            heads=num_heads,
            kv_heads=num_heads,
            dim_head=dim // num_heads,
            qk_norm=qk_norm,
            eps=eps,
            bias=True,
            cross_attention_dim=None,
            out_bias=True,
            added_kv_proj_dim=added_kv_proj_dim,
            added_proj_bias=True,
            processor=WanAttnProcessor2_0(),
        )
        self.norm2 = FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        exo_ca_mode: str = "none",
        exo_ca_scales: Optional[Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]] = None,
        exo_ca_gate: Optional[torch.Tensor] = None,
        exo_ca_ego_token_length: int = 0,
        exo_ca_full_token_mode: str = "original",
        exo_ca_patch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
            self.scale_shift_table + temb.float()
        ).chunk(6, dim=1)
        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
        attn_output = self.attn1(hidden_states=norm_hidden_states, rotary_emb=rotary_emb)
        hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            exo_ca_mode=exo_ca_mode,
            exo_ca_scales=exo_ca_scales,
            exo_ca_gate=exo_ca_gate,
            exo_ca_ego_token_length=exo_ca_ego_token_length,
            exo_ca_full_token_mode=exo_ca_full_token_mode,
            exo_ca_patch_mask=exo_ca_patch_mask,
        )
        hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
            hidden_states
        )
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)

        return hidden_states


class Exo2EgoHOITransformer(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin):
    """Wan video transformer with a dual-branch HOI adapter and gated image attention."""

    _skip_layerwise_casting_patterns = ["patch_embedding", "condition_embedder", "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", "scale_shift_table", "norm1", "norm2", "norm3"]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _keys_to_ignore_on_load_missing = ["prior_adapter", "hand_prior_rgb_adapter"]

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
        hand_prior_adapter_hidden_dim: int = 128,
        hoi_prior_channels: int = 8,
    ) -> None:
        super().__init__()

        if hoi_prior_channels <= 0:
            raise ValueError(f"`hoi_prior_channels` must be positive, got {hoi_prior_channels}.")
        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels

        # 1. Patch & position embedding
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)
        # Keep the legacy config field, but the dual adapter uses 16 channels as specified by HKE.
        del hand_prior_adapter_hidden_dim
        self.prior_adapter = PriorAdapter(
            embed_dim=inner_dim,
            patch_size=patch_size,
            hidden_channels=16,
            hoi_channels=hoi_prior_channels,
        )

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim, ffn_dim, num_attention_heads, qk_norm, cross_attn_norm, eps, added_kv_proj_dim
                )
                for _ in range(num_layers)
            ]
        )

        # 4. Output norm & projection
        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)

        self.exo_ca_gate = None

    def materialize_exo_ca_gate(
        self,
        full_scale: Optional[float] = None,
        env_scale: Optional[float] = None,
        obj_scale: Optional[float] = None,
        ego_scale: Optional[float] = None,
        include_ego_tokens: bool = False,
        exo_ca_full_token_mode: str = "original",
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if self.exo_ca_gate is not None:
            return
        ref_weight = self.patch_embedding.weight
        gate_device = device if device is not None else ref_weight.device
        gate_dtype = dtype if dtype is not None else ref_weight.dtype
        if exo_ca_full_token_mode == "global_mask_reordered":
            if not include_ego_tokens:
                raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires ego tokens.")
            gate_values = _resolve_exo_ca_global_scales(full_scale, env_scale, obj_scale, ego_scale)
        elif exo_ca_full_token_mode in {"original", "mask_reordered"}:
            gate_values = _resolve_exo_ca_scales(full_scale, env_scale, obj_scale, ego_scale, include_ego_tokens)
        else:
            raise ValueError(f"Invalid exo_ca_full_token_mode: {exo_ca_full_token_mode!r}")
        gate = torch.tensor(gate_values, device=gate_device, dtype=gate_dtype)
        gate = gate.unsqueeze(0).repeat(len(self.blocks), 1)
        self.exo_ca_gate = nn.Parameter(gate)

    @staticmethod
    def _reorder_full_image_tokens_by_mask(
        encoder_hidden_states_image: torch.Tensor,
        exo_ca_patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        if exo_ca_patch_mask.dim() == 1:
            exo_ca_patch_mask = exo_ca_patch_mask.unsqueeze(0)
        if exo_ca_patch_mask.shape[0] == 1 and encoder_hidden_states_image.shape[0] > 1:
            exo_ca_patch_mask = exo_ca_patch_mask.repeat(encoder_hidden_states_image.shape[0], 1)
        if exo_ca_patch_mask.shape[0] != encoder_hidden_states_image.shape[0]:
            raise ValueError(
                "`exo_ca_patch_mask` batch size must match image-token batch size. "
                f"Got mask batch {exo_ca_patch_mask.shape[0]} and image batch {encoder_hidden_states_image.shape[0]}."
            )
        if encoder_hidden_states_image.shape[1] != exo_ca_patch_mask.shape[1] + 1:
            raise ValueError(
                "`exo_ca_patch_mask` must match image patch-token length. "
                f"Got image tokens {encoder_hidden_states_image.shape[1]} and mask {exo_ca_patch_mask.shape[1]}."
            )
        patch_mask = exo_ca_patch_mask.to(device=encoder_hidden_states_image.device, dtype=torch.bool)
        cls_token = encoder_hidden_states_image[:, :1]
        patch_tokens = encoder_hidden_states_image[:, 1:]
        reordered = []
        for sample_tokens, sample_mask in zip(patch_tokens, patch_mask):
            reordered.append(torch.cat([sample_tokens[sample_mask], sample_tokens[~sample_mask]], dim=0))
        return torch.cat([cls_token, torch.stack(reordered, dim=0)], dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        encoder_hidden_states_exo_ca: Optional[torch.Tensor] = None,
        encoder_hidden_states_exo_ca_ego: Optional[torch.Tensor] = None,
        exo_ca_patch_mask: Optional[torch.Tensor] = None,
        exo_ca_mode: str = "none",
        exo_ca_full_token_mode: str = "original",
        exo_ca_env_scale: Optional[float] = None,
        exo_ca_obj_scale: Optional[float] = None,
        exo_ca_full_scale: Optional[float] = None,
        exo_ca_ego_scale: Optional[float] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        hand_prior_latents: Optional[torch.Tensor] = None,
        hand_prior_pixels: Optional[torch.Tensor] = None,
        hand_prior_mask: Optional[torch.Tensor] = None,
        hoi_prior: Optional[torch.Tensor] = None,
        hoi_prior_mask: Optional[torch.Tensor] = None,
        hand_prior_encode_mode: str = "vae_patch",
        hand_prior_scale: float = 1.0,
        rope_ego_x_offset: Optional[int] = None,
        cross_attn_text_only: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w


        rotary_emb = self.rope(hidden_states, ego_x_offset=rope_ego_x_offset)
        patch_dtype = self.patch_embedding.weight.dtype
        input_hidden_states = hidden_states.to(dtype=patch_dtype)
        hidden_states = self.patch_embedding(input_hidden_states)

        if hand_prior_encode_mode not in {"vae_patch", "prior_adapter", "rgb_adapter"}:
            raise ValueError(
                "`hand_prior_encode_mode` must be 'vae_patch' or 'prior_adapter' "
                f"('rgb_adapter' is a deprecated alias), got {hand_prior_encode_mode!r}."
            )

        if hand_prior_encode_mode == "vae_patch" and hand_prior_latents is not None and hand_prior_scale != 0.0:
            if hand_prior_latents.dim() == 4:
                hand_prior_latents = hand_prior_latents.unsqueeze(0)
            if hand_prior_latents.dim() != 5:
                raise ValueError(
                    f"`hand_prior_latents` must be 4D or 5D, got shape {tuple(hand_prior_latents.shape)}."
                )

            hand_prior_latents = hand_prior_latents.to(device=input_hidden_states.device, dtype=input_hidden_states.dtype)
            if hand_prior_latents.shape[0] == 1 and batch_size > 1:
                hand_prior_latents = hand_prior_latents.repeat(batch_size, 1, 1, 1, 1)
            elif hand_prior_latents.shape[0] != batch_size:
                raise ValueError(
                    f"Hand prior batch size {hand_prior_latents.shape[0]} does not match hidden_states batch size {batch_size}."
                )

            hand_channels, hand_frames, hand_height, hand_width = hand_prior_latents.shape[1:]
            if hand_channels > num_channels:
                raise ValueError(
                    f"Hand prior has {hand_channels} channels, but transformer input only has {num_channels} channels."
                )
            if (hand_frames, hand_height) != (num_frames, height):
                raise ValueError(
                    f"Hand prior latent temporal/spatial shape {(hand_frames, hand_height)} does not match "
                    f"transformer input {(num_frames, height)}."
                )
            if hand_width > width:
                raise ValueError(
                    f"Hand prior latent width {hand_width} is larger than transformer input width {width}."
                )

            hand_prior_input = torch.zeros_like(input_hidden_states)
            # The transformer input is [latent/noisy_latent, mask, latent_condition];
            # place the hand prior on the ego-prior condition channels.
            hand_prior_input[:, -hand_channels:, :, :, -hand_width:] = hand_prior_latents
            hand_tokens = F.conv3d(
                hand_prior_input,
                self.patch_embedding.weight,
                bias=None,
                stride=self.patch_embedding.stride,
                padding=self.patch_embedding.padding,
                dilation=self.patch_embedding.dilation,
                groups=self.patch_embedding.groups,
            )
            hidden_states = hidden_states + hand_tokens.to(dtype=hidden_states.dtype) * hand_prior_scale

        if (
            hand_prior_encode_mode in {"prior_adapter", "rgb_adapter"}
            and hand_prior_pixels is not None
            and hoi_prior is not None
            and hand_prior_scale != 0.0
        ):
            if hand_prior_pixels.dim() == 4:
                hand_prior_pixels = hand_prior_pixels.unsqueeze(0)
            if hand_prior_pixels.dim() != 5:
                raise ValueError(
                    f"`hand_prior_pixels` must be 4D or 5D, got shape {tuple(hand_prior_pixels.shape)}."
                )
            hand_prior_adapter_dtype = next(iter(self.prior_adapter.parameters())).dtype
            hand_prior_pixels = hand_prior_pixels.to(
                device=input_hidden_states.device,
                dtype=hand_prior_adapter_dtype,
            )
            if hand_prior_pixels.shape[0] == 1 and batch_size > 1:
                hand_prior_pixels = hand_prior_pixels.repeat(batch_size, 1, 1, 1, 1)
            elif hand_prior_pixels.shape[0] != batch_size:
                raise ValueError(
                    f"Hand prior pixel batch size {hand_prior_pixels.shape[0]} does not match "
                    f"hidden_states batch size {batch_size}."
                )

            ego_latent_width = height
            if hoi_prior.dim() == 4:
                hoi_prior = hoi_prior.unsqueeze(0)
            if hoi_prior.dim() != 5:
                raise ValueError(f"`hoi_prior` must be 4D or 5D, got shape {tuple(hoi_prior.shape)}.")
            hoi_prior = hoi_prior.to(device=input_hidden_states.device, dtype=hand_prior_adapter_dtype)
            if hoi_prior.shape[0] == 1 and batch_size > 1:
                hoi_prior = hoi_prior.repeat(batch_size, 1, 1, 1, 1)
            elif hoi_prior.shape[0] != batch_size:
                raise ValueError(
                    f"HOI prior batch size {hoi_prior.shape[0]} does not match hidden_states batch size {batch_size}."
                )

            hand_tokens = self.prior_adapter(
                hand_prior_pixels,
                hoi_prior,
                target_latent_shape=(num_frames, height, ego_latent_width),
            ).to(dtype=hidden_states.dtype)
            expected_grid = (post_patch_num_frames, post_patch_height)
            if hand_tokens.shape[2:4] != expected_grid:
                raise ValueError(
                    f"RGB adapter token grid {tuple(hand_tokens.shape[2:4])} does not match "
                    f"expected temporal/height grid {expected_grid}."
                )
            if hand_tokens.shape[-1] > post_patch_width:
                raise ValueError(
                    f"RGB adapter token width {hand_tokens.shape[-1]} is larger than transformer token width "
                    f"{post_patch_width}."
                )

            if hand_prior_mask is not None:
                hand_prior_mask = hand_prior_mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
                if hand_prior_mask.dim() == 0:
                    hand_prior_mask = hand_prior_mask.view(1)
                if hand_prior_mask.shape[0] == 1 and batch_size > 1:
                    hand_prior_mask = hand_prior_mask.repeat(batch_size)
                elif hand_prior_mask.shape[0] != batch_size:
                    raise ValueError(
                        f"Hand prior mask batch size {hand_prior_mask.shape[0]} does not match "
                        f"hidden_states batch size {batch_size}."
                    )
                hand_tokens = hand_tokens * hand_prior_mask.view(batch_size, 1, 1, 1, 1)

            if hoi_prior_mask is not None:
                hoi_prior_mask = hoi_prior_mask.to(device=hidden_states.device, dtype=hidden_states.dtype)
                if hoi_prior_mask.dim() == 0:
                    hoi_prior_mask = hoi_prior_mask.view(1)
                if hoi_prior_mask.shape[0] == 1 and batch_size > 1:
                    hoi_prior_mask = hoi_prior_mask.repeat(batch_size)
                elif hoi_prior_mask.shape[0] != batch_size:
                    raise ValueError(
                        f"HOI prior mask batch size {hoi_prior_mask.shape[0]} does not match "
                        f"hidden_states batch size {batch_size}."
                    )
                hand_tokens = hand_tokens * hoi_prior_mask.view(batch_size, 1, 1, 1, 1)

            hidden_states = inject_prior_tokens(hidden_states, hand_tokens, hand_prior_scale)

        hidden_states = hidden_states.flatten(2).transpose(1, 2)

        cross_attn_image_states = None if cross_attn_text_only else encoder_hidden_states_image
        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, cross_attn_image_states
        )
        timestep_proj = timestep_proj.unflatten(1, (6, -1))

        exo_ca_ego_token_length = 0
        if encoder_hidden_states_image is not None:
            if exo_ca_mode != "none":
                if encoder_hidden_states_exo_ca is None:
                    raise ValueError(f"`exo_ca_mode={exo_ca_mode}` requires `encoder_hidden_states_exo_ca`.")
                image_embedder = self.condition_embedder.image_embedder
                if image_embedder is None:
                    raise ValueError("Exo CA requires an image embedder.")
                encoder_hidden_states_exo_ca = encoder_hidden_states_exo_ca.to(
                    device=encoder_hidden_states_image.device,
                    dtype=encoder_hidden_states_image.dtype,
                )
                encoder_hidden_states_exo_ca = image_embedder.project(encoder_hidden_states_exo_ca)
                if encoder_hidden_states_exo_ca_ego is not None:
                    encoder_hidden_states_exo_ca_ego = encoder_hidden_states_exo_ca_ego.to(
                        device=encoder_hidden_states_image.device,
                        dtype=encoder_hidden_states_image.dtype,
                    )
                    encoder_hidden_states_exo_ca_ego = image_embedder.project(encoder_hidden_states_exo_ca_ego)
                    exo_ca_ego_token_length = encoder_hidden_states_exo_ca_ego.shape[1]
                if exo_ca_full_token_mode == "mask_reordered":
                    if exo_ca_patch_mask is None:
                        raise ValueError("`exo_ca_full_token_mode='mask_reordered'` requires `exo_ca_patch_mask`.")
                    encoder_hidden_states_image = self._reorder_full_image_tokens_by_mask(
                        encoder_hidden_states_image,
                        exo_ca_patch_mask,
                    )
                elif exo_ca_full_token_mode == "global_mask_reordered":
                    if exo_ca_mode != "dual_gate":
                        raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires `exo_ca_mode='dual_gate'.")
                    if encoder_hidden_states_exo_ca_ego is None:
                        raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires ego tokens.")
                    if exo_ca_patch_mask is None:
                        raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires `exo_ca_patch_mask`.")
                elif exo_ca_full_token_mode != "original":
                    raise ValueError(f"Invalid exo_ca_full_token_mode: {exo_ca_full_token_mode!r}")
                image_context_chunks = [encoder_hidden_states_exo_ca, encoder_hidden_states_image]
                if encoder_hidden_states_exo_ca_ego is not None:
                    image_context_chunks.append(encoder_hidden_states_exo_ca_ego)
                encoder_hidden_states_image = torch.cat(image_context_chunks, dim=1)
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        # 4. Transformer blocks
        exo_ca_scales = _resolve_exo_ca_scales(
            exo_ca_full_scale,
            exo_ca_env_scale,
            exo_ca_obj_scale,
            exo_ca_ego_scale,
            exo_ca_ego_token_length > 0,
        )
        if exo_ca_mode == "dual_gate" and self.exo_ca_gate is None:
            self.materialize_exo_ca_gate(
                full_scale=exo_ca_full_scale,
                env_scale=exo_ca_env_scale,
                obj_scale=exo_ca_obj_scale,
                ego_scale=exo_ca_ego_scale,
                include_ego_tokens=exo_ca_ego_token_length > 0,
                exo_ca_full_token_mode=exo_ca_full_token_mode,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        if exo_ca_mode == "dual_gate" and self.exo_ca_gate is not None:
            expected_gate_width = 3 if exo_ca_full_token_mode == "global_mask_reordered" else 4
            if self.exo_ca_gate.shape[1] != expected_gate_width:
                raise ValueError(
                    f"`exo_ca_full_token_mode={exo_ca_full_token_mode}` expects Exo CA gate width "
                    f"{expected_gate_width}, got {self.exo_ca_gate.shape[1]}."
                )
        for index, block in enumerate(self.blocks):
            gate = self.exo_ca_gate[index] if exo_ca_mode == "dual_gate" else None
            hidden_states = block(
                hidden_states, encoder_hidden_states, timestep_proj, rotary_emb,
                exo_ca_mode=exo_ca_mode, exo_ca_scales=exo_ca_scales, exo_ca_gate=gate,
                exo_ca_ego_token_length=exo_ca_ego_token_length,
                exo_ca_full_token_mode=exo_ca_full_token_mode, exo_ca_patch_mask=exo_ca_patch_mask,
            )

        # 5. Output norm, projection & unpatchify
        shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

        # Move the shift and scale tensors to the same device as hidden_states.
        # When using multi-GPU inference via accelerate these will be on the
        # first device rather than the last device, which hidden_states ends up
        # on.
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
