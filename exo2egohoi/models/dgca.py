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

"""Decomposed gated image cross-attention and compatible Wan attention processors."""

from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F

from diffusers.models.attention_processor import Attention


EXO_CA_NO_EGO_SCALE = 1.0 / 3.0
EXO_CA_WITH_EGO_SCALE = 0.25


def _resolve_exo_ca_scales(
    full_scale: Optional[float],
    env_scale: Optional[float],
    obj_scale: Optional[float],
    ego_scale: Optional[float],
    has_ego_branch: bool,
) -> Tuple[float, float, float, float]:
    if has_ego_branch:
        defaults = (EXO_CA_WITH_EGO_SCALE, EXO_CA_WITH_EGO_SCALE, EXO_CA_WITH_EGO_SCALE, EXO_CA_WITH_EGO_SCALE)
    else:
        defaults = (EXO_CA_NO_EGO_SCALE, EXO_CA_NO_EGO_SCALE, EXO_CA_NO_EGO_SCALE, 0.0)
    values = (full_scale, env_scale, obj_scale, ego_scale)
    return tuple(default if value is None else value for value, default in zip(values, defaults))


def _resolve_exo_ca_global_scales(
    full_scale: Optional[float],
    env_scale: Optional[float],
    obj_scale: Optional[float],
    ego_scale: Optional[float],
) -> Tuple[float, float, float]:
    default = 1.0 / 3.0
    env_value = default if env_scale is None else env_scale
    obj_value = default if obj_scale is None else obj_scale
    global_scale = (env_value + obj_value) * 0.5
    return (
        global_scale,
        default if full_scale is None else full_scale,
        default if ego_scale is None else ego_scale,
    )


class WanAttnProcessor2_0:
    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        exo_ca_mode: str = "none",
        exo_ca_scales: Optional[Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]] = None,
        exo_ca_gate: Optional[torch.Tensor] = None,
        exo_ca_ego_token_length: int = 0,
        exo_ca_full_token_mode: str = "original",
        exo_ca_patch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        has_encoder_hidden_states = encoder_hidden_states is not None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        encoder_hidden_states_img = None
        if has_encoder_hidden_states and attn.add_k_proj is not None:
            image_context_length = encoder_hidden_states.shape[1] - 512
            if image_context_length > 0:
                encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
                encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # for multi-head, dim2 to (num_heads, dim_head)
        query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

        if rotary_emb is not None:

            def apply_rotary_emb(hidden_states: torch.Tensor, freqs: torch.Tensor):
                dtype = torch.float32 if hidden_states.device.type == "mps" else torch.float64
                x_rotated = torch.view_as_complex(hidden_states.to(dtype).unflatten(3, (-1, 2)))
                x_out = torch.view_as_real(x_rotated * freqs).flatten(3, 4)
                return x_out.type_as(hidden_states)

            query = apply_rotary_emb(query, rotary_emb)
            key = apply_rotary_emb(key, rotary_emb)

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            def attend_image_tokens(image_tokens: torch.Tensor) -> torch.Tensor:
                key_img = attn.add_k_proj(image_tokens)
                key_img = attn.norm_added_k(key_img)
                value_img = attn.add_v_proj(image_tokens)

                key_img = key_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)
                value_img = value_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)

                image_states = F.scaled_dot_product_attention(
                    query, key_img, value_img, attn_mask=None, dropout_p=0.0, is_causal=False
                )
                image_states = image_states.transpose(1, 2).flatten(2, 3)
                return image_states.type_as(query)

            if exo_ca_mode in {"dual_fixed", "dual_gate"}:
                if encoder_hidden_states_img.shape[1] < 3:
                    raise ValueError(
                        f"`exo_ca_mode={exo_ca_mode}` expects [ENV_CLS, OBJ_CLS, FULL_IMAGE_TOKENS, ...], "
                        f"got {encoder_hidden_states_img.shape[1]} image tokens."
                    )
                if exo_ca_ego_token_length < 0:
                    raise ValueError(f"`exo_ca_ego_token_length` must be non-negative, got {exo_ca_ego_token_length}.")
                if exo_ca_ego_token_length > 0 and encoder_hidden_states_img.shape[1] <= 2 + exo_ca_ego_token_length:
                    raise ValueError(
                        "`exo_ca_ego_token_length` leaves no Exo full image tokens. "
                        f"Got image tokens {encoder_hidden_states_img.shape[1]} and ego length {exo_ca_ego_token_length}."
                    )
                if exo_ca_ego_token_length > 0:
                    exo_full_tokens = encoder_hidden_states_img[:, 2:-exo_ca_ego_token_length]
                    ego_tokens = encoder_hidden_states_img[:, -exo_ca_ego_token_length:]
                else:
                    exo_full_tokens = encoder_hidden_states_img[:, 2:]
                    ego_tokens = None

                if exo_ca_full_token_mode == "global_mask_reordered":
                    if exo_ca_mode != "dual_gate":
                        raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires dual_gate Exo CA.")
                    if ego_tokens is None:
                        raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires ego tokens.")
                    if exo_full_tokens.shape[1] < 2:
                        raise ValueError(
                            "`exo_ca_full_token_mode='global_mask_reordered'` expects [CLS, PATCH_TOKENS]. "
                            f"Got {exo_full_tokens.shape[1]} Exo full image tokens."
                        )
                    if exo_ca_patch_mask is None:
                        raise ValueError("`exo_ca_full_token_mode='global_mask_reordered'` requires `exo_ca_patch_mask`.")
                    patch_mask = exo_ca_patch_mask
                    if patch_mask.dim() == 1:
                        patch_mask = patch_mask.unsqueeze(0)
                    if patch_mask.shape[0] == 1 and exo_full_tokens.shape[0] > 1:
                        patch_mask = patch_mask.repeat(exo_full_tokens.shape[0], 1)
                    if patch_mask.shape[0] != exo_full_tokens.shape[0]:
                        raise ValueError(
                            "`exo_ca_patch_mask` batch size must match image-token batch size. "
                            f"Got mask batch {patch_mask.shape[0]} and image batch {exo_full_tokens.shape[0]}."
                        )

                    full_cls = exo_full_tokens[:, :1]
                    patch_tokens = exo_full_tokens[:, 1:]
                    if patch_mask.shape[1] != patch_tokens.shape[1]:
                        raise ValueError(
                            "`exo_ca_patch_mask` must match global_mask_reordered patch-token length. "
                            f"Got mask {patch_mask.shape[1]} and patch tokens {patch_tokens.shape[1]}."
                        )
                    patch_mask = patch_mask.to(device=patch_tokens.device, dtype=torch.bool)
                    reordered_patches = []
                    for sample_tokens, sample_mask in zip(patch_tokens, patch_mask):
                        reordered_patches.append(torch.cat([sample_tokens[sample_mask], sample_tokens[~sample_mask]], dim=0))

                    global_tokens = torch.cat(
                        [encoder_hidden_states_img[:, 1:2], encoder_hidden_states_img[:, 0:1]],
                        dim=1,
                    )
                    full_tokens = torch.cat([full_cls, torch.stack(reordered_patches, dim=0)], dim=1)
                    hidden_states_global = attend_image_tokens(global_tokens)
                    hidden_states_full = attend_image_tokens(full_tokens)
                    hidden_states_ego = attend_image_tokens(ego_tokens)

                    if exo_ca_gate is None:
                        raise ValueError("`exo_ca_mode='dual_gate'` requires materialized exo CA gate weights.")
                    gate = exo_ca_gate.to(device=query.device, dtype=query.dtype)
                    if gate.shape[0] != 3:
                        raise ValueError(
                            "`exo_ca_full_token_mode='global_mask_reordered'` expects a 3-value "
                            f"[GLOBAL, FULL, EGO] gate, got {tuple(gate.shape)}."
                        )
                    gate = torch.softmax(gate, dim=0)
                    hidden_states_img = (
                        hidden_states_global * gate[0]
                        + hidden_states_full * gate[1]
                        + hidden_states_ego * gate[2]
                    )
                else:
                    hidden_states_env = attend_image_tokens(encoder_hidden_states_img[:, 0:1])
                    hidden_states_obj = attend_image_tokens(encoder_hidden_states_img[:, 1:2])
                    hidden_states_full = attend_image_tokens(exo_full_tokens)
                    hidden_states_ego = attend_image_tokens(ego_tokens) if ego_tokens is not None else None
                    if exo_ca_mode == "dual_gate":
                        if exo_ca_gate is None:
                            raise ValueError("`exo_ca_mode='dual_gate'` requires materialized exo CA gate weights.")
                        gate = exo_ca_gate.to(device=query.device, dtype=query.dtype)
                        if gate.shape[0] != 4:
                            raise ValueError(f"`exo_ca_mode='dual_gate'` expects a 4-value gate, got {tuple(gate.shape)}.")
                        gate = torch.softmax(gate, dim=0)
                        hidden_states_img = (
                            hidden_states_full * gate[0]
                            + hidden_states_env * gate[1]
                            + hidden_states_obj * gate[2]
                        )
                        if hidden_states_ego is not None:
                            hidden_states_img = hidden_states_img + hidden_states_ego * gate[3]
                    else:
                        if exo_ca_scales is None:
                            exo_ca_scales = _resolve_exo_ca_scales(None, None, None, None, hidden_states_ego is not None)
                        full_scale, env_scale, obj_scale, ego_scale = exo_ca_scales
                        full_scale, env_scale, obj_scale, ego_scale = _resolve_exo_ca_scales(
                            full_scale, env_scale, obj_scale, ego_scale, hidden_states_ego is not None
                        )
                        hidden_states_img = (
                            hidden_states_full * full_scale
                            + hidden_states_env * env_scale
                            + hidden_states_obj * obj_scale
                        )
                        if hidden_states_ego is not None:
                            hidden_states_img = hidden_states_img + hidden_states_ego * ego_scale
            else:
                hidden_states_img = attend_image_tokens(encoder_hidden_states_img)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states


class SelfAttention(Attention):
    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        qk_norm: Optional[str] = None,
        eps: float = 1e-6,
        bias: bool = True,
        cross_attention_dim: Optional[int] = None,
        out_bias: bool = True,
        processor: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(
            query_dim=query_dim,
            heads=heads,
            dim_head=dim_head,
            cross_attention_dim=cross_attention_dim,
            qk_norm=qk_norm,
            eps=eps,
            bias=bias,
            out_bias=out_bias,
            processor=processor,
            **kwargs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return super().forward(hidden_states=hidden_states, rotary_emb=rotary_emb)


class CrossAttention(Attention):
    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        qk_norm: Optional[str] = None,
        eps: float = 1e-6,
        bias: bool = True,
        cross_attention_dim: Optional[int] = None,
        out_bias: bool = True,
        added_kv_proj_dim: Optional[int] = None,
        added_proj_bias: bool = True,
        processor: Optional[Any] = None,
        **kwargs,
    ):
        super().__init__(
            query_dim=query_dim,
            heads=heads,
            dim_head=dim_head,
            cross_attention_dim=cross_attention_dim,
            qk_norm=qk_norm,
            eps=eps,
            bias=bias,
            out_bias=out_bias,
            added_kv_proj_dim=added_kv_proj_dim,
            added_proj_bias=added_proj_bias,
            processor=processor,
            **kwargs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        exo_ca_mode: str = "none",
        exo_ca_scales: Optional[Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]] = None,
        exo_ca_gate: Optional[torch.Tensor] = None,
        exo_ca_ego_token_length: int = 0,
        exo_ca_full_token_mode: str = "original",
        exo_ca_patch_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return super().forward(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=None,
            exo_ca_mode=exo_ca_mode,
            exo_ca_scales=exo_ca_scales,
            exo_ca_gate=exo_ca_gate,
            exo_ca_ego_token_length=exo_ca_ego_token_length,
            exo_ca_full_token_mode=exo_ca_full_token_mode,
            exo_ca_patch_mask=exo_ca_patch_mask,
        )
