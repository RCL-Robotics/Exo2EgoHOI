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

"""Dual-branch HOI residual encoder and target-token residual injection."""

from typing import Tuple

import torch
import torch.nn as nn


class PriorBranch(nn.Module):
    """Pixel-space prior encoder shared in structure, but not weights."""

    def __init__(self, in_channels: int, hidden_channels: int = 16):
        super().__init__()
        layers = []
        strides = ((1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 2, 2), (2, 2, 2), (2, 2, 2))
        for index, stride in enumerate(strides):
            layers.extend(
                [
                    nn.Conv3d(
                        in_channels if index == 0 else hidden_channels,
                        hidden_channels,
                        kernel_size=(3, 3, 3),
                        stride=stride,
                        padding=(1, 1, 1),
                    ),
                    nn.SiLU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)

    def reset_parameters(self) -> None:
        for module in self.encoder:
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encoder(inputs)



class PriorAdapter(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        patch_size: Tuple[int, int, int],
        hidden_channels: int = 16,
        hoi_channels: int = 8,
    ):
        super().__init__()
        if tuple(patch_size) != (1, 2, 2):
            raise ValueError(f"PriorAdapter expects patch_size=(1, 2, 2), got {tuple(patch_size)}.")

        self.hand_branch = PriorBranch(3, hidden_channels)
        self.hoi_branch = PriorBranch(hoi_channels, hidden_channels)
        self.fusion = nn.Conv3d(hidden_channels * 2, hidden_channels, kernel_size=1)
        self.patchifier = nn.Conv3d(
            hidden_channels,
            embed_dim,
            kernel_size=(1, 2, 2),
            stride=(1, 2, 2),
            padding=(0, 0, 0),
        )
        self.gamma = nn.Parameter(torch.ones(1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.gamma)
        self.hand_branch.reset_parameters()
        self.hoi_branch.reset_parameters()
        nn.init.kaiming_normal_(self.fusion.weight, nonlinearity="linear")
        if self.fusion.bias is not None:
            nn.init.zeros_(self.fusion.bias)
        nn.init.zeros_(self.patchifier.weight)
        nn.init.zeros_(self.patchifier.bias)

    @staticmethod
    def _channel_first(inputs: torch.Tensor, channels: int, name: str) -> torch.Tensor:
        if inputs.dim() == 4:
            inputs = inputs.unsqueeze(0)
        if inputs.dim() != 5:
            raise ValueError(f"`{name}` must be 4D or 5D, got shape {tuple(inputs.shape)}.")
        if inputs.shape[1] != channels and inputs.shape[2] == channels:
            inputs = inputs.permute(0, 2, 1, 3, 4).contiguous()
        if inputs.shape[1] != channels:
            raise ValueError(f"`{name}` must have {channels} channels, got {inputs.shape[1]}.")
        return inputs

    def forward(
        self,
        hand_prior_pixels: torch.Tensor,
        hoi_prior: torch.Tensor,
        target_latent_shape: Tuple[int, int, int],
    ) -> torch.Tensor:
        hand_prior_pixels = self._channel_first(hand_prior_pixels, 3, "hand_prior_pixels")
        hoi_prior = self._channel_first(hoi_prior, self.hoi_branch.encoder[0].in_channels, "hoi_prior")
        if hand_prior_pixels.shape[0] != hoi_prior.shape[0] or hand_prior_pixels.shape[2:] != hoi_prior.shape[2:]:
            raise ValueError(
                "Hand and HOI priors must have matching batch/temporal/spatial shapes, got "
                f"{tuple(hand_prior_pixels.shape)} and {tuple(hoi_prior.shape)}."
            )

        adapter_dtype = self.patchifier.weight.dtype
        hand_prior_pixels = hand_prior_pixels.to(dtype=adapter_dtype)
        hoi_prior = hoi_prior.to(device=hand_prior_pixels.device, dtype=adapter_dtype)
        hand_features = self.hand_branch(hand_prior_pixels)
        hoi_features = self.hoi_branch(hoi_prior)
        if hand_features.shape != hoi_features.shape:
            raise ValueError(
                f"Prior branch shapes do not match: hand={tuple(hand_features.shape)}, hoi={tuple(hoi_features.shape)}."
            )
        features = self.fusion(torch.cat([hand_features, hoi_features], dim=1))
        if tuple(features.shape[2:]) != tuple(target_latent_shape):
            raise ValueError(
                f"PriorAdapter expected pre-patch grid {tuple(target_latent_shape)}, "
                f"got {tuple(features.shape[2:])}. Check hand prior frame count and resolution."
            )
        return self.gamma * self.patchifier(features)



def inject_prior_tokens(
    main_tokens: torch.Tensor,
    prior_tokens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Inject one prior residual into the right-aligned Ego token grid."""
    if main_tokens.dim() != 5 or prior_tokens.dim() != 5:
        raise ValueError("Main and prior tokens must both be 5D [B,C,F,H,W] tensors.")
    if main_tokens.shape[:4] != prior_tokens.shape[:4]:
        raise ValueError(
            f"Prior token grid {tuple(prior_tokens.shape)} does not align with main grid {tuple(main_tokens.shape)}."
        )
    if prior_tokens.shape[-1] > main_tokens.shape[-1]:
        raise ValueError("Prior token width cannot exceed main token width.")
    output = main_tokens.clone()
    output[..., -prior_tokens.shape[-1]:] = (
        output[..., -prior_tokens.shape[-1]:] + prior_tokens.to(dtype=output.dtype) * scale
    )
    return output
