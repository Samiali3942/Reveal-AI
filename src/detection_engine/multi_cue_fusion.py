"""
Multi-Cue Fusion Module
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple


class AttentionWeightedFusion(nn.Module):
    """Attention-weighted fusion of multiple feature cues."""

    def __init__(self, attention_dim: int = 256):
        super().__init__()

        self.feature_dims = {
            "cnn": 1024,
            "handcrafted": 64,
            "jpeg_ghost": 128,
            "frequency": 64,
            "texture_noise": 64,
            "spatial": 64,
        }

        self.attention_dim = attention_dim
        self.total_dim = sum(self.feature_dims.values())

        self.attention_nets = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(dim, attention_dim),
                    nn.ReLU(),
                    nn.Linear(attention_dim, 1),
                    nn.Sigmoid(),
                )
                for name, dim in self.feature_dims.items()
            }
        )

        self.fusion_layer = nn.Sequential(
            nn.Linear(self.total_dim, attention_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(attention_dim * 2, attention_dim),
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        weighted_features = []
        attention_weights = {}

        if not features:
            raise ValueError("Feature dictionary is empty. At least one cue is required.")

        batch_size = next(iter(features.values())).size(0)
        device = next(self.parameters()).device

        for name, expected_dim in self.feature_dims.items():
            feat = features.get(name)
            if feat is None:
                feat = torch.zeros(batch_size, expected_dim, device=device)

            if feat.dim() > 2:
                feat = feat.view(feat.size(0), -1)
            elif feat.dim() == 1:
                feat = feat.unsqueeze(0)

            if feat.size(1) < expected_dim:
                padding = torch.zeros(feat.size(0), expected_dim - feat.size(1), device=feat.device)
                feat = torch.cat([feat, padding], dim=1)
            elif feat.size(1) > expected_dim:
                feat = feat[:, :expected_dim]

            attention = self.attention_nets[name](feat)
            attention_weights[name] = attention
            weighted_features.append(feat * attention)

        concatenated = torch.cat(weighted_features, dim=1)
        fused = self.fusion_layer(concatenated)
        return fused, attention_weights


class MultiCueFusion(nn.Module):
    """Wrapper class for multi-cue fusion."""

    def __init__(self, attention_dim: int = 256):
        super().__init__()
        self.fusion_net = AttentionWeightedFusion(attention_dim=attention_dim)

    def forward(self, features: Dict[str, torch.Tensor]):
        return self.fusion_net(features)

    def _map_to_vector(self, arr: np.ndarray, target_dim: int) -> torch.Tensor:
        """Convert a feature map to a fixed-size vector tensor of shape (1, target_dim)."""
        tensor = torch.as_tensor(arr, dtype=torch.float32)

        if tensor.dim() == 0:
            tensor = tensor.view(1, 1)
        elif tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        else:
            tensor = tensor.reshape(1, -1)

        current_dim = tensor.size(1)
        if current_dim < target_dim:
            pad = torch.zeros(1, target_dim - current_dim, dtype=tensor.dtype)
            tensor = torch.cat([tensor, pad], dim=1)
        elif current_dim > target_dim:
            tensor = tensor[:, :target_dim]

        return tensor

    def prepare_features(
        self,
        cnn_features: torch.Tensor,
        handcrafted_features: Dict[str, np.ndarray],
        jpeg_ghost_map: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        prepared: Dict[str, torch.Tensor] = {"cnn": cnn_features}

        handcrafted_features = handcrafted_features or {}

        per_cue_vectors = []
        for key in ["frequency", "texture_noise", "spatial"]:
            value = handcrafted_features.get(key)
            if value is None:
                continue
            vec = self._map_to_vector(value, target_dim=64)
            prepared[key] = vec
            per_cue_vectors.append(vec)

        if per_cue_vectors:
            concat = torch.cat(per_cue_vectors, dim=1)
            if concat.size(1) < 64:
                pad = torch.zeros(concat.size(0), 64 - concat.size(1), dtype=concat.dtype)
                concat = torch.cat([concat, pad], dim=1)
            elif concat.size(1) > 64:
                concat = concat[:, :64]
            prepared["handcrafted"] = concat

        if jpeg_ghost_map is not None:
            prepared["jpeg_ghost"] = self._map_to_vector(jpeg_ghost_map, target_dim=128)

        return prepared
