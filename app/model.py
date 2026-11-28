"""SA-MTLNet: spectral-attention multi-task network.

Input : PCA-compressed terahertz spectrum (default 80 components).
Output: wood-class logits (classification head) and normalised density (regression head).

NOTE: If your original research code uses a different architecture, replace this class
with it (keep the forward() signature) and re-export the weights with
scripts/train_demo.py's `save_artifacts` helper.
"""
from __future__ import annotations

import torch
from torch import nn


class SpectralAttention(nn.Module):
    """Squeeze-excitation style gate: learns one weight in [0, 1] per spectral component."""

    def __init__(self, n_features: int, reduction: int = 4):
        super().__init__()
        hidden = max(n_features // reduction, 8)
        self.gate = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_features),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.gate(x)
        return x * weights, weights


class SAMTLNet(nn.Module):
    def __init__(self, n_features: int = 80, n_classes: int = 5, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.attention = SpectralAttention(n_features)
        self.shared = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden // 2, n_classes)
        self.reg_head = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attended, weights = self.attention(x)
        z = self.shared(attended)
        return self.cls_head(z), self.reg_head(z).squeeze(-1), weights
