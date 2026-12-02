"""Compact shared-trunk PyTorch model with demand and spoilage heads."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DemandSpoilageNetwork(nn.Module):
    """Predict nonnegative 24-hour demand and a raw spoilage-event logit."""

    def __init__(self, input_features: int, hidden_sizes: tuple[int, int] = (64, 32)) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_features, hidden_sizes[0]), nn.ReLU(),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]), nn.ReLU(),
        )
        self.demand_head = nn.Linear(hidden_sizes[1], 1)
        self.spoilage_head = nn.Linear(hidden_sizes[1], 1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.shared(inputs)
        demand = F.softplus(self.demand_head(hidden))
        # Return raw logits; training uses BCEWithLogitsLoss for numerical stability.
        spoilage_logits = self.spoilage_head(hidden)
        return demand, spoilage_logits

