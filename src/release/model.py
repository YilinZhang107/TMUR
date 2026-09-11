"""TMUR: Trusted Multi-view learning with Unified Routing.

This file contains only the accepted paper's method.  Ablation heads and
baseline implementations from the research workspace are intentionally absent.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class EvidentialExpert(nn.Module):
    """An expert that maps its input to non-negative class evidence."""

    def __init__(
        self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encoder(inputs)
        raw_output = self.classifier(hidden)
        evidence = F.softplus(raw_output)
        return raw_output, evidence, hidden


class UnifiedRouter(nn.Module):
    """Predict sample-wise fusion weights from the joint multi-view context."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_experts: int,
        noise_std: float,
    ) -> None:
        super().__init__()
        self.noise_std = noise_std
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(inputs)
        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std
        scaled_logits = logits / max(float(temperature), 1e-6)
        return F.softmax(scaled_logits, dim=-1), scaled_logits


class CrossViewAttention(nn.Module):
    """Cross-view interaction used only to construct the router input."""

    def __init__(self, unified_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if unified_dim % num_heads != 0:
            raise ValueError("unified_dim must be divisible by num_attention_heads")
        self.num_heads = num_heads
        self.head_dim = unified_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(unified_dim, unified_dim)
        self.k_proj = nn.Linear(unified_dim, unified_dim)
        self.v_proj = nn.Linear(unified_dim, unified_dim)
        self.out_proj = nn.Linear(unified_dim, unified_dim)
        self.layer_norm = nn.LayerNorm(unified_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, query_view: torch.Tensor, all_views: torch.Tensor
    ) -> torch.Tensor:
        batch_size, num_views, unified_dim = all_views.shape
        query = query_view.unsqueeze(1)
        q = (
            self.q_proj(query)
            .view(batch_size, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(all_views)
            .view(batch_size, num_views, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(all_views)
            .view(batch_size, num_views, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        attention = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        attention = self.dropout(attention)
        output = torch.matmul(attention, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, unified_dim)
        return self.layer_norm(query_view + self.out_proj(output))


class TMUR(nn.Module):
    """Accepted TMUR architecture with private and collaborative experts.

    Private experts see only their aligned original view.  The collaborative
    expert sees the concatenation of all aligned views.  Cross-view attention is
    restricted to the router pathway, which keeps evidence extraction a clean
    late-fusion design.
    """

    def __init__(
        self,
        input_dims: list[int],
        num_classes: int,
        unified_dim: int = 256,
        expert_hidden_dim: int = 512,
        router_hidden_dim: int = 256,
        num_attention_heads: int = 4,
        dropout: float = 0.1,
        router_noise_std: float = 0.1,
    ) -> None:
        super().__init__()
        if len(input_dims) < 2:
            raise ValueError("TMUR requires at least two views")

        self.num_views = len(input_dims)
        self.num_classes = num_classes
        self.num_experts = self.num_views + 1
        self.router_temperature = 1.0

        self.view_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, unified_dim),
                    nn.LayerNorm(unified_dim),
                )
                for input_dim in input_dims
            ]
        )
        self.cross_attention = CrossViewAttention(
            unified_dim, num_attention_heads, dropout
        )
        self.router = UnifiedRouter(
            input_dim=unified_dim * self.num_views,
            hidden_dim=router_hidden_dim,
            num_experts=self.num_experts,
            noise_std=router_noise_std,
        )

        self.experts = nn.ModuleList(
            [
                EvidentialExpert(unified_dim, expert_hidden_dim, num_classes, dropout)
                for _ in range(self.num_views)
            ]
        )
        self.experts.append(
            EvidentialExpert(
                unified_dim * self.num_views, expert_hidden_dim, num_classes, dropout
            )
        )

    def set_router_temperature(self, temperature: float) -> None:
        self.router_temperature = max(float(temperature), 1e-6)

    def forward(self, inputs: dict[int, torch.Tensor]) -> dict[str, Any]:
        ordered_keys = sorted(inputs)
        if len(ordered_keys) != self.num_views:
            raise ValueError(
                f"Expected {self.num_views} views, received {len(ordered_keys)}"
            )

        projected_views = [
            projection(inputs[key])
            for projection, key in zip(self.view_projections, ordered_keys)
        ]
        stacked_views = torch.stack(projected_views, dim=1)
        router_views = [
            self.cross_attention(projected_views[index], stacked_views)
            for index in range(self.num_views)
        ]
        router_input = torch.cat(router_views, dim=1)
        gate_weights, gate_logits = self.router(router_input, self.router_temperature)

        concatenated_views = torch.cat(projected_views, dim=1)
        expert_inputs = [*projected_views, concatenated_views]
        expert_raw_outputs = []
        expert_evidences = []
        expert_alphas = []
        expert_hidden_states = []
        for expert, expert_input in zip(self.experts, expert_inputs):
            raw_output, evidence, hidden = expert(expert_input)
            expert_raw_outputs.append(raw_output)
            expert_evidences.append(evidence)
            expert_alphas.append(evidence + 1.0)
            expert_hidden_states.append(hidden)

        evidence_stack = torch.stack(expert_evidences, dim=1)
        fused_evidence = torch.sum(evidence_stack * gate_weights.unsqueeze(-1), dim=1)
        fused_alpha = fused_evidence + 1.0
        dirichlet_strength = fused_alpha.sum(dim=1, keepdim=True)
        fused_probs = fused_alpha / dirichlet_strength
        fused_uncertainty = self.num_classes / dirichlet_strength
        router_entropy = -(
            gate_weights.clamp_min(1e-8) * gate_weights.clamp_min(1e-8).log()
        ).sum(dim=1)

        return {
            "fused_evidence": fused_evidence,
            "fused_alpha": fused_alpha,
            "fused_probs": fused_probs,
            "fused_uncertainty": fused_uncertainty.squeeze(1),
            "expert_raw_outputs": expert_raw_outputs,
            "expert_evidences": expert_evidences,
            "expert_alphas": expert_alphas,
            "expert_hidden_states": expert_hidden_states,
            "gate_weights": gate_weights,
            "gate_logits": gate_logits,
            "router_entropy": router_entropy,
            "projected_views": projected_views,
            "router_views": router_views,
            "router_input": router_input,
        }


def kl_divergence(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    beta = torch.ones((1, num_classes), device=alpha.device, dtype=alpha.dtype)
    sum_alpha = alpha.sum(dim=1, keepdim=True)
    sum_beta = beta.sum(dim=1, keepdim=True)
    log_beta_alpha = torch.lgamma(sum_alpha) - torch.lgamma(alpha).sum(
        dim=1, keepdim=True
    )
    log_beta_uniform = torch.lgamma(beta).sum(dim=1, keepdim=True) - torch.lgamma(
        sum_beta
    )
    return (
        ((alpha - beta) * (torch.digamma(alpha) - torch.digamma(sum_alpha))).sum(
            dim=1, keepdim=True
        )
        + log_beta_alpha
        + log_beta_uniform
    )


def edl_digamma_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    epoch: int,
    num_classes: int,
    annealing_epochs: int,
    kl_weight: float = 0.0,
) -> torch.Tensor:
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    strength = alpha.sum(dim=1, keepdim=True)
    fit = (one_hot * (torch.digamma(strength) - torch.digamma(alpha))).sum(
        dim=1, keepdim=True
    )
    annealing = min(1.0, epoch / max(1, annealing_epochs))
    adjusted_alpha = (alpha - 1.0) * (1.0 - one_hot) + 1.0
    regularizer = annealing * kl_weight * kl_divergence(adjusted_alpha, num_classes)
    return (fit + regularizer).mean()


def load_balance_loss(
    gate_weights: torch.Tensor, allowed_multiplier: float = 1.5
) -> torch.Tensor:
    """Penalize only excessive routing concentration, not natural view imbalance."""

    average_usage = gate_weights.mean(dim=0)
    concentration = average_usage.square().sum()
    allowed_concentration = allowed_multiplier / gate_weights.size(1)
    return torch.clamp(concentration - allowed_concentration, min=0.0)


def private_expert_diversity_loss(
    hidden_states: list[torch.Tensor], num_views: int
) -> torch.Tensor:
    private_states = hidden_states[:num_views]
    if len(private_states) <= 1:
        return hidden_states[0].new_zeros(())
    normalized = [F.normalize(state, p=2, dim=1) for state in private_states]
    pair_losses = []
    for left in range(len(normalized)):
        for right in range(left + 1, len(normalized)):
            similarity = (normalized[left] * normalized[right]).sum(dim=1)
            pair_losses.append(similarity.square().mean())
    return torch.stack(pair_losses).mean()


def compute_tmur_loss(
    model: TMUR,
    outputs: dict[str, Any],
    targets: torch.Tensor,
    epoch: int,
    alpha_weight: float,
    beta_weight: float,
    gamma_weight: float,
    annealing_epochs: int,
    kl_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute the fused, auxiliary, balance, and diversity objectives."""

    fused_loss = edl_digamma_loss(
        outputs["fused_alpha"],
        targets,
        epoch,
        model.num_classes,
        annealing_epochs,
        kl_weight,
    )
    auxiliary_losses = [
        edl_digamma_loss(
            expert_alpha,
            targets,
            epoch,
            model.num_classes,
            annealing_epochs,
            kl_weight,
        )
        for expert_alpha in outputs["expert_alphas"]
    ]
    auxiliary_loss = torch.stack(auxiliary_losses).mean()
    balance_loss = load_balance_loss(outputs["gate_weights"])
    diversity_loss = private_expert_diversity_loss(
        outputs["expert_hidden_states"], model.num_views
    )
    total_loss = (
        fused_loss
        + alpha_weight * auxiliary_loss
        + beta_weight * balance_loss
        + gamma_weight * diversity_loss
    )
    return {
        "total": total_loss,
        "fused": fused_loss,
        "auxiliary": auxiliary_loss,
        "balance": balance_loss,
        "diversity": diversity_loss,
    }
