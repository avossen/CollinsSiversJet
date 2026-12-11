#!/usr/bin/env python3
"""PyTorch set-transformer model for jet-initiating parton classification."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    """Configuration for the fused three-branch set-transformer classifier."""

    jet_feature_dim: int
    constituent_feature_dim: int
    event_hadron_feature_dim: int
    constituent_vocab_size: int
    event_hadron_vocab_size: int
    num_classes: int
    model_dim: int = 128
    num_heads: int = 4
    num_sab_layers: int = 2
    pdg_embedding_dim: int = 16
    dropout: float = 0.1


class FeedForwardBlock(nn.Module):
    """Two-layer feed-forward block used inside each attention layer."""

    def __init__(self, model_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(model_dim, model_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 2, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class SetAttentionBlock(nn.Module):
    """Set-aware self-attention with residual connections and layer norm."""

    def __init__(self, model_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.ffn = FeedForwardBlock(model_dim, dropout)
        self.norm2 = nn.LayerNorm(model_dim)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_output, _ = self.attention(
            inputs,
            inputs,
            inputs,
            key_padding_mask=~mask,
            need_weights=False,
        )
        outputs = self.norm1(inputs + attn_output)
        outputs = self.norm2(outputs + self.ffn(outputs))
        return outputs * mask.unsqueeze(-1)


class PoolingByMultiheadAttention(nn.Module):
    """Learned seed pooling from a set to a fixed-size representation."""

    def __init__(self, model_dim: int, num_heads: int, dropout: float, num_seeds: int = 1) -> None:
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, num_seeds, model_dim))
        self.attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        queries = self.seeds.expand(inputs.size(0), -1, -1)
        pooled, _ = self.attention(
            queries,
            inputs,
            inputs,
            key_padding_mask=~mask,
            need_weights=False,
        )
        return pooled


class SetInputProjection(nn.Module):
    """Project numeric and optional categorical per-item features into model space."""

    def __init__(
        self,
        numeric_dim: int,
        model_dim: int,
        dropout: float,
        vocab_size: int | None = None,
        embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = None
        input_dim = numeric_dim
        if vocab_size is not None:
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            input_dim += embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(model_dim),
        )

    def forward(self, numeric_inputs: torch.Tensor, categorical_inputs: torch.Tensor | None = None) -> torch.Tensor:
        if self.embedding is None:
            return self.projection(numeric_inputs)
        embedded = self.embedding(categorical_inputs)
        return self.projection(torch.cat((numeric_inputs, embedded), dim=-1))


class SetTransformerBranch(nn.Module):
    """One branch of the fused classifier, with token projection, SAB layers, and PMA pooling."""

    def __init__(
        self,
        numeric_dim: int,
        model_dim: int,
        num_heads: int,
        num_sab_layers: int,
        dropout: float,
        vocab_size: int | None = None,
        embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        self.input_projection = SetInputProjection(
            numeric_dim=numeric_dim,
            model_dim=model_dim,
            dropout=dropout,
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
        )
        self.blocks = nn.ModuleList(
            SetAttentionBlock(model_dim=model_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_sab_layers)
        )
        self.pool = PoolingByMultiheadAttention(model_dim=model_dim, num_heads=num_heads, dropout=dropout)
        self.output_norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        numeric_inputs: torch.Tensor,
        mask: torch.Tensor,
        categorical_inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.input_projection(numeric_inputs, categorical_inputs)
        for block in self.blocks:
            outputs = block(outputs, mask)
        pooled = self.pool(outputs, mask).squeeze(1)
        return self.output_norm(pooled)


class JetPartonSetTransformer(nn.Module):
    """Three-branch set-transformer classifier for initiating-parton PDG prediction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.model_dim % config.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")

        self.jet_encoder = SetTransformerBranch(
            numeric_dim=config.jet_feature_dim,
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            num_sab_layers=config.num_sab_layers,
            dropout=config.dropout,
        )
        self.constituent_encoder = SetTransformerBranch(
            numeric_dim=config.constituent_feature_dim,
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            num_sab_layers=config.num_sab_layers,
            dropout=config.dropout,
            vocab_size=config.constituent_vocab_size,
            embedding_dim=config.pdg_embedding_dim,
        )
        self.event_hadron_encoder = SetTransformerBranch(
            numeric_dim=config.event_hadron_feature_dim,
            model_dim=config.model_dim,
            num_heads=config.num_heads,
            num_sab_layers=config.num_sab_layers,
            dropout=config.dropout,
            vocab_size=config.event_hadron_vocab_size,
            embedding_dim=config.pdg_embedding_dim,
        )
        fused_dim = config.model_dim * 3
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, config.model_dim * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.model_dim * 2, config.num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        jet_tokens = batch["jet_features"].unsqueeze(1)
        jet_mask = torch.ones(jet_tokens.size(0), 1, dtype=torch.bool, device=jet_tokens.device)
        jet_embedding = self.jet_encoder(jet_tokens, jet_mask)
        constituent_embedding = self.constituent_encoder(
            batch["constituent_features"],
            batch["constituent_mask"],
            batch["constituent_pdg"],
        )
        event_hadron_embedding = self.event_hadron_encoder(
            batch["event_hadron_features"],
            batch["event_hadron_mask"],
            batch["event_hadron_pdg"],
        )
        fused = torch.cat((jet_embedding, constituent_embedding, event_hadron_embedding), dim=-1)
        return self.classifier(fused)
