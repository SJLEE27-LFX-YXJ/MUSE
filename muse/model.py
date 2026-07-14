from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .config import CANONICAL_AAS, MUSEConfig

AA_TO_INDEX = {aa: i for i, aa in enumerate(CANONICAL_AAS)}


@dataclass(frozen=True)
class AblationSpec:
    name: str = "full"
    use_transformer_encoder: bool = True
    use_delta_embedding: bool = True
    use_mask_embedding: bool = True
    use_attention_pooling: bool = True
    use_pairwise_summary: bool = True


ABLATIONS: dict[str, AblationSpec] = {
    "full": AblationSpec(name="full"),
    "no_encoder": AblationSpec(name="no_encoder", use_transformer_encoder=False),
    "no_delta": AblationSpec(name="no_delta", use_delta_embedding=False),
    "no_mask": AblationSpec(name="no_mask", use_mask_embedding=False),
    "no_attention_pooling": AblationSpec(name="no_attention_pooling", use_attention_pooling=False),
    "no_pairwise": AblationSpec(name="no_pairwise", use_pairwise_summary=False),
    "simplified": AblationSpec(
        name="simplified",
        use_transformer_encoder=True,
        use_delta_embedding=False,
        use_mask_embedding=False,
        use_attention_pooling=False,
        use_pairwise_summary=False,
    ),
}


def encode_variants(variants: list[str], config: MUSEConfig) -> tuple[Tensor, Tensor, Tensor]:
    n = len(variants)
    n_sites = len(config.positions)
    residue_ids = torch.empty((n, n_sites), dtype=torch.long)
    wt_ids = torch.tensor([AA_TO_INDEX[aa] for aa in config.wild_type], dtype=torch.long)
    for row, variant in enumerate(variants):
        residue_ids[row] = torch.tensor([AA_TO_INDEX[aa] for aa in variant], dtype=torch.long)
    delta = F.one_hot(residue_ids, num_classes=20).float() - F.one_hot(
        wt_ids.unsqueeze(0).expand(n, -1), num_classes=20
    ).float()
    mask = (residue_ids != wt_ids.unsqueeze(0)).long()
    return residue_ids, delta, mask


class MUSECoreModel(nn.Module):
    def __init__(self, config: MUSEConfig, ablation: AblationSpec | str = "full") -> None:
        super().__init__()
        if isinstance(ablation, str):
            if ablation not in ABLATIONS:
                raise ValueError(f"Unknown ablation {ablation!r}. Available: {sorted(ABLATIONS)}")
            ablation = ABLATIONS[ablation]
        self.ablation = ablation
        mc = config.model
        self.n_sites = len(config.positions)
        self.d_model = mc.d_model

        self.residue_embedding = nn.Embedding(20, mc.d_model)
        self.delta_projection = nn.Linear(20, mc.d_model, bias=False)
        self.mask_embedding = nn.Embedding(2, mc.d_model)
        self.position_embedding = nn.Parameter(torch.empty(1, self.n_sites, mc.d_model))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=mc.d_model,
            nhead=mc.n_heads,
            dim_feedforward=mc.ff_dim,
            dropout=mc.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=mc.num_layers, enable_nested_tensor=False)
        self.pre_norm = nn.LayerNorm(mc.d_model)

        self.pool_gate = nn.Sequential(
            nn.Linear(mc.d_model, mc.d_model),
            nn.Tanh(),
            nn.Linear(mc.d_model, 1, bias=False),
        )
        self.pair_projection = nn.Sequential(
            nn.Linear(mc.d_model, mc.d_model),
            nn.GELU(),
            nn.LayerNorm(mc.d_model),
        )
        output_dim = mc.d_model * (2 if ablation.use_pairwise_summary else 1)
        self.regression_head = nn.Sequential(
            nn.LayerNorm(output_dim),
            nn.Linear(output_dim, mc.ff_dim),
            nn.GELU(),
            nn.Dropout(mc.dropout),
            nn.Linear(mc.ff_dim, 1),
        )

    def _pairwise_summary(self, tokens: Tensor, mask: Tensor) -> Tensor:
        pair_terms: list[Tensor] = []
        pair_weights: list[Tensor] = []
        for i in range(self.n_sites):
            for j in range(i + 1, self.n_sites):
                pair_terms.append(tokens[:, i] * tokens[:, j])
                pair_weights.append((mask[:, i] * mask[:, j]).float().unsqueeze(-1))
        if not pair_terms:
            return torch.zeros(tokens.shape[0], self.d_model, device=tokens.device)
        pairs = torch.stack(pair_terms, dim=1)
        weights = torch.stack(pair_weights, dim=1)
        weighted = (pairs * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return self.pair_projection(weighted / denom)

    def get_embedding(self, residue_ids: Tensor, delta: Tensor, mask: Tensor) -> Tensor:
        tokens = self.residue_embedding(residue_ids) + self.position_embedding
        if self.ablation.use_delta_embedding:
            tokens = tokens + self.delta_projection(delta)
        if self.ablation.use_mask_embedding:
            tokens = tokens + self.mask_embedding(mask)
        tokens = self.pre_norm(tokens)
        if self.ablation.use_transformer_encoder:
            tokens = self.encoder(tokens)

        if self.ablation.use_attention_pooling:
            logits = self.pool_gate(tokens).squeeze(-1)
            # Mutated sites remain visible, while WT sites still provide context.
            weights = torch.softmax(logits, dim=1)
            pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        else:
            pooled = tokens.mean(dim=1)

        if self.ablation.use_pairwise_summary:
            pairwise = self._pairwise_summary(tokens, mask)
            pooled = torch.cat([pooled, pairwise], dim=-1)
        return pooled

    def forward(self, residue_ids: Tensor, delta: Tensor, mask: Tensor) -> Tensor:
        embedding = self.get_embedding(residue_ids, delta, mask)
        return self.regression_head(embedding).squeeze(-1)
