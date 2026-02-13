from __future__ import annotations

import math

import torch
import torch.nn as nn
from einops import rearrange

from .attention import EdgeTransition, InvariantPointAttention, StructureModuleTransition
from .geometry import Rigid
from .ops import LayerNorm, cal_dihedrals, cal_pair_rbf


class NodeMaskEncoder(nn.Module):
    def __init__(self, emb_dim: int, num_dihedral_features: int = 6, num_aa_types: int = 20) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_aa_types = num_aa_types

        self.aa_in_proj = nn.Linear(num_aa_types, emb_dim)
        self.d_in_proj = nn.Linear(num_dihedral_features, emb_dim)

        self.mask_emb = nn.Parameter(torch.zeros(emb_dim))
        self.pad_emb = nn.Parameter(torch.zeros(emb_dim))

        pe = self._positional_encoding(max_len=1200, dim=emb_dim)
        self.register_buffer("pe_encoding", pe, persistent=False)

        nn.init.xavier_uniform_(self.aa_in_proj.weight)
        nn.init.zeros_(self.aa_in_proj.bias)
        nn.init.xavier_uniform_(self.d_in_proj.weight)
        nn.init.zeros_(self.d_in_proj.bias)
        nn.init.normal_(self.mask_emb, std=0.02)
        nn.init.normal_(self.pad_emb, std=0.02)

    @staticmethod
    def _positional_encoding(max_len: int, dim: int) -> torch.Tensor:
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(
        self,
        x_aa: torch.Tensor,
        x_pos: torch.Tensor,
        node_mask: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.aa_in_proj(x_aa)
        d_feat = cal_dihedrals(x_pos).float()
        x = x + self.d_in_proj(d_feat) + self.pe_encoding[:, : x.shape[1], :]

        x = torch.where(node_mask.unsqueeze(-1), self.mask_emb.view(1, 1, -1), x)
        x = torch.where(seq_mask.unsqueeze(-1), x, self.pad_emb.view(1, 1, -1))
        return x


class EdgePairEncoder(nn.Module):
    def __init__(self, emb_dim: int, dist_bins: int = 24, dist_bin_width: float = 0.5) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.dist_bins = dist_bins
        self.dist_bin_width = dist_bin_width

        self.rbf_in_proj = nn.Linear(dist_bins * 16, emb_dim)

        nn.init.xavier_uniform_(self.rbf_in_proj.weight)
        nn.init.zeros_(self.rbf_in_proj.bias)

    def forward(self, x_pos: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        x_bb = rearrange(x_pos[:, :, :4], "b n c d -> b (n c) d")
        pairwise_distance = torch.cdist(x_bb, x_bb)

        pairwise_rbf = cal_pair_rbf(pairwise_distance, self.dist_bins, self.dist_bin_width)
        pairwise_rbf = rearrange(pairwise_rbf, "b (n1 c1) (n2 c2) d -> b n1 n2 (c1 c2 d)", c1=4, c2=4)
        z_rbf = self.rbf_in_proj(pairwise_rbf)

        valid_mask = seq_mask.bool()
        valid_mask_2d = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        return z_rbf * valid_mask_2d.unsqueeze(-1)


class IPALayer(nn.Module):
    def __init__(
        self,
        ipa_dim: int,
        pair_dim: int,
        ipa_heads: int,
        ipa_qk_points: int,
        ipa_v_points: int,
        dropout_rate: float,
        edge_update: bool,
    ) -> None:
        super().__init__()
        self.ipa = InvariantPointAttention(
            ipa_dim,
            pair_dim,
            ipa_dim // ipa_heads,
            ipa_heads,
            ipa_qk_points,
            ipa_v_points,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.norm = LayerNorm(ipa_dim)

        self.pre_transition = nn.Linear(ipa_dim, ipa_dim * 4)
        self.transition = StructureModuleTransition(ipa_dim * 4, num_layers=1, dropout_rate=dropout_rate)
        self.post_transition = nn.Linear(ipa_dim * 4, ipa_dim)

        self.edge_transition = EdgeTransition(ipa_dim, pair_dim, pair_dim, num_layers=2) if edge_update else None

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        r: Rigid,
        seq_mask: torch.Tensor,
        attn_drop_rate: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = s + self.ipa(s, z, r, seq_mask, attn_drop_rate=attn_drop_rate)
        s = self.norm(self.dropout(s))

        s = self.pre_transition(s)
        s = self.transition(s)
        s = self.post_transition(s)

        if self.edge_transition is not None:
            z = self.edge_transition(s, z)

        return s, z


class IPABody(nn.Module):
    def __init__(
        self,
        ipa_dim: int,
        pair_dim: int,
        ipa_heads: int,
        ipa_depth: int,
        ipa_qk_points: int,
        ipa_v_points: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                IPALayer(
                    ipa_dim=ipa_dim,
                    pair_dim=pair_dim,
                    ipa_heads=ipa_heads,
                    ipa_qk_points=ipa_qk_points,
                    ipa_v_points=ipa_v_points,
                    dropout_rate=dropout_rate,
                    edge_update=(layer_idx < ipa_depth - 1),
                )
                for layer_idx in range(ipa_depth)
            ]
        )

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        r: Rigid,
        seq_mask: torch.Tensor,
        attn_drop_rate: float,
    ) -> torch.Tensor:
        for layer in self.layers:
            s, z = layer(s, z, r, seq_mask, attn_drop_rate)
        return s


class IPANetPredictor(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        ipa_dim: int = 128,
        ipa_pairwise_dim: int = 128,
        ipa_heads: int = 4,
        ipa_depth: int = 6,
        ipa_qk_points: int = 4,
        ipa_v_points: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = NodeMaskEncoder(hidden_dim)
        self.edge_pair_encoder = EdgePairEncoder(ipa_pairwise_dim)
        self.single_in = nn.Identity() if hidden_dim == ipa_dim else nn.Linear(hidden_dim, ipa_dim)
        self.single_out = nn.Identity() if ipa_dim == hidden_dim else nn.Linear(ipa_dim, hidden_dim)
        self.s_dropout = nn.Dropout(dropout)
        self.z_dropout = nn.Dropout(dropout)

        self.ipa = IPABody(
            ipa_dim=ipa_dim,
            pair_dim=ipa_pairwise_dim,
            ipa_heads=ipa_heads,
            ipa_depth=ipa_depth,
            ipa_qk_points=ipa_qk_points,
            ipa_v_points=ipa_v_points,
            dropout_rate=dropout,
        )
        self.node_predictor = nn.Linear(hidden_dim, 20)

    def forward(
        self,
        x_aa: torch.Tensor,
        x_pos: torch.Tensor,
        x_aa_mask: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        r = Rigid.from_3_points(x_pos[:, :, 0], x_pos[:, :, 1], x_pos[:, :, 2])

        s = self.node_encoder(x_aa, x_pos, x_aa_mask, seq_mask)
        z = self.edge_pair_encoder(x_pos, seq_mask)
        s = self.single_in(s)
        s = self.s_dropout(s)
        z = self.z_dropout(z)

        seq_mask_float = seq_mask.float()
        s = self.ipa(s, z, r, seq_mask_float, attn_drop_rate=0.0)
        s = self.single_out(s)

        # Predict the masked center residue in each neighborhood window.
        return self.node_predictor(s[:, 0, :])
