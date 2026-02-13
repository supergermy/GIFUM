from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import Rigid
from .ops import (
    LayerNorm,
    Linear,
    flatten_final_dims,
    ipa_point_weights_init_,
    permute_final_dims,
)


class InvariantPointAttention(nn.Module):
    """Invariant Point Attention (IPA) block."""

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        no_qk_points: int,
        no_v_points: int,
        inf: float = 1e5,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.inf = inf
        self.eps = eps

        hc = c_hidden * no_heads
        self.linear_q = Linear(c_s, hc)
        self.linear_kv = Linear(c_s, 2 * hc)

        hpq = no_heads * no_qk_points * 3
        self.linear_q_points = Linear(c_s, hpq)

        hpkv = no_heads * (no_qk_points + no_v_points) * 3
        self.linear_kv_points = Linear(c_s, hpkv)

        self.linear_b = Linear(c_z, no_heads)

        self.head_weights = nn.Parameter(torch.zeros((no_heads,)))
        ipa_point_weights_init_(self.head_weights)

        concat_out_dim = no_heads * (c_z + c_hidden + no_v_points * 4)
        self.linear_out = Linear(concat_out_dim, c_s, init="final")

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        r: Rigid,
        mask: torch.Tensor,
        attn_drop_rate: float = 0.0,
    ) -> torch.Tensor:
        q = self.linear_q(s).view(*s.shape[:-1], self.no_heads, self.c_hidden)
        kv = self.linear_kv(s).view(*s.shape[:-1], self.no_heads, 2 * self.c_hidden)
        k, v = torch.split(kv, self.c_hidden, dim=-1)

        q_pts = self.linear_q_points(s)
        q_pts = torch.stack(torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1), dim=-1)
        q_pts = r[..., None].apply(q_pts)
        q_pts = q_pts.view(*q_pts.shape[:-2], self.no_heads, self.no_qk_points, 3)

        kv_pts = self.linear_kv_points(s)
        kv_pts = torch.stack(torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1), dim=-1)
        kv_pts = r[..., None].apply(kv_pts)
        kv_pts = kv_pts.view(*kv_pts.shape[:-2], self.no_heads, self.no_qk_points + self.no_v_points, 3)
        k_pts, v_pts = torch.split(kv_pts, [self.no_qk_points, self.no_v_points], dim=-2)

        q_perm = permute_final_dims(q, (1, 0, 2))
        k_perm = permute_final_dims(k, (1, 2, 0))
        attn_logits = torch.matmul(q_perm, k_perm)
        attn_logits *= math.sqrt(1.0 / (3.0 * self.c_hidden))

        b = self.linear_b(z)
        attn_logits += math.sqrt(1.0 / 3.0) * permute_final_dims(b, (2, 0, 1))

        pt_att = q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)
        pt_att = torch.sum(pt_att * pt_att, dim=-1)

        head_weights = F.softplus(self.head_weights)
        head_weights = head_weights.view(*((1,) * len(pt_att.shape[:-2])), -1, 1)
        head_weights = head_weights * math.sqrt(1.0 / (3.0 * (self.no_qk_points * 9.0 / 2.0)))

        pt_att = torch.sum(pt_att * head_weights, dim=-1) * (-0.5)
        attn_logits += permute_final_dims(pt_att, (2, 0, 1))

        square_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        attn_logits += self.inf * (square_mask.unsqueeze(-3) - 1.0)

        a = F.softmax(attn_logits, dim=-1)
        if attn_drop_rate > 0:
            a = F.dropout(a, p=attn_drop_rate, training=self.training)

        # [B, N, H, C_hidden]
        o = torch.einsum("bhij,bjhc->bihc", a, v)
        o = flatten_final_dims(o, 2)

        # [B, N, H, P_v, 3]
        o_pt = torch.einsum("bhij,bjhpd->bihpd", a, v_pts)
        o_pt = r[..., None, None].invert_apply(o_pt)

        o_pt_norm = flatten_final_dims(torch.sqrt(torch.sum(o_pt * o_pt, dim=-1) + self.eps), 2)
        o_pt = o_pt.reshape(*o_pt.shape[:-3], -1, 3)

        # [B, N, H, C_z]
        o_pair = torch.einsum("bhij,bijc->bihc", a, z)
        o_pair = flatten_final_dims(o_pair, 2)

        s_out = torch.cat((o, *torch.unbind(o_pt, dim=-1), o_pt_norm, o_pair), dim=-1)
        return self.linear_out(s_out.to(dtype=s.dtype))


class StructureModuleTransitionLayer(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.linear_1 = Linear(c, c, init="relu")
        self.linear_2 = Linear(c, c, init="relu")
        self.linear_3 = Linear(c, c, init="final")
        self.relu = nn.ReLU()

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        residual = s
        s = self.relu(self.linear_1(s))
        s = self.relu(self.linear_2(s))
        s = self.linear_3(s)
        return s + residual


class StructureModuleTransition(nn.Module):
    def __init__(self, c: int, num_layers: int, dropout_rate: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList([StructureModuleTransitionLayer(c) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout_rate)
        self.layer_norm = LayerNorm(c)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            s = layer(s)
        return self.layer_norm(self.dropout(s))


class EdgeTransition(nn.Module):
    """Edge update operation conditioned on node embeddings."""

    def __init__(
        self,
        node_embed_size: int,
        edge_embed_in: int,
        edge_embed_out: int,
        num_layers: int = 2,
        node_dilation: int = 2,
    ) -> None:
        super().__init__()
        bias_embed_size = node_embed_size // node_dilation
        self.initial_embed = Linear(node_embed_size, bias_embed_size, init="relu")

        hidden_size = bias_embed_size * 2 + edge_embed_in
        trunk = []
        for _ in range(num_layers):
            trunk.extend([Linear(hidden_size, hidden_size, init="relu"), nn.ReLU()])
        self.trunk = nn.Sequential(*trunk)

        self.final_layer = Linear(hidden_size, edge_embed_out, init="final")
        self.layer_norm = nn.LayerNorm(edge_embed_out)

    def forward(self, node_embed: torch.Tensor, edge_embed: torch.Tensor) -> torch.Tensor:
        node_embed = self.initial_embed(node_embed)
        batch_size, num_res, _ = node_embed.shape

        edge_bias = torch.cat(
            (
                node_embed[:, :, None, :].expand(batch_size, num_res, num_res, -1),
                node_embed[:, None, :, :].expand(batch_size, num_res, num_res, -1),
            ),
            dim=-1,
        )

        edge_embed = torch.cat((edge_embed, edge_bias), dim=-1).reshape(batch_size * num_res * num_res, -1)
        edge_embed = self.trunk(edge_embed) + edge_embed
        edge_embed = self.final_layer(edge_embed)
        edge_embed = self.layer_norm(edge_embed)
        return edge_embed.reshape(batch_size, num_res, num_res, -1)
