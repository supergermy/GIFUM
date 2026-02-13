from __future__ import annotations

import math
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def cal_dihedrals(x_pos: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute (cos, sin) dihedral features for backbone triplets."""
    x = x_pos[:, :, :3, :].reshape(x_pos.shape[0], 3 * x_pos.shape[1], 3)
    dx = x[:, 1:, :] - x[:, :-1, :]
    u = F.normalize(dx, dim=-1)

    u_2 = u[:, :-2, :]
    u_1 = u[:, 1:-1, :]
    u_0 = u[:, 2:, :]

    n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
    n_1 = F.normalize(torch.cross(u_1, u_0, dim=-1), dim=-1)

    cos_d = (n_2 * n_1).sum(-1).clamp(-1 + eps, 1 - eps)
    dihedrals = torch.sign((u_2 * n_1).sum(-1)) * torch.acos(cos_d)

    dihedrals = F.pad(dihedrals, (1, 2), mode="constant", value=0.0)
    dihedrals = dihedrals.view(dihedrals.shape[0], dihedrals.shape[1] // 3, 3)
    return torch.cat((torch.cos(dihedrals), torch.sin(dihedrals)), dim=-1)


def cal_pair_rbf(
    pairwise_distance: torch.Tensor,
    dist_bins: int = 24,
    dist_bin_width: float = 0.5,
) -> torch.Tensor:
    d_min, d_max = 0.0, dist_bins * dist_bin_width
    d_mu = torch.linspace(d_min, d_max, dist_bins, device=pairwise_distance.device)
    d_mu = d_mu.view(1, 1, 1, -1)
    d_sigma = (d_max - d_min) / dist_bins
    d_expand = pairwise_distance.unsqueeze(-1)
    return torch.exp(-((d_expand - d_mu) / d_sigma) ** 2)


def _calculate_fan(shape: torch.Size, fan: str = "fan_in") -> float:
    fan_out, fan_in = shape
    if fan == "fan_in":
        return float(fan_in)
    if fan == "fan_out":
        return float(fan_out)
    if fan == "fan_avg":
        return float(fan_in + fan_out) / 2.0
    raise ValueError(f"Unsupported fan mode: {fan}")


def trunc_normal_init_(weights: torch.Tensor, scale: float = 1.0, fan: str = "fan_in") -> None:
    fan_value = _calculate_fan(weights.shape, fan=fan)
    std = math.sqrt(scale / max(1.0, fan_value))
    nn.init.trunc_normal_(weights, mean=0.0, std=std, a=-2 * std, b=2 * std)


def lecun_normal_init_(weights: torch.Tensor) -> None:
    trunc_normal_init_(weights, scale=1.0)


def he_normal_init_(weights: torch.Tensor) -> None:
    trunc_normal_init_(weights, scale=2.0)


def final_init_(weights: torch.Tensor) -> None:
    with torch.no_grad():
        weights.fill_(0.0)


def ipa_point_weights_init_(weights: torch.Tensor) -> None:
    with torch.no_grad():
        softplus_inverse_1 = 0.541324854612918
        weights.fill_(softplus_inverse_1)


def permute_final_dims(tensor: torch.Tensor, inds: List[int]) -> torch.Tensor:
    zero_index = -len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])


def flatten_final_dims(tensor: torch.Tensor, no_dims: int) -> torch.Tensor:
    return tensor.reshape(tensor.shape[:-no_dims] + (-1,))


class Linear(nn.Linear):
    """Linear layer with AlphaFold-style initializer options."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        bias: bool = True,
        init: str = "default",
        init_fn: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
    ) -> None:
        super().__init__(in_dim, out_dim, bias=bias)

        if self.bias is not None:
            with torch.no_grad():
                self.bias.zero_()

        with torch.no_grad():
            if init_fn is not None:
                init_fn(self.weight, self.bias)
            elif init == "default":
                lecun_normal_init_(self.weight)
            elif init == "final":
                final_init_(self.weight)
            elif init == "relu":
                he_normal_init_(self.weight)
            else:
                raise ValueError(f"Invalid init mode: {init}")


class LayerNorm(nn.Module):
    def __init__(self, c_in: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.c_in = (c_in,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(c_in))
        self.bias = nn.Parameter(torch.zeros(c_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.layer_norm(x, self.c_in, self.weight, self.bias, self.eps)
