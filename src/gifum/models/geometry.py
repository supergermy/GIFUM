from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Rigid:
    """Minimal rigid transform used by IPA blocks.

    `rot_mats` has shape [..., 3, 3] and `trans` has shape [..., 3].
    """

    rot_mats: torch.Tensor
    trans: torch.Tensor

    def __post_init__(self) -> None:
        if self.rot_mats.shape[-2:] != (3, 3):
            raise ValueError(f"rot_mats must end in (3, 3), got {self.rot_mats.shape}")
        if self.trans.shape[-1] != 3:
            raise ValueError(f"trans must end in 3, got {self.trans.shape}")
        if self.rot_mats.shape[:-2] != self.trans.shape[:-1]:
            raise ValueError(
                "rot_mats and trans batch shapes must match: "
                f"{self.rot_mats.shape[:-2]} vs {self.trans.shape[:-1]}"
            )

    @staticmethod
    def from_3_points(
        p_neg_x_axis: torch.Tensor,
        origin: torch.Tensor,
        p_xy_plane: torch.Tensor,
        eps: float = 1e-8,
    ) -> "Rigid":
        """Construct a local frame from three points via Gram-Schmidt."""
        e0 = F.normalize(origin - p_neg_x_axis, dim=-1, eps=eps)
        raw_e1 = p_xy_plane - origin
        e1 = raw_e1 - e0 * (e0 * raw_e1).sum(dim=-1, keepdim=True)
        e1 = F.normalize(e1, dim=-1, eps=eps)
        e2 = torch.cross(e0, e1, dim=-1)

        # Columns are local basis vectors in global coordinates.
        rot_mats = torch.stack((e0, e1, e2), dim=-1)
        return Rigid(rot_mats=rot_mats, trans=origin)

    def __getitem__(self, index: Any) -> "Rigid":
        if not isinstance(index, tuple):
            index = (index,)
        rot_index = index + (slice(None), slice(None))
        trans_index = index + (slice(None),)
        return Rigid(rot_mats=self.rot_mats[rot_index], trans=self.trans[trans_index])

    def apply(self, pts: torch.Tensor) -> torch.Tensor:
        """Apply transform to points with shape [..., 3]."""
        rotated = torch.matmul(pts.unsqueeze(-2), self.rot_mats.transpose(-1, -2)).squeeze(-2)
        return rotated + self.trans

    def invert_apply(self, pts: torch.Tensor) -> torch.Tensor:
        """Apply inverse transform to points with shape [..., 3]."""
        centered = pts - self.trans
        return torch.matmul(centered.unsqueeze(-2), self.rot_mats).squeeze(-2)
