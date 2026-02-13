import torch

from gifum.models.geometry import Rigid


def test_rigid_apply_inverse_roundtrip() -> None:
    batch = 2
    num_res = 5
    num_points = 7

    p_neg_x = torch.randn(batch, num_res, 3)
    origin = torch.randn(batch, num_res, 3)
    p_xy = torch.randn(batch, num_res, 3)

    rigid = Rigid.from_3_points(p_neg_x, origin, p_xy)
    pts = torch.randn(batch, num_res, num_points, 3)

    transformed = rigid[..., None].apply(pts)
    recovered = rigid[..., None].invert_apply(transformed)

    assert torch.allclose(recovered, pts, atol=1e-5, rtol=1e-5)
