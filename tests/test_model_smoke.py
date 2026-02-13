import torch

from gifum.models import IPANetPredictor


def test_model_forward_shape() -> None:
    batch_size = 2
    k_neighbors = 8

    model = IPANetPredictor(
        hidden_dim=32,
        ipa_dim=32,
        ipa_pairwise_dim=32,
        ipa_heads=4,
        ipa_depth=2,
        ipa_qk_points=2,
        ipa_v_points=3,
        dropout=0.0,
    )

    x = torch.nn.functional.one_hot(torch.randint(0, 20, (batch_size, k_neighbors)), num_classes=20).float()
    x_pos = torch.randn(batch_size, k_neighbors, 4, 3)
    x_aa_mask = torch.zeros(batch_size, k_neighbors, dtype=torch.bool)
    seq_mask = torch.ones(batch_size, k_neighbors, dtype=torch.bool)
    logits = model(x, x_pos, x_aa_mask, seq_mask)

    assert logits.shape == (batch_size, 20)
