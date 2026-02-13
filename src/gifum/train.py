from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from .data import get_dataloaders
from .models import IPANetPredictor

try:  # pragma: no cover - optional dependency behavior.
    import wandb
except ImportError:  # pragma: no cover
    wandb = None


@dataclass
class EpochMetrics:
    avg_loss: float
    accuracy: float
    num_samples: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return out


def run_epoch(
    model: IPANetPredictor,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    epoch_info: str,
    description: str,
    debug: bool,
    max_debug_batches: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip_norm: float = 0.0,
) -> EpochMetrics:
    is_train = optimizer is not None

    if is_train:
        if hasattr(loader.dataset, "resample"):
            loader.dataset.resample()
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_steps = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch_info} {description}", dynamic_ncols=True)

    for batch_idx, raw_batch in enumerate(pbar):
        batch = _move_batch_to_device(raw_batch, device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(
                x_aa=batch["x"].float(),
                x_pos=batch["full_atom_pos"],
                x_aa_mask=batch["is_masked"],
                seq_mask=batch["seq_mask"],
            )
            loss = F.cross_entropy(logits, batch["center_label"])

            if is_train:
                loss.backward()
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

        batch_size = batch["center_label"].shape[0]
        predicted = logits.argmax(dim=-1)

        total_loss += loss.item() * batch_size
        total_samples += batch_size
        total_correct += (predicted == batch["center_label"]).sum().item()
        total_steps += 1

        batch_acc = (predicted == batch["center_label"]).float().mean().item()
        batch_ppl = math.exp(min(loss.item(), 20.0))
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{batch_acc:.2f}", ppl=f"{batch_ppl:.2f}")

        if debug and (batch_idx + 1) >= max_debug_batches:
            break

    if total_steps == 0 or total_samples == 0:
        return EpochMetrics(avg_loss=0.0, accuracy=0.0, num_samples=0)

    avg_loss = total_loss / total_samples
    accuracy = 100.0 * total_correct / total_samples
    return EpochMetrics(avg_loss=avg_loss, accuracy=accuracy, num_samples=total_samples)


def maybe_init_wandb(cfg: DictConfig):
    if not bool(cfg.wandb.enabled):
        return None
    if wandb is None:
        raise ImportError("wandb is enabled in config but not installed.")

    return wandb.init(
        project=cfg.wandb.project,
        name=("DEBUG-" + cfg.wandb.run_name) if cfg.runtime.debug else cfg.wandb.run_name,
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
    )


def maybe_wandb_log(run, payload: dict[str, float]) -> None:
    if run is not None:
        run.log(payload)


def validate_cfg_paths(cfg: DictConfig) -> None:
    required_paths = {
        "data.train_data_dir": cfg.data.train_data_dir,
        "data.val_data_dir": cfg.data.val_data_dir,
        "data.index_parquet_path": cfg.data.index_parquet_path,
    }
    for field_name, path in required_paths.items():
        if not path:
            raise ValueError(f"{field_name} must be set in config.")
        if not Path(path).exists():
            raise FileNotFoundError(f"{field_name} does not exist: {path}")


def load_model_weights_if_needed(model: IPANetPredictor, cfg: DictConfig, device: torch.device) -> None:
    load_weights = cfg.model.get("load_weights")
    if not load_weights:
        return

    checkpoint = torch.load(load_weights, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)


@hydra.main(config_path="config", config_name="pretrain", version_base=None)
def _hydra_main(cfg: DictConfig) -> None:
    validate_cfg_paths(cfg)
    set_seed(int(cfg.project.seed))

    if cfg.runtime.debug:
        cfg.training.epochs = min(int(cfg.training.epochs), 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(OmegaConf.to_yaml(cfg))

    if not (cfg.training.use_monomer_data or cfg.training.use_complex_data):
        raise ValueError("Enable at least one of training.use_monomer_data or training.use_complex_data")

    run = maybe_init_wandb(cfg)

    monomer_train_loader, monomer_val_loader = get_dataloaders(cfg, mode="monomer")
    complex_train_loader, complex_val_loader = get_dataloaders(cfg, mode="complex")

    model = IPANetPredictor(
        hidden_dim=cfg.model.hidden_dim,
        ipa_dim=cfg.model.ipa_dim,
        ipa_pairwise_dim=cfg.model.ipa_pairwise_dim,
        ipa_heads=cfg.model.ipa_heads,
        ipa_depth=cfg.model.ipa_depth,
        ipa_qk_points=cfg.model.ipa_qk_points,
        ipa_v_points=cfg.model.ipa_v_points,
        dropout=cfg.model.dropout,
    ).to(device)

    load_model_weights_if_needed(model, cfg, device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
    )

    checkpoint_dir = Path(cfg.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    for epoch_idx in range(int(cfg.training.epochs)):
        epoch = epoch_idx + 1
        epoch_info = f"{epoch}/{cfg.training.epochs}"
        print(f"\n=== Epoch {epoch_info} ===")

        if cfg.training.use_monomer_data:
            mono_train = run_epoch(
                model=model,
                loader=monomer_train_loader,
                optimizer=optimizer,
                device=device,
                epoch_info=epoch_info,
                description="Train Monomer",
                debug=bool(cfg.runtime.debug),
                max_debug_batches=int(cfg.training.max_debug_batches),
                grad_clip_norm=float(cfg.training.grad_clip_norm),
            )
            print(
                f"Monomer Train: loss={mono_train.avg_loss:.4f}, "
                f"ppl={math.exp(min(mono_train.avg_loss, 20.0)):.2f}, acc={mono_train.accuracy:.2f}%"
            )
            maybe_wandb_log(
                run,
                {
                    "epoch": epoch,
                    "train/monomer_loss": mono_train.avg_loss,
                    "train/monomer_acc": mono_train.accuracy,
                },
            )

        if cfg.training.use_complex_data:
            cplx_train = run_epoch(
                model=model,
                loader=complex_train_loader,
                optimizer=optimizer,
                device=device,
                epoch_info=epoch_info,
                description="Train Complex",
                debug=bool(cfg.runtime.debug),
                max_debug_batches=int(cfg.training.max_debug_batches),
                grad_clip_norm=float(cfg.training.grad_clip_norm),
            )
            print(
                f"Complex Train: loss={cplx_train.avg_loss:.4f}, "
                f"ppl={math.exp(min(cplx_train.avg_loss, 20.0)):.2f}, acc={cplx_train.accuracy:.2f}%"
            )
            maybe_wandb_log(
                run,
                {
                    "epoch": epoch,
                    "train/complex_loss": cplx_train.avg_loss,
                    "train/complex_acc": cplx_train.accuracy,
                },
            )

        val_loss_weighted_sum = 0.0
        val_samples = 0

        if cfg.training.use_monomer_data:
            mono_val = run_epoch(
                model=model,
                loader=monomer_val_loader,
                optimizer=None,
                device=device,
                epoch_info=epoch_info,
                description="Val Monomer",
                debug=bool(cfg.runtime.debug),
                max_debug_batches=int(cfg.training.max_debug_batches),
            )
            val_loss_weighted_sum += mono_val.avg_loss * mono_val.num_samples
            val_samples += mono_val.num_samples
            print(
                f"Monomer Val: loss={mono_val.avg_loss:.4f}, "
                f"ppl={math.exp(min(mono_val.avg_loss, 20.0)):.2f}, acc={mono_val.accuracy:.2f}%"
            )
            maybe_wandb_log(
                run,
                {
                    "epoch": epoch,
                    "val/monomer_loss": mono_val.avg_loss,
                    "val/monomer_acc": mono_val.accuracy,
                },
            )

        if cfg.training.use_complex_data:
            cplx_val = run_epoch(
                model=model,
                loader=complex_val_loader,
                optimizer=None,
                device=device,
                epoch_info=epoch_info,
                description="Val Complex",
                debug=bool(cfg.runtime.debug),
                max_debug_batches=int(cfg.training.max_debug_batches),
            )
            val_loss_weighted_sum += cplx_val.avg_loss * cplx_val.num_samples
            val_samples += cplx_val.num_samples
            print(
                f"Complex Val: loss={cplx_val.avg_loss:.4f}, "
                f"ppl={math.exp(min(cplx_val.avg_loss, 20.0)):.2f}, acc={cplx_val.accuracy:.2f}%"
            )
            maybe_wandb_log(
                run,
                {
                    "epoch": epoch,
                    "val/complex_loss": cplx_val.avg_loss,
                    "val/complex_acc": cplx_val.accuracy,
                },
            )

        if val_samples == 0:
            print("No validation samples processed; skipping checkpoint comparison.")
            continue

        final_val_loss = val_loss_weighted_sum / val_samples
        final_val_ppl = math.exp(min(final_val_loss, 20.0))
        print(f"Final Val: loss={final_val_loss:.4f}, ppl={final_val_ppl:.2f}")
        maybe_wandb_log(
            run,
            {
                "epoch": epoch,
                "val/final_loss": final_val_loss,
                "val/final_ppl": final_val_ppl,
            },
        )

        latest_path = checkpoint_dir / "latest.pt"
        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": final_val_loss,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }
        torch.save(checkpoint_payload, latest_path)

        if final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_path = checkpoint_dir / "best.pt"
            torch.save(checkpoint_payload, best_path)
            print(f"Saved new best checkpoint: {best_path}")

    if run is not None:
        run.finish()


def main() -> None:
    _hydra_main()


if __name__ == "__main__":
    main()
