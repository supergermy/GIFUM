from __future__ import annotations

import multiprocessing
import os
from collections import OrderedDict
from functools import partial
from typing import Literal

import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def _get_residue_count(filepath: str, mode: Literal["monomer", "complex"] = "complex") -> int:
    """Load one `.pt` file and return how many residues are represented."""
    try:
        pt = torch.load(filepath)
        if mode == "complex":
            mask1 = pt["mask_chain_1"][..., ::4]
            mask2 = pt["mask_chain_2"][..., ::4]
            return int(pt["S"][mask1].shape[0] + pt["S"][mask2].shape[0])
        return int(pt["S"].shape[0])
    except Exception as exc:  # pragma: no cover - defensive data guard.
        print(f"Warning: failed reading {filepath}: {exc}")
        return 0


class ProteinNeighborhoodDataset(Dataset):
    """Neighborhood dataset used for masked center-residue prediction."""

    def __init__(
        self,
        data_dir: str,
        index_parquet_path: str,
        split: Literal["train", "val"],
        k_neighbors: int,
        preprocess_workers: int,
        mode: Literal["monomer", "complex"],
        sample_per_cluster: bool,
        debug: bool = False,
        debug_max_files: int = 50,
        cache_size: int = 128,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.index_parquet_path = index_parquet_path
        self.split = split
        self.k_neighbors = k_neighbors
        self.preprocess_workers = preprocess_workers
        self.mode = mode
        self.sample_per_cluster = sample_per_cluster
        self.debug = debug
        self.debug_max_files = debug_max_files
        self.cache_size = cache_size

        self.pinder_df = pd.read_parquet(index_parquet_path)
        self.protein_cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

        self.file_paths: list[str] = []
        self.residue_map: list[tuple[int, int]] = []
        self._build_dataset_index()

    def _build_dataset_index(self) -> None:
        if self.sample_per_cluster:
            sampled_df = self.pinder_df.groupby("cluster_id", observed=True).sample(n=1)
        else:
            sampled_df = self.pinder_df

        if self.split == "train":
            filenames = [f"{id_val}.pt" for id_val in sampled_df["id"]]
        else:
            filenames = [f"{id_val}_0001.pt" for id_val in sampled_df["id"]]

        potential_paths = [os.path.join(self.data_dir, fname) for fname in filenames]
        self.file_paths = [path for path in potential_paths if os.path.exists(path)]

        if self.debug:
            self.file_paths = self.file_paths[: self.debug_max_files]

        if not self.file_paths:
            raise ValueError(
                f"No dataset files found for split='{self.split}', mode='{self.mode}' in '{self.data_dir}'."
            )

        map_fn = partial(_get_residue_count, mode=self.mode)
        if self.preprocess_workers > 1:
            with multiprocessing.Pool(processes=self.preprocess_workers) as pool:
                residue_counts = list(
                    tqdm(
                        pool.imap(map_fn, self.file_paths),
                        total=len(self.file_paths),
                        desc=f"Indexing {self.split}-{self.mode}",
                    )
                )
        else:
            residue_counts = [map_fn(path) for path in tqdm(self.file_paths, desc=f"Indexing {self.split}-{self.mode}")]

        self.residue_map = []
        for protein_idx, residue_count in enumerate(residue_counts):
            for residue_idx in range(residue_count):
                self.residue_map.append((protein_idx, residue_idx))

        if not self.residue_map:
            raise ValueError(f"Residue map is empty for split='{self.split}', mode='{self.mode}'.")

    def resample(self) -> None:
        if not self.sample_per_cluster:
            return
        self._build_dataset_index()
        self.protein_cache.clear()

    def __len__(self) -> int:
        return len(self.residue_map)

    def _load_protein(self, protein_path: str) -> dict[str, torch.Tensor]:
        cached = self.protein_cache.get(protein_path)
        if cached is not None:
            self.protein_cache.move_to_end(protein_path)
            return cached

        data_pt = torch.load(protein_path)
        self.protein_cache[protein_path] = data_pt
        if len(self.protein_cache) > self.cache_size:
            self.protein_cache.popitem(last=False)
        return data_pt

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        protein_idx, residue_idx_in_map = self.residue_map[idx]
        protein_path = self.file_paths[protein_idx]
        data_pt = self._load_protein(protein_path)

        if self.mode == "complex":
            mask1 = data_pt["mask_chain_1"][..., ::4]
            mask2 = data_pt["mask_chain_2"][..., ::4]
            s1, s2 = data_pt["S"][mask1], data_pt["S"][mask2]
            x1, x2 = data_pt["X"][mask1], data_pt["X"][mask2]
            s = torch.cat([s1, s2], dim=0)
            x = torch.cat([x1, x2], dim=0)
        else:
            s = data_pt["S"]
            x = data_pt["X"]

        num_residues = s.shape[0]
        center_idx = min(residue_idx_in_map, num_residues - 1)

        ca_coords = x[:, 1, :]
        k = min(self.k_neighbors, num_residues)

        distances = torch.norm(ca_coords - ca_coords[center_idx], dim=1, p=2)
        _, neighbor_indices = torch.topk(distances, k, largest=False)

        node_s = s[neighbor_indices]
        node_x = x[neighbor_indices]
        center_label = node_s[0].clone().long()

        return {
            "x": node_s.long(),
            "full_atom_pos": node_x,
            "center_label": center_label,
        }


class CollatorForPaddingAndMasking:
    def __init__(
        self,
        k_neighbors: int,
        num_amino_acids: int = 20,
        mask_rate: float = 0.15,
    ) -> None:
        self.k_neighbors = k_neighbors
        self.num_amino_acids = num_amino_acids
        self.mask_rate = mask_rate

    def __call__(self, batch_list: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        padded_x_list = []
        padded_pos_list = []
        is_masked_list = []
        center_label_list = []
        seq_mask_list = []

        for item in batch_list:
            x_raw = item["x"]
            x_one_hot = F.one_hot(x_raw, num_classes=self.num_amino_acids).float()

            is_masked = torch.zeros(self.k_neighbors, dtype=torch.bool)
            if torch.rand(()) < self.mask_rate:
                is_masked[0] = True

            num_nodes = x_raw.shape[0]
            padded_x = torch.zeros(self.k_neighbors, self.num_amino_acids)
            padded_x[:num_nodes] = x_one_hot

            padded_pos = torch.zeros(self.k_neighbors, 4, 3)
            padded_pos[:num_nodes] = item["full_atom_pos"]

            seq_mask = torch.zeros(self.k_neighbors, dtype=torch.bool)
            seq_mask[:num_nodes] = True

            padded_x_list.append(padded_x)
            padded_pos_list.append(padded_pos)
            is_masked_list.append(is_masked)
            center_label_list.append(item["center_label"])
            seq_mask_list.append(seq_mask)

        return {
            "x": torch.stack(padded_x_list),
            "full_atom_pos": torch.stack(padded_pos_list),
            "is_masked": torch.stack(is_masked_list),
            "center_label": torch.stack(center_label_list),
            "seq_mask": torch.stack(seq_mask_list),
        }


def get_dataloaders(cfg: DictConfig, mode: Literal["monomer", "complex"]) -> tuple[DataLoader, DataLoader]:
    is_debug = bool(cfg.runtime.debug)

    collator = CollatorForPaddingAndMasking(
        k_neighbors=cfg.model.k_neighbors,
        mask_rate=cfg.pretraining.mask_rate,
    )

    preprocess_workers = int(cfg.data.get("preprocess_workers", cfg.data.num_workers))

    train_dataset = ProteinNeighborhoodDataset(
        data_dir=cfg.data.train_data_dir,
        index_parquet_path=cfg.data.index_parquet_path,
        split="train",
        k_neighbors=cfg.model.k_neighbors,
        preprocess_workers=preprocess_workers,
        debug=is_debug,
        mode=mode,
        sample_per_cluster=True,
        debug_max_files=cfg.runtime.debug_max_files,
    )

    val_dataset = ProteinNeighborhoodDataset(
        data_dir=cfg.data.val_data_dir,
        index_parquet_path=cfg.data.index_parquet_path,
        split="val",
        k_neighbors=cfg.model.k_neighbors,
        preprocess_workers=preprocess_workers,
        debug=is_debug,
        mode=mode,
        sample_per_cluster=False,
        debug_max_files=cfg.runtime.debug_max_files,
    )

    num_workers = int(cfg.data.num_workers)
    common_loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(cfg.data.pin_memory),
        "drop_last": True,
        "collate_fn": collator,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=bool(cfg.training.shuffle),
        **common_loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        **common_loader_kwargs,
    )

    return train_loader, val_loader
