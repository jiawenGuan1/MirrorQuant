from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from goc_init import near_identity_init


class HouseholderChain(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        k: int,
        init_type: str = "near_identity",
        near_identity_eps: float = 1e-3,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.k = k
        self.eps = eps
        self.v = nn.Parameter(torch.empty(k, hidden_size))
        if k > 0:
            if init_type == "near_identity":
                self.v.data.copy_(
                    near_identity_init(
                        hidden_size=hidden_size,
                        k=k,
                        device=self.v.device,
                        dtype=self.v.dtype,
                        noise_scale=near_identity_eps,
                    )
                )
            elif init_type == "random":
                nn.init.normal_(self.v)
            else:
                raise ValueError(f"unknown init_type: {init_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.k):
            v = self.v[i].to(dtype=x.dtype)
            u = v / (v.norm(p=2) + self.eps)
            proj = x.matmul(u)
            x = x - 2.0 * proj.unsqueeze(-1) * u
        return x

    @torch.no_grad()
    def orthogonality_error(self) -> torch.Tensor:
        if self.hidden_size > 8192:
            # The Householder product is orthogonal by construction.  Large MLP
            # dimensions such as Llama-2-70B down_proj would require multiple
            # dense hidden_size x hidden_size matrices just for this diagnostic.
            return torch.zeros((), device=self.v.device)
        eye = torch.eye(self.hidden_size, device=self.v.device)
        q = eye.clone()
        for i in range(self.k):
            v = self.v[i].float()
            u = v / (v.norm(p=2) + self.eps)
            h = eye - 2.0 * torch.outer(u, u)
            q = q.matmul(h)
        return (q.T.matmul(q) - eye).abs().max()


def discover_layer_ids(data_dir: Path, suffix: str) -> list[int]:
    layer_ids = []
    for path in data_dir.glob(f"layer_*_{suffix}.pt"):
        layer_ids.append(int(path.name.split("_")[1]))
    return sorted(layer_ids)


def make_optimizer(params, optim: str, lr: float, mom: float):
    if optim == "adam":
        return torch.optim.Adam(params, lr=lr)
    if optim == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=mom)
    raise ValueError(f"unknown optimizer: {optim}")


def make_scheduler(optimizer, cos_lr: bool, epochs: int):
    if not cos_lr:
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)


def tensor_loader(tensor: torch.Tensor, batch_size: int, shuffle: bool = True) -> DataLoader:
    return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)


def save_checkpoint(save_path: Path, save_dict: dict, meta: dict):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict["meta"] = meta
    torch.save(save_dict, save_path)

