import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import transformers
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "fake_quant"))

from dataloader import R2Dataset
from goc_init import near_identity_init
from goc_loss import _activation_quant_details, activation_quant_loss
from hf_cache_utils import with_model_cache
from rotation_utils import get_orthogonal_matrix
from utils import supported_datasets


def load_model_config(model: str, token: str | None):
    kwargs = {"token": token} if token else {}
    try:
        return transformers.AutoConfig.from_pretrained(model, **with_model_cache(model, kwargs))
    except TypeError:
        kwargs = {"use_auth_token": token} if token else {}
        return transformers.AutoConfig.from_pretrained(model, **with_model_cache(model, kwargs))


def build_base_matrix(hidden_size: int, head_num: int, kv_head: int, mode: str, device):
    head_dim = hidden_size // head_num
    if mode in ("identity", "none"):
        base = torch.eye(head_dim, device=device, dtype=torch.float32)
    else:
        base = get_orthogonal_matrix(head_dim, mode, device).float()
    return base.unsqueeze(0).repeat(kv_head, 1, 1)


class R2PerHeadHouseholder(nn.Module):
    """One shared Householder chain per KV head, expanded to its Q heads."""

    def __init__(self, hidden_size, head_num, kv_head, k, base_matrix, eps=1e-6):
        super().__init__()
        if hidden_size % head_num:
            raise ValueError("hidden_size must be divisible by head_num")
        if head_num % kv_head:
            raise ValueError("head_num must be divisible by kv_head")
        self.hidden_size = hidden_size
        self.head_num = head_num
        self.head_dim = hidden_size // head_num
        self.kv_head = kv_head
        self.k = k
        self.eps = eps
        expected = (kv_head, self.head_dim, self.head_dim)
        if tuple(base_matrix.shape) != expected:
            raise ValueError(f"base matrix has shape {tuple(base_matrix.shape)}, expected {expected}")
        self.register_buffer("base_matrix", base_matrix.detach().clone())
        self.v = nn.Parameter(torch.empty(kv_head, k, self.head_dim))
        nn.init.normal_(self.v)

    def expand_kv(self, value):
        return value[:, None].expand(self.kv_head, self.head_num // self.kv_head, *value.shape[1:]).reshape(self.head_num, *value.shape[1:])

    def forward(self, x):
        original_shape = x.shape
        x = x.reshape(-1, self.head_num, self.head_dim).transpose(0, 1)
        x = torch.matmul(x, self.expand_kv(self.base_matrix).to(dtype=x.dtype, device=x.device))
        vectors = self.expand_kv(self.v).to(dtype=x.dtype, device=x.device)
        for idx in range(self.k):
            u = vectors[:, idx] / (vectors[:, idx].norm(p=2, dim=-1, keepdim=True) + self.eps)
            projection = (x * u[:, None]).sum(dim=-1)
            x = x - 2.0 * projection.unsqueeze(-1) * u[:, None]
        return x.transpose(0, 1).reshape(original_shape)

    @torch.no_grad()
    def materialize_dense(self):
        identity = torch.eye(
            self.head_dim,
            device=self.v.device,
            dtype=torch.float32,
        ).expand(self.kv_head, -1, -1).clone()
        residual = identity.clone()
        for idx in range(self.k):
            v = self.v[:, idx].float()
            u = v / (v.norm(p=2, dim=-1, keepdim=True) + self.eps)
            h = identity - 2.0 * u.unsqueeze(-1) * u.unsqueeze(-2)
            residual = torch.matmul(residual, h)
        return torch.matmul(self.base_matrix.float(), residual)


def build_optimizer(module, args):
    params = [p for p in module.parameters() if p.requires_grad]
    if args.optim == "adam":
        return torch.optim.Adam(params, lr=args.lr)
    if args.optim == "adamw":
        return torch.optim.AdamW(params, lr=args.lr)
    return torch.optim.SGD(params, lr=args.lr, momentum=args.mom)


def gqa_balanced_activation_quant_loss(outputs, args):
    """Activation AQ loss with a within-KV-group query-head balance term."""
    details = _activation_quant_details(
        outputs,
        bits=args.aq_bits,
        group_size=args.group_size,
        asym=args.aq_asym,
        clip_ratio=args.aq_clip_ratio,
        eps=args.eps,
    )
    values = details["x"]
    error = details["err"]
    hidden_size = values.shape[-1]
    if hidden_size != args.hidden_size:
        raise ValueError(f"hidden size mismatch: outputs={hidden_size}, args={args.hidden_size}")
    if args.head_num % args.kv_head:
        raise ValueError(f"head_num={args.head_num} must be divisible by kv_head={args.kv_head}")

    head_dim = hidden_size // args.head_num
    if args.group_size > 0 and args.group_size != head_dim:
        raise ValueError(
            f"gqa_aq expects group_size to match head_dim ({head_dim}), got {args.group_size}"
        )

    values = values.reshape(-1, args.head_num, head_dim)
    error = error.reshape(-1, args.head_num, head_dim)
    head_loss = error.pow(2).mean(dim=-1) / values.pow(2).mean(dim=-1).clamp_min(args.eps)
    mean_loss = head_loss.mean()

    heads_per_group = args.head_num // args.kv_head
    grouped = head_loss.reshape(-1, args.kv_head, heads_per_group)
    if heads_per_group <= 1:
        balance_loss = mean_loss.new_zeros(())
    else:
        group_mean = grouped.mean(dim=-1)
        group_var = grouped.var(dim=-1, unbiased=False)
        balance_loss = (group_var / group_mean.pow(2).clamp_min(args.eps)).mean()

    if args.tail_lambda > 0:
        flat_loss = head_loss.reshape(-1)
        tail_count = max(1, int(torch.ceil(
            flat_loss.new_tensor((1.0 - args.tail_tau) * flat_loss.numel())
        ).item()))
        tail_loss = torch.topk(flat_loss, k=min(tail_count, flat_loss.numel())).values.mean()
    else:
        tail_loss = mean_loss.new_zeros(())
    return mean_loss + args.tail_lambda * tail_loss + args.gqa_balance_lambda * balance_loss


def train_layer(data_loader, layer_id, args, device):
    base = build_base_matrix(args.hidden_size, args.head_num, args.kv_head, args.base_mode, device)
    module = R2PerHeadHouseholder(
        args.hidden_size, args.head_num, args.kv_head, args.householder_k, base, args.eps
    ).to(device)
    if args.init_type == "near_identity" and args.householder_k > 0:
        for head in range(args.kv_head):
            module.v.data[head].copy_(near_identity_init(
                hidden_size=module.head_dim,
                k=args.householder_k,
                device=device,
                dtype=module.v.dtype,
                noise_scale=args.near_identity_eps,
                eps=args.eps,
            ))
    elif args.init_type != "random":
        raise ValueError("R2 supports init_type=random or near_identity")

    optimizer = build_optimizer(module, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.ep, eta_min=0.0) if args.cos_lr else None
    print(f"---> start training R2 layer {layer_id}")
    print(
        f"---> hidden_size={args.hidden_size}, head_num={args.head_num}, "
        f"kv_head={args.kv_head}, k={args.householder_k}, loss={args.loss_type}, "
        f"batch_size={args.bsz}, accumulation_steps={args.accumulation_steps}, "
        f"lr={args.lr}, seed={args.seed}"
    )
    module.train()
    for epoch in range(args.ep):
        losses = []
        pending = 0
        optimizer.zero_grad(set_to_none=True)
        for samples in data_loader:
            if isinstance(samples, (tuple, list)):
                samples = samples[0]
            outputs = module(samples.to(device=device).float())
            if args.loss_type == "gqa_aq":
                loss = gqa_balanced_activation_quant_loss(outputs, args)
            else:
                loss = activation_quant_loss(
                    outputs,
                    bits=args.aq_bits,
                    group_size=args.group_size,
                    asym=args.aq_asym,
                    clip_ratio=args.aq_clip_ratio,
                    eps=args.eps,
                )
            (loss / args.accumulation_steps).backward()
            losses.append(loss.detach())
            pending += 1
            if pending == args.accumulation_steps:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
        if pending:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        message = f"Epoch [{epoch + 1}/{args.ep}], Loss: {torch.stack(losses).mean().item():.6f}"
        if scheduler is not None:
            message += f", LR: {scheduler.get_last_lr()[0]:.4e}"
        print(message)
    module.eval()
    return module.materialize_dense().detach().cpu()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--calib_dataset", default="wikitext2", choices=supported_datasets)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--calib_sample", type=int, default=128)
    parser.add_argument("--save_root", default=str(REPO_ROOT / "data" / "trained_rotation"))
    parser.add_argument("--save_file_name", required=True)
    parser.add_argument("--r2_train_data_path", default="")
    parser.add_argument("--hf_token", default=None)
    parser.add_argument("--ep", type=int, default=20)
    parser.add_argument("--bsz", type=int, default=64)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--mom", type=float, default=0.9)
    parser.add_argument("--optim", default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--cos_lr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--loss_type", default="aq", choices=["aq", "gqa_aq"])
    parser.add_argument("--param_type", default="householder", choices=["householder"])
    parser.add_argument("--base_mode", default="hadamard", choices=["hadamard", "identity", "none"])
    parser.add_argument("--householder_k", type=int, default=4)
    parser.add_argument("--init_type", default="near_identity", choices=["random", "near_identity"])
    parser.add_argument("--near_identity_eps", type=float, default=1e-3)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--aq_bits", type=int, default=4)
    parser.add_argument("--aq_asym", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aq_clip_ratio", type=float, default=0.9)
    parser.add_argument("--tail_tau", type=float, default=0.90)
    parser.add_argument("--tail_lambda", type=float, default=0.25)
    parser.add_argument("--gqa_balance_lambda", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_model", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    config = load_model_config(args.model, args.hf_token)
    args.hidden_size = config.hidden_size
    args.head_num = config.num_attention_heads
    args.kv_head = getattr(config, "num_key_value_heads", args.head_num)
    args.hidden_layers = config.num_hidden_layers
    args.data_path = args.r2_train_data_path or str(
        Path(REPO_ROOT / "data" / "train_data" / f"{args.calib_dataset}_{args.calib_sample}samples" / model_name(args.model) / "r2_train")
    )
    args.save_path = str(Path(args.save_root) / f"{args.calib_dataset}_{args.nsamples}samples" / model_name(args.model) / "r2" / args.save_file_name)
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    return args


def model_name(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def main():
    args = parse_args()
    transformers.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"---> data path: {args.data_path}")
    print(f"---> start time: {datetime.now():%Y-%m-%d_%H:%M:%S}")
    result = {}
    start = datetime.now()
    for layer_id in range(args.hidden_layers):
        file_path = os.path.join(args.data_path, f"layer_{layer_id}_self_attn_o_proj.pt")
        dataset = R2Dataset(file_path, args.nsamples, device)
        loader = DataLoader(dataset, batch_size=args.bsz, shuffle=True)
        result[f"model.layers.{layer_id}.self_attn.R2"] = train_layer(loader, layer_id, args, device)
        print(f"---> layer {layer_id} R2 has been trained")
    if args.save_model:
        save_file = Path(args.save_path) / f"{args.save_file_name}.pt"
        torch.save(result, save_file)
        print(f"---> Save in: {save_file}")
    print(f"---> Training time: {datetime.now() - start}")


if __name__ == "__main__":
    main()
