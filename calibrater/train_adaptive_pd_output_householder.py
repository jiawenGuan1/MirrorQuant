import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fake_quant"))

import hadamard_utils
from adaptive_hh_train_utils import HouseholderChain, discover_layer_ids, make_optimizer, make_scheduler, save_checkpoint, tensor_loader
from goc_loss import activation_quant_error, activation_quant_loss


def apply_chain_transpose(x: torch.Tensor, model: HouseholderChain) -> torch.Tensor:
    for idx in reversed(range(model.k)):
        v = model.v[idx].to(dtype=x.dtype)
        u = v / (v.norm(p=2) + model.eps)
        x = x - 2.0 * x.matmul(u).unsqueeze(-1) * u
    return x


def output_projection_loss(z: torch.Tensor, model: HouseholderChain, basis: torch.Tensor, args) -> torch.Tensor:
    # R4 caches are [batch, token, hidden]; the metric is token-wise.
    z = z.reshape(-1, z.shape[-1])
    error = activation_quant_error(
        z,
        bits=args.bits,
        group_size=args.group_size,
        asym=args.asym,
        clip_ratio=args.clip_ratio,
        detach_quant=True,
        eps=args.eps,
    )
    error = apply_chain_transpose(error, model)
    reference = apply_chain_transpose(z, model)
    projected_error = error.matmul(basis)
    with torch.no_grad():
        projected_reference = reference.matmul(basis)
        denominator = projected_reference.pow(2).mean(dim=-1).clamp_min(args.eps)
    return (projected_error.pow(2).mean(dim=-1) / denominator).mean()


def train_layer(layer_id: int, x: torch.Tensor, basis: torch.Tensor, args, device):
    hidden_size = x.shape[-1]
    had_k_matrix, had_k = hadamard_utils.get_hadK(hidden_size)
    if had_k_matrix is not None:
        had_k_matrix = had_k_matrix.to(device)
    torch.manual_seed(args.seed + 15485863 + layer_id)
    model = HouseholderChain(
        hidden_size=hidden_size,
        k=args.k,
        init_type=args.init_type,
        near_identity_eps=args.near_identity_eps,
        eps=args.eps,
    ).to(device)
    basis = basis.to(device=device, dtype=torch.float32).contiguous()
    optimizer = make_optimizer(model.parameters(), args.optim, args.lr, args.mom)
    scheduler = make_scheduler(optimizer, args.cos_lr, args.ep)
    loader = tensor_loader(x, args.bsz, shuffle=True)
    print(f"---> start training R4 layer {layer_id}, k={args.k}, hidden={hidden_size}, rank={basis.shape[-1]}")

    model.train()
    for epoch in range(args.ep):
        total = total_out = total_aq = total_rot = 0.0
        count = 0
        optimizer.zero_grad(set_to_none=True)
        for (batch,) in loader:
            batch = batch.to(device=device, dtype=torch.float32)
            base = hadamard_utils.matmul_hadU_cuda(batch, had_k_matrix, had_k) if batch.is_cuda else hadamard_utils.matmul_hadU(batch)
            rotated = model(base)
            output_loss = output_projection_loss(rotated, model, basis, args)
            activation_loss = activation_quant_loss(
                rotated,
                bits=args.bits,
                group_size=args.group_size,
                asym=args.asym,
                clip_ratio=args.clip_ratio,
                eps=args.eps,
            )
            residual_loss = ((rotated - base).pow(2).mean(dim=-1) / base.pow(2).mean(dim=-1).clamp_min(args.eps)).mean()
            loss = args.output_lambda * output_loss + args.aq_lambda * activation_loss + args.rotation_lambda * residual_loss
            (loss / args.accumulation_steps).backward()
            count += 1
            total += float(loss.detach())
            total_out += float(output_loss.detach())
            total_aq += float(activation_loss.detach())
            total_rot += float(residual_loss.detach())
            if count % args.accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if count % args.accumulation_steps:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        denominator = max(count, 1)
        print(
            f"Epoch [{epoch + 1}/{args.ep}], Loss: {total / denominator:.8f}, "
            f"Out: {total_out / denominator:.8f}, AQ: {total_aq / denominator:.8f}, "
            f"Rot: {total_rot / denominator:.8f}"
        )
    model.eval()
    print(f"---> layer {layer_id} output-aware R4 done, ortho_err={model.orthogonality_error().item():.4e}")
    return model.v.detach().cpu().float()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--basis_path", type=Path, required=True)
    parser.add_argument("--save_path", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--ep", type=int, default=20)
    parser.add_argument("--bsz", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--mom", type=float, default=0.9)
    parser.add_argument("--optim", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--cos_lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--init_type", choices=["near_identity", "random"], default="near_identity")
    parser.add_argument("--near_identity_eps", type=float, default=1e-3)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=-1)
    parser.add_argument("--asym", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clip_ratio", type=float, default=0.9)
    parser.add_argument("--aq_lambda", type=float, default=0.05)
    parser.add_argument("--output_lambda", type=float, default=1.0)
    parser.add_argument("--rotation_lambda", type=float, default=0.001)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer_ids = discover_layer_ids(args.data_path, "down")
    if not layer_ids:
        raise RuntimeError(f"no layer_*_down.pt files found in {args.data_path}")
    if not args.basis_path.is_dir():
        raise RuntimeError(f"basis path does not exist: {args.basis_path}")

    save_dict = {}
    for layer_id in layer_ids:
        x = torch.load(args.data_path / f"layer_{layer_id}_down.pt", map_location="cpu", weights_only=True)
        basis_obj = torch.load(
            args.basis_path / f"layer_{layer_id}_mlp_down_proj_output_basis.pt",
            map_location="cpu",
            weights_only=True,
        )
        vectors = train_layer(layer_id, x, basis_obj["basis"].float(), args, device)
        save_dict[f"model.layers.{layer_id}.mlp.P_d_householder"] = vectors
        del x, basis_obj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata["kind"] = "adaptive_pd_output_householder"
    with open(args.data_path / "meta.json") as handle:
        metadata["data_meta"] = json.load(handle)
    with open(args.basis_path / "summary.json") as handle:
        metadata["basis_meta"] = json.load(handle)
    save_checkpoint(args.save_path, save_dict, metadata)
    print(f"---> saved output-aware R4: {args.save_path}")


if __name__ == "__main__":
    main()
