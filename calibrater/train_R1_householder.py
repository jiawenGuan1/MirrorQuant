import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, SubsetRandomSampler


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "fake_quant"))

from dataloader import R1Dataset
import hf_cache_utils
import model_utils
import rotation_utils
from goc_init import near_identity_init
from goc_loss import activation_quant_error, quant_preference_loss
from householder_rotation import HouseholderResidualRotation
from rotation_utils import get_orthogonal_matrix
from utils import supported_datasets


def model_name_for_path(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def load_model_config(args):
    kwargs = {"use_auth_token": args.hf_token} if args.hf_token else {}
    return transformers.AutoConfig.from_pretrained(
        args.model, **hf_cache_utils.with_model_cache(args.model, kwargs)
    )


def build_base_matrix(args, device: torch.device) -> torch.Tensor | None:
    if args.base_r1_path:
        obj = torch.load(args.base_r1_path, map_location="cpu", weights_only=True)
        base = obj["R1"] if isinstance(obj, dict) and "R1" in obj else obj
        expected = (args.hidden_size, args.hidden_size)
        if tuple(base.shape) != expected:
            raise ValueError(f"base R1 has shape {tuple(base.shape)}, expected {expected}")
        return base.to(device=device, dtype=torch.float32)
    if args.base_mode == "none":
        return None
    if args.base_mode == "identity":
        return torch.eye(args.hidden_size, device=device, dtype=torch.float32)
    if args.base_mode != "hadamard":
        raise ValueError("the compact R1 pipeline supports only hadamard, identity, or none")
    return get_orthogonal_matrix(args.hidden_size, "hadamard", device).float()


def build_optimizer(model: torch.nn.Module, args):
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optim == "adam":
        return torch.optim.Adam(params, lr=args.lr)
    if args.optim == "adamw":
        return torch.optim.AdamW(params, lr=args.lr)
    if args.optim == "sgd":
        return torch.optim.SGD(params, lr=args.lr, momentum=args.mom)
    raise ValueError(f"unsupported optimizer: {args.optim}")


def compute_rotation_loss(outputs: torch.Tensor, args) -> torch.Tensor:
    return quant_preference_loss(
        outputs,
        bits=args.aq_bits,
        group_size=args.group_size,
        asym=args.aq_asym,
        clip_ratio=args.aq_clip_ratio,
        aq_lambda=args.pref_aq_lambda,
        scale_lambda=args.pref_scale_lambda,
        zero_lambda=args.pref_zero_lambda,
        range_lambda=args.pref_range_lambda,
        round_lambda=args.pref_round_lambda,
        eps=args.eps,
    )


def apply_rotation_transpose_to_basis(model, basis: torch.Tensor) -> torch.Tensor:
    return model.apply_transpose_to_basis(basis)


def load_v_output_weights(args, device: torch.device) -> list[torch.Tensor] | None:
    if args.loss_type != "v_output_aware_quant_pref":
        return None
    print(f"---> loading fused v_proj weights for v-output-aware loss: {args.model}")
    hf_model = model_utils.get_model(args.model, args.hf_token)
    hf_model.eval()
    rotation_utils.fuse_layer_norms(hf_model)
    weights = []
    for layer_id, layer in enumerate(model_utils.get_layers(hf_model)):
        weight = layer.self_attn.v_proj.weight.detach().to(device=device, dtype=torch.float32).contiguous()
        if weight.shape[1] != args.hidden_size:
            raise ValueError(f"layer {layer_id} v_proj input dim is {weight.shape[1]}")
        weights.append(weight)
    del hf_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return weights


def compute_v_output_aware_loss(model, batch, weights, args, device):
    if args.v_lambda <= 0:
        return None
    if weights is None or not isinstance(batch, dict):
        raise ValueError("v-output-aware training requires metadata-enabled R1 data")

    samples = batch["sample"]
    layer_ids = batch["layer_id"]
    q_indices = torch.nonzero(batch["is_qproj"].bool(), as_tuple=False).flatten()
    if q_indices.numel() == 0:
        return None
    if args.v_max_q_samples_per_batch > 0 and q_indices.numel() > args.v_max_q_samples_per_batch:
        q_indices = q_indices[torch.randperm(q_indices.numel())[: args.v_max_q_samples_per_batch]]

    losses = []
    for sample_idx in q_indices.tolist():
        layer_id = int(layer_ids[sample_idx])
        x = samples[sample_idx].float().reshape(-1, args.hidden_size)
        if args.v_tokens_per_sample > 0 and x.shape[0] > args.v_tokens_per_sample:
            x = x[torch.randperm(x.shape[0])[: args.v_tokens_per_sample]]
        x = x.to(device=device, non_blocking=True)
        rotated = model(x)
        q_err = activation_quant_error(
            rotated,
            bits=args.aq_bits,
            group_size=args.group_size,
            asym=args.aq_asym,
            clip_ratio=args.aq_clip_ratio,
            detach_quant=True,
            eps=args.eps,
        )
        unrotated_err = apply_rotation_transpose_to_basis(model, q_err.T).T
        weight = weights[layer_id].to(device=device, dtype=unrotated_err.dtype)
        err_out = unrotated_err.matmul(weight.T)
        with torch.no_grad():
            teacher_out = x.matmul(weight.T)
            denom = teacher_out.pow(2).mean(dim=-1).clamp_min(args.v_loss_eps)
        losses.append((err_out.pow(2).mean(dim=-1) / denom).mean())
    return torch.stack(losses).mean() if losses else None


def iter_token_chunks(samples: torch.Tensor, args, device: torch.device):
    samples = samples.float().reshape(-1, args.hidden_size)
    if args.token_batch_size <= 0 or args.token_batch_size >= samples.shape[0]:
        yield samples.to(device=device, non_blocking=True), samples.shape[0], samples.shape[0]
        return
    for chunk in samples.split(args.token_batch_size, dim=0):
        yield chunk.to(device=device, non_blocking=True), chunk.shape[0], samples.shape[0]


def train_one_batch(model, batch, args, device, v_output_weights):
    samples = batch["sample"] if isinstance(batch, dict) else batch
    total_tokens = samples.reshape(-1, args.hidden_size).shape[0]
    total_loss = None
    metrics = {
        "loss": torch.zeros((), device=device),
        "global": torch.zeros((), device=device),
        "vout": torch.zeros((), device=device),
    }
    for chunk, chunk_tokens, _ in iter_token_chunks(samples, args, device):
        raw = compute_rotation_loss(model(chunk), args)
        weighted = raw * (chunk_tokens / total_tokens) * args.global_loss_weight
        (weighted / args.accumulation_steps).backward()
        metrics["global"] += (raw * (chunk_tokens / total_tokens)).detach()
        total_loss = weighted.detach() if total_loss is None else total_loss + weighted.detach()

    vout = compute_v_output_aware_loss(model, batch, v_output_weights, args, device)
    if vout is not None:
        weighted = args.v_lambda * vout
        (weighted / args.accumulation_steps).backward()
        metrics["vout"] = vout.detach()
        total_loss = weighted.detach() if total_loss is None else total_loss + weighted.detach()
    metrics["loss"] = total_loss
    return metrics


def build_dataloader(dataset, indices, args):
    kwargs = {
        "dataset": dataset,
        "sampler": SubsetRandomSampler(indices),
        "batch_size": args.bsz,
        "pin_memory": torch.cuda.is_available(),
    }
    if args.num_workers > 0:
        kwargs.update(num_workers=args.num_workers, prefetch_factor=args.prefetch_factor, persistent_workers=True)
    return DataLoader(**kwargs)


@torch.no_grad()
def evaluate_rotation_loss(model, eval_batch, args, device):
    if eval_batch is None:
        return None
    was_training = model.training
    model.eval()
    total = None
    for chunk, chunk_tokens, total_tokens in iter_token_chunks(eval_batch, args, device):
        value = compute_rotation_loss(model(chunk), args) * (chunk_tokens / total_tokens)
        total = value.detach() if total is None else total + value.detach()
    if was_training:
        model.train()
    return total


def collect_eval_batch(dataset, args, device):
    if args.eval_tokens <= 0:
        return None
    rng = np.random.default_rng(args.seed + 1000003)
    count = min(args.eval_files, len(dataset))
    indices = rng.choice(len(dataset), size=count, replace=False)
    chunks = []
    collected = 0
    for idx in indices:
        item = dataset[int(idx)]
        sample = item["sample"] if isinstance(item, dict) else item
        sample = sample.float().reshape(-1, args.hidden_size)
        take = min(args.eval_tokens - collected, sample.shape[0])
        if take <= 0:
            break
        chunks.append(sample[:take])
        collected += take
    if not chunks:
        return None
    return torch.cat(chunks, dim=0).to(device=device, non_blocking=True)


def initialize_householders(model, args, device):
    if args.init_type == "random" or args.k == 0:
        return
    if args.init_type != "near_identity":
        raise ValueError("the compact R1 pipeline supports init_type=random or near_identity")
    if args.k % 2:
        print("---> warning: odd k leaves the final reflection non-canceling")
    model.v.data.copy_(near_identity_init(
        hidden_size=args.hidden_size,
        k=args.k,
        device=device,
        dtype=model.v.dtype,
        noise_scale=args.near_identity_eps,
    ))


def train_R1_householder(dataset: R1Dataset, args) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_matrix = build_base_matrix(args, device)
    model = HouseholderResidualRotation(
        hidden_size=args.hidden_size,
        k=args.k,
        base_matrix=base_matrix,
        eps=args.eps,
    ).to(device)
    initialize_householders(model, args, device)
    v_output_weights = load_v_output_weights(args, device)
    eval_batch = collect_eval_batch(dataset, args, device)
    initial = evaluate_rotation_loss(model, eval_batch, args, device)
    if initial is not None:
        print(f"---> Initial Eval Loss: {initial.item():.6f}")

    optimizer = build_optimizer(model, args)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.ep, eta_min=0.0) if args.cos_lr else None
    num_samples = min(len(dataset), max(1, int(len(dataset) * args.train_subset_size)))
    print("---> start training R1 Householder")
    print(f"---> hidden_size={args.hidden_size}, k={args.k}, base={args.base_mode}, loss={args.loss_type}")

    for epoch in range(args.ep):
        rng = np.random.default_rng(args.seed + epoch)
        indices = rng.choice(len(dataset), size=num_samples, replace=False)
        optimizer.zero_grad(set_to_none=True)
        logs = []
        pending = 0
        for batch in build_dataloader(dataset, indices, args):
            logs.append(train_one_batch(model, batch, args, device, v_output_weights))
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
        mean = {key: torch.stack([x[key] for x in logs]).mean() for key in logs[0]}
        eval_loss = evaluate_rotation_loss(model, eval_batch, args, device)
        message = f"Epoch [{epoch + 1}/{args.ep}], Loss: {mean['loss'].item():.6f}, Global: {mean['global'].item():.6f}, Vout: {mean['vout'].item():.6f}"
        if eval_loss is not None:
            message += f", Eval Loss: {eval_loss.item():.6f}"
        if scheduler is not None:
            message += f", LR: {scheduler.get_last_lr()[0]:.4e}"
        print(message)

    print("---> R1 Householder training done")
    model.eval()
    dense = model.materialize_dense(device=device, dtype=torch.float32)
    print(f"---> materialized R1 orthogonality max error: {model.orthogonality_error().item():.4e}")
    return dense.detach().cpu()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--calib_dataset", default="wikitext2", choices=supported_datasets)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--calib_sample", type=int, default=128)
    parser.add_argument("--data_root", default=str(REPO_ROOT / "data"))
    parser.add_argument("--hf_token", default=None)
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--ep", type=int, default=20)
    parser.add_argument("--bsz", type=int, default=64)
    parser.add_argument("--train_subset_size", type=float, default=0.1)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mom", type=float, default=0.9)
    parser.add_argument("--optim", default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--cos_lr", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=3)
    parser.add_argument("--token_batch_size", type=int, default=0)
    parser.add_argument("--base_mode", default="hadamard", choices=["hadamard", "identity", "none"])
    parser.add_argument("--base_r1_path", default="")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--group_size", type=int, default=-1)
    parser.add_argument("--loss_type", default="v_output_aware_quant_pref", choices=["quant_pref", "v_output_aware_quant_pref"])
    parser.add_argument("--aq_bits", type=int, default=4)
    parser.add_argument("--aq_asym", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--aq_clip_ratio", type=float, default=0.9)
    parser.add_argument("--pref_aq_lambda", type=float, default=1.0)
    parser.add_argument("--pref_scale_lambda", type=float, default=0.1)
    parser.add_argument("--pref_zero_lambda", type=float, default=0.05)
    parser.add_argument("--pref_range_lambda", type=float, default=0.05)
    parser.add_argument("--pref_round_lambda", type=float, default=0.0)
    parser.add_argument("--global_loss_weight", type=float, default=1.0)
    parser.add_argument("--v_lambda", type=float, default=0.1)
    parser.add_argument("--v_tokens_per_sample", type=int, default=128)
    parser.add_argument("--v_max_q_samples_per_batch", type=int, default=16)
    parser.add_argument("--v_loss_eps", type=float, default=1e-6)
    parser.add_argument("--init_type", default="near_identity", choices=["random", "near_identity"])
    parser.add_argument("--near_identity_eps", type=float, default=1e-3)
    parser.add_argument("--eval_files", type=int, default=16)
    parser.add_argument("--eval_tokens", type=int, default=2048)
    parser.add_argument("--save_model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_root", default=str(REPO_ROOT / "data" / "trained_rotation"))
    parser.add_argument("--save_file_name", default="")
    args = parser.parse_args()

    config = load_model_config(args)
    args.hidden_size = args.hidden_size or config.hidden_size
    args.num_hidden_layers = config.num_hidden_layers
    model_name = model_name_for_path(args.model)
    args.data_path = str(Path(args.data_root) / "train_data" / f"{args.calib_dataset}_{args.calib_sample}samples" / model_name / "r1_train")
    args.save_folder = args.save_file_name or f"householder.k{args.k}.{args.base_mode}.{args.loss_type}.{args.optim}.{args.lr}.{args.ep}.{args.bsz}"
    args.save_path = str(Path(args.save_root) / f"{args.calib_dataset}_{args.nsamples}samples" / model_name / "r1" / args.save_folder)
    return args


def main():
    args = parse_args()
    transformers.set_seed(args.seed)
    print(f"---> data path: {args.data_path}")
    dataset = R1Dataset(args.data_path, nsamples=args.nsamples, return_metadata=args.loss_type == "v_output_aware_quant_pref")
    if not len(dataset):
        raise RuntimeError(f"no R1 calibration files found in {args.data_path}")
    start = datetime.now()
    r1 = train_R1_householder(dataset, args)
    print(f"---> Training time: {datetime.now() - start}")
    if args.save_model:
        save_path = Path(args.save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        save_file = save_path / f"{args.save_folder}.pt"
        torch.save({"R1": r1}, save_file)
        print(f"---> R1 has been saved in: {save_file}")


if __name__ == "__main__":
    main()
