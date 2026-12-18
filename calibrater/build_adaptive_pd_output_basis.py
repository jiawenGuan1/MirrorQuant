import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import transformers


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "fake_quant"))

import model_utils  # noqa: E402
import rotation_utils  # noqa: E402


def model_name_for_path(model: str) -> str:
    return model.rstrip("/").split("/")[-1]


def build_default_output_dir(args) -> Path:
    model_name = model_name_for_path(args.model)
    return (
        REPO_ROOT
        / "data"
        / "adaptive_hh_train_data"
        / f"{args.calib_dataset}_{args.nsamples}samples"
        / model_name
        / f"pd_output_basis_tau{args.energy_tau}_r{args.rank_min}_{args.rank_max}"
    )


@torch.no_grad()
def down_output_basis(
    weight: torch.Tensor,
    energy_tau: float,
    rank_min: int,
    rank_max: int,
    fixed_rank: int,
    save_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    # Linear convention: y = x @ W.T, W shape is [out_features, in_features].
    # For an activation quantization residual e, ||e @ W.T||^2 is governed by
    # W.T @ W. Computing eig(W.T @ W) would be 11008 x 11008 for LLaMA-2-7B.
    # Instead, eig(W @ W.T) is only hidden_size x hidden_size, and
    # B = W.T @ U_top satisfies B B.T = top eigenspace of W.T @ W.
    weight = weight.to(device=device, dtype=torch.float32)
    gram_out = weight.matmul(weight.T)
    evals, evecs = torch.linalg.eigh(gram_out)
    evals = evals.clamp_min(0.0)
    evals_desc = torch.flip(evals, dims=[0])
    evecs_desc = torch.flip(evecs, dims=[1])

    total = evals_desc.sum().clamp_min(1e-12)
    cumulative = torch.cumsum(evals_desc, dim=0) / total
    energy_rank = int(torch.searchsorted(cumulative, torch.tensor(energy_tau, device=device)).item()) + 1
    if fixed_rank > 0:
        rank = min(fixed_rank, weight.shape[0])
        rank_policy = "fixed_top_rank"
    else:
        rank = max(rank_min, min(rank_max, energy_rank, weight.shape[0]))
        rank_policy = "energy_clamped"

    basis = weight.T.matmul(evecs_desc[:, :rank])
    captured_energy = float(cumulative[rank - 1].item())
    metadata = {
        "rank": rank,
        "fixed_rank": fixed_rank,
        "rank_policy": rank_policy,
        "energy_rank": energy_rank,
        "captured_energy": captured_energy,
        "energy_tau": energy_tau,
        "rank_min": rank_min,
        "rank_max": rank_max,
        "out_features": weight.shape[0],
        "in_features": weight.shape[1],
    }
    return basis.to(dtype=save_dtype, device="cpu"), metadata


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--calib_dataset", type=str, default="wikitext2")
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--r1_path", type=str, required=True)
    parser.add_argument("--r2_path", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--energy_tau", type=float, default=0.90)
    parser.add_argument("--rank_min", type=int, default=64)
    parser.add_argument("--rank_max", type=int, default=256)
    parser.add_argument("--fixed_rank", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    args = parser.parse_args()

    if not 0.0 < args.energy_tau <= 1.0:
        raise ValueError("--energy_tau must be in (0, 1]")
    if args.rank_min <= 0 or args.rank_max < args.rank_min:
        raise ValueError("rank bounds must satisfy 0 < rank_min <= rank_max")
    if args.fixed_rank < 0:
        raise ValueError("--fixed_rank must be >= 0")

    save_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.save_dtype]
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    output_dir = args.output_dir or build_default_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    transformers.set_seed(0)
    print(f"---> start time: {datetime.now()}")
    print(f"---> loading model: {args.model}")
    model = model_utils.get_model(args.model, args.hf_token)
    model.eval()

    print("---> fuse norms and rotate model before collecting down_proj output basis")
    rotation_utils.fuse_layer_norms(model)
    rotation_args = argparse.Namespace(
        r1_path=args.r1_path,
        r2_path=args.r2_path,
        use_r2="offline",
        use_r4=True,
        rotate_mode="hadamard",
        smooth=None,
    )
    rotation_utils.rotate_model(model, rotation_args)

    layers = model_utils.get_layers(model)
    summary = {
        "model": args.model,
        "calib_dataset": args.calib_dataset,
        "nsamples": args.nsamples,
        "r1_path": args.r1_path,
        "r2_path": args.r2_path,
        "output_dir": str(output_dir),
        "energy_tau": args.energy_tau,
        "rank_min": args.rank_min,
        "rank_max": args.rank_max,
        "fixed_rank": args.fixed_rank,
        "save_dtype": args.save_dtype,
        "basis": "B = W_down_rotated.T @ U_top, where U_top eigendecomposes W_down_rotated @ W_down_rotated.T",
        "layers": [],
    }

    for layer_id, layer in enumerate(layers):
        weight = layer.mlp.down_proj.weight.detach()
        basis, metadata = down_output_basis(
            weight=weight,
            energy_tau=args.energy_tau,
            rank_min=args.rank_min,
            rank_max=args.rank_max,
            fixed_rank=args.fixed_rank,
            save_dtype=save_dtype,
            device=device,
        )
        metadata["layer_id"] = layer_id
        out_path = output_dir / f"layer_{layer_id}_mlp_down_proj_output_basis.pt"
        torch.save({"basis": basis, "metadata": metadata}, out_path)
        summary["layers"].append(metadata)
        print(
            f"---> layer {layer_id:02d}: rank={metadata['rank']}, "
            f"energy_rank={metadata['energy_rank']}, captured={metadata['captured_energy']:.6f}"
        )

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"---> saved P_d output basis to: {output_dir}")
    print(f"---> finish time: {datetime.now()}")


if __name__ == "__main__":
    main()
