"""Collect regenerated R4 inputs under upstream activation quantization.

The input to ``down_proj`` is deliberately kept at 16 bits. The weight
precision is configurable so the cache can match the intended deployment
semantics without changing the R4 interface.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fake_quant"))

import data_utils  # noqa: E402
import deployment_build_utils  # noqa: E402
import quant_utils  # noqa: E402
import utils  # noqa: E402


def layer_id_from_name(name: str) -> int:
    parts = name.split(".")
    for i, item in enumerate(parts[:-1]):
        if item == "layers":
            return int(parts[i + 1])
    raise ValueError(f"cannot parse layer id from {name}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--r1_path", required=True)
    p.add_argument("--r2_path", required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--calib_dataset", default="wikitext2")
    p.add_argument("--nsamples", type=int, default=128)
    p.add_argument("--tokens_per_sample", type=int, default=128)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--a_clip_ratio", type=float, default=0.9)
    p.add_argument("--w_bits", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.output_dir / "meta.json"
    if meta_path.exists() and not args.overwrite:
        print(f"---> skip existing regenerated W4A4 data: {args.output_dir}")
        return

    print(f"---> collecting regenerated W{args.w_bits}A4 R4 data")
    print(f"---> model={args.model}")
    print(f"---> R1={args.r1_path}")
    print(f"---> R2={args.r2_path}")
    print(f"---> W{args.w_bits} weights, upstream A4 activations, KV16")
    print("---> down_proj input activation quantization: 16 bits")

    deploy_args = deployment_build_utils.make_deploy_args(
        model=args.model,
        seed=args.seed,
        r1_path=args.r1_path,
        r2_path=args.r2_path,
        use_r1=True,
        use_r2="offline",
        use_r3=True,
        use_r4=True,
        rotate_mode="hadamard",
        w_bits=args.w_bits,
        w_groupsize=128,
        w_asym=False,
        w_clip=True,
        a_bits=4,
        a_groupsize=-1,
        a_asym=True,
        a_clip_ratio=args.a_clip_ratio,
        a_bits_down_proj=16,
        k_bits=16,
        v_bits=16,
        k_groupsize=128,
        v_groupsize=128,
        o_per_head=True,
        nsamples=args.nsamples,
        cal_dataset=args.calib_dataset,
        percdamp=0.1,
    )
    model = deployment_build_utils.build_deployment_model(deploy_args)
    model.eval()
    layer_count = model.config.num_hidden_layers

    storage = {i: [] for i in range(layer_count)}
    qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
    hooks = []
    for name, wrapper in qlayers.items():
        if "down_proj" not in name:
            continue
        layer_id = layer_id_from_name(name)

        def capture_input(module, inp, out, layer_id=layer_id):
            x = inp[0]
            seq_len = x.shape[-2]
            keep = min(args.tokens_per_sample, seq_len)
            gen = torch.Generator(device=x.device)
            gen.manual_seed(args.seed + layer_id * 100000 + len(storage[layer_id]))
            idx = torch.randperm(seq_len, generator=gen, device=x.device)[:keep]
            storage[layer_id].append(x.index_select(-2, idx).squeeze(0).detach().cpu())

        hooks.append(wrapper.register_forward_hook(capture_input))

    loader = data_utils.get_loaders(
        args.calib_dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        model=args.model,
        seqlen=args.seqlen,
        eval_mode=False,
    )
    with torch.no_grad():
        for sample_idx, batch in enumerate(
            tqdm.tqdm(loader, total=args.nsamples, desc="Collecting regenerated W4A4")
        ):
            if sample_idx >= args.nsamples:
                break
            model(batch[0].to(utils.DEV))

    for hook in hooks:
        hook.remove()

    for layer_id in range(layer_count):
        if len(storage[layer_id]) != args.nsamples:
            raise RuntimeError(
                f"layer {layer_id}: captured {len(storage[layer_id])}, "
                f"expected {args.nsamples}"
            )
        x = torch.stack(storage[layer_id], dim=0).contiguous()
        torch.save(x, args.output_dir / f"layer_{layer_id}_down.pt")
        print(f"---> layer {layer_id}: {tuple(x.shape)}")

    meta = {
        "model": args.model,
        "calib_dataset": args.calib_dataset,
        "nsamples": args.nsamples,
        "tokens_per_sample": args.tokens_per_sample,
        "seqlen": args.seqlen,
        "seed": args.seed,
        "r1_path": args.r1_path,
        "r2_path": args.r2_path,
        "w_bits": args.w_bits,
        "w_groupsize": 128,
        "w_asym": False,
        "a_bits_upstream": 4,
        "a_bits_down_proj": 16,
        "a_asym": True,
        "a_clip_ratio": args.a_clip_ratio,
        "k_bits": 16,
        "v_bits": 16,
        "coordinate": "down_proj input before R4 Hadamard and before down_proj A quantizer",
        "collection": "regenerated W4A4KV16 upstream cache",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"---> saved regenerated W4A4 data: {args.output_dir}")


if __name__ == "__main__":
    main()
