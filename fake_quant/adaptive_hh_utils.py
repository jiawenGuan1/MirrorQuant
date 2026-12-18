import re

import torch


def apply_householder_chain(x: torch.Tensor, vectors: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    """Apply a short Householder chain to row-vector activations/weights.

    The convention is ``x @ H(v_0) @ ... @ H(v_{k-1})`` without materializing
    dense Householder matrices.
    """
    if vectors is None or vectors.numel() == 0:
        return x
    vectors = vectors.to(device=x.device, dtype=x.dtype)
    for v in vectors:
        u = v / (v.norm(p=2) + eps)
        proj = x.matmul(u)
        x = x - 2.0 * proj.unsqueeze(-1) * u
    return x


def apply_householder_chain_inverse(x: torch.Tensor, vectors: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    """Apply the transpose/inverse of a Householder chain to row vectors."""
    if vectors is None or vectors.numel() == 0:
        return x
    vectors = vectors.to(device=x.device, dtype=x.dtype)
    for v in reversed(vectors):
        u = v / (v.norm(p=2) + eps)
        proj = x.matmul(u)
        x = x - 2.0 * proj.unsqueeze(-1) * u
    return x


def layer_id_from_name(name: str) -> int | None:
    match = re.search(r"(?:model\.)?layers\.(\d+)\.", name)
    if match is None:
        return None
    return int(match.group(1))


def load_adaptive_householder_state(path: str | None) -> dict:
    if not path:
        return {}
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"adaptive Householder checkpoint must be a dict, got {type(state)}")
    return state


def is_layer_gated_off(state: dict, layer_id: int) -> bool:
    meta = state.get("meta") if isinstance(state, dict) else None
    if not isinstance(meta, dict):
        return False
    layer_meta = meta.get("layer_meta")
    if not isinstance(layer_meta, dict):
        return False
    info = layer_meta.get(str(layer_id), layer_meta.get(layer_id))
    return isinstance(info, dict) and bool(info.get("gated_off", False))


def get_layer_vectors(state: dict, layer_id: int, kind: str) -> torch.Tensor | None:
    if is_layer_gated_off(state, layer_id):
        return None
    candidates = [
        f"model.layers.{layer_id}.mlp.P_d_householder",
        f"layer_{layer_id}_{kind}",
        f"layer_{layer_id}",
    ]
    for key in candidates:
        if key in state:
            return state[key].float().contiguous()
    return None


@torch.no_grad()
def apply_input_householder_to_linear_weight(module: torch.nn.Linear, vectors: torch.Tensor) -> None:
    """Right-multiply a Linear weight by the same row-vector Householder chain.

    For a Linear using ``y = x @ W.T``, activation rotation ``x -> x @ Delta``
    is compensated by ``W -> W @ Delta``.
    """
    dtype = module.weight.data.dtype
    device = module.weight.data.device
    target_device = vectors.device
    vectors = vectors.to(device=target_device, dtype=torch.float32).contiguous()
    weight = module.weight.data

    # LLaMA-3 MLP down_proj is large enough that folding full float64 weights can
    # be killed by the OS before Python emits an OOM traceback. Chunking keeps the
    # exact row-wise transform while lowering peak memory.
    chunk_rows = 1024
    rows = []
    for start in range(0, weight.shape[0], chunk_rows):
        end = min(start + chunk_rows, weight.shape[0])
        w_chunk = weight[start:end].to(device=target_device, dtype=torch.float32)
        w_chunk = apply_householder_chain(w_chunk, vectors)
        rows.append(w_chunk.to(device=device, dtype=dtype).cpu() if device.type == "cpu" else w_chunk.to(device=device, dtype=dtype))
        del w_chunk
    module.weight.data = torch.cat(rows, dim=0).to(device=device, dtype=dtype)
