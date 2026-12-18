import torch


@torch.no_grad()
def near_identity_init(
    hidden_size: int,
    k: int,
    device,
    dtype=torch.float32,
    noise_scale: float = 1e-3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Initialize pairs H(a)H(b) close to identity by setting b close to a."""
    if k <= 0:
        return torch.empty(0, hidden_size, device=device, dtype=dtype)

    vectors = torch.empty(k, hidden_size, device=device, dtype=dtype)
    pair_count = k // 2
    for pair_idx in range(pair_count):
        a = torch.randn(hidden_size, device=device, dtype=dtype)
        a = a / (a.norm(p=2) + eps)
        b = a + noise_scale * torch.randn(hidden_size, device=device, dtype=dtype)
        b = b / (b.norm(p=2) + eps)
        vectors[2 * pair_idx] = a
        vectors[2 * pair_idx + 1] = b

    if k % 2 == 1:
        vectors[-1] = torch.randn(hidden_size, device=device, dtype=dtype)
        vectors[-1] = vectors[-1] / (vectors[-1].norm(p=2) + eps)
    return vectors
