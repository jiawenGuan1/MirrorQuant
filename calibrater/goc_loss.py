import torch


def _flatten_last_dim(x: torch.Tensor) -> torch.Tensor:
    return x if x.dim() == 2 else x.reshape(-1, x.shape[-1])


def normalize_group_size(hidden_size: int, group_size: int) -> int:
    if group_size is None or group_size <= 0:
        return hidden_size
    if hidden_size % group_size:
        raise ValueError(f"hidden size {hidden_size} is not divisible by group size {group_size}")
    return group_size


def _activation_quant_details(
    x: torch.Tensor,
    bits: int,
    group_size: int,
    asym: bool,
    clip_ratio: float,
    eps: float,
) -> dict[str, torch.Tensor | float]:
    x = _flatten_last_dim(x)
    orig_shape = x.shape
    hidden_size = orig_shape[-1]
    group_size = normalize_group_size(hidden_size, group_size)
    xg = x.reshape(-1, hidden_size // group_size, group_size)

    if asym:
        maxq = float(2**bits - 1)
        xmax = xg.amax(dim=-1, keepdim=True) * clip_ratio
        xmin = xg.amin(dim=-1, keepdim=True) * clip_ratio
        empty = (xmin == 0) & (xmax == 0)
        xmin = torch.where(empty, torch.full_like(xmin, -1.0), xmin)
        xmax = torch.where(empty, torch.ones_like(xmax), xmax)
        scale = (xmax - xmin).clamp_min(eps) / maxq
        zero_float = -xmin / scale
        zero = torch.round(zero_float)
        q = torch.clamp(torch.round(xg / scale) + zero, 0, maxq)
        xq = scale * (q - zero)
        quant_min, quant_max, zero_center = 0.0, maxq, maxq / 2.0
    else:
        maxq = float(2 ** (bits - 1) - 1)
        xmax = torch.maximum(xg.amin(dim=-1, keepdim=True).abs(), xg.amax(dim=-1, keepdim=True)) * clip_ratio
        scale = torch.where(xmax == 0, torch.ones_like(xmax), xmax / maxq)
        xmin = -xmax
        zero_float = torch.zeros_like(scale)
        zero = torch.zeros_like(scale)
        q = torch.clamp(torch.round(xg / scale), -maxq - 1, maxq)
        xq = scale * q
        quant_min, quant_max, zero_center = -maxq - 1, maxq, 0.0

    pre_q = xg / scale + zero
    err = xg - xq
    return {
        "x": x,
        "xg": xg,
        "err": err,
        "scale": scale,
        "xmin": xmin,
        "xmax": xmax,
        "zero_float": zero_float,
        "zero_center": zero_center,
        "pre_q": pre_q,
        "quant_min": quant_min,
        "quant_max": quant_max,
        "orig_shape": orig_shape,
    }


def activation_quant_loss(
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = -1,
    asym: bool = True,
    clip_ratio: float = 0.9,
    eps: float = 1e-6,
) -> torch.Tensor:
    details = _activation_quant_details(x, bits, group_size, asym, clip_ratio, eps)
    values = details["x"]
    error = details["err"].reshape(details["orig_shape"])
    denom = values.pow(2).mean(dim=-1).clamp_min(eps)
    return (error.pow(2).mean(dim=-1) / denom).mean()


def activation_quant_error(
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = -1,
    asym: bool = True,
    clip_ratio: float = 0.9,
    detach_quant: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    details = _activation_quant_details(x, bits, group_size, asym, clip_ratio, eps)
    values = details["x"].reshape(details["orig_shape"])
    error = details["err"].reshape(details["orig_shape"])
    if not detach_quant:
        return error
    quantized = (values - error).detach()
    return values - quantized


def scale_token_cv_loss(x, bits=4, group_size=-1, asym=True, clip_ratio=0.9, eps=1e-6):
    details = _activation_quant_details(x, bits, group_size, asym, clip_ratio, eps)
    scales = details["scale"].reshape(details["scale"].shape[0], -1).mean(dim=-1)
    return scales.var(unbiased=False) / scales.mean().pow(2).clamp_min(eps)


def zero_center_loss(x, bits=4, group_size=-1, asym=True, clip_ratio=0.9, eps=1e-6):
    if not asym:
        return x.new_zeros(())
    details = _activation_quant_details(x, bits, group_size, asym, clip_ratio, eps)
    width = max(abs(details["quant_max"] - details["quant_min"]), eps)
    return ((details["zero_float"] - details["zero_center"]) / width).pow(2).mean()


def range_skew_loss(x, bits=4, group_size=-1, asym=True, clip_ratio=0.9, eps=1e-6):
    details = _activation_quant_details(x, bits, group_size, asym, clip_ratio, eps)
    width = (details["xmax"] - details["xmin"]).clamp_min(eps)
    return ((details["xmax"] + details["xmin"]) / width).pow(2).mean()


def round_grid_loss(x, bits=4, group_size=-1, asym=True, clip_ratio=0.9, eps=1e-6):
    details = _activation_quant_details(x, bits, group_size, asym, clip_ratio, eps)
    pre_q = details["pre_q"]
    clipped = (pre_q < details["quant_min"]) | (pre_q > details["quant_max"])
    rounding = torch.where(clipped, torch.zeros_like(pre_q), (pre_q - torch.round(pre_q)).pow(2))
    return rounding.sum() / (~clipped).sum().clamp_min(1)


def quant_preference_loss(
    x,
    bits=4,
    group_size=-1,
    asym=True,
    clip_ratio=0.9,
    aq_lambda=1.0,
    scale_lambda=0.1,
    zero_lambda=0.05,
    range_lambda=0.05,
    round_lambda=0.0,
    eps=1e-6,
):
    loss = x.new_zeros(())
    if aq_lambda:
        loss = loss + aq_lambda * activation_quant_loss(x, bits, group_size, asym, clip_ratio, eps)
    if scale_lambda:
        loss = loss + scale_lambda * scale_token_cv_loss(x, bits, group_size, asym, clip_ratio, eps)
    if zero_lambda:
        loss = loss + zero_lambda * zero_center_loss(x, bits, group_size, asym, clip_ratio, eps)
    if range_lambda:
        loss = loss + range_lambda * range_skew_loss(x, bits, group_size, asym, clip_ratio, eps)
    if round_lambda:
        loss = loss + round_lambda * round_grid_loss(x, bits, group_size, asym, clip_ratio, eps)
    return loss
