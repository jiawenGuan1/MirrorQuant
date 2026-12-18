"""Precision-specific R4 and per-token A4/A8 fusion for Llama inference."""

import fast_hadamard_transform
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize(x, OUT, row, j, valid, D: tl.constexpr, QMAX: tl.constexpr):
    lo = tl.minimum(tl.min(tl.where(valid, x, float('inf')), 0), 0.0) * 0.9
    hi = tl.maximum(tl.max(tl.where(valid, x, -float('inf')), 0), 0.0) * 0.9
    both_zero = (lo == 0.0) & (hi == 0.0)
    lo = tl.where(both_zero, -1.0, lo)
    hi = tl.where(both_zero, 1.0, hi)
    scale = tl.div_rn(hi - lo, QMAX)
    zero = tl.extra.cuda.libdevice.nearbyint(tl.div_rn(-lo, scale))
    q = tl.extra.cuda.libdevice.nearbyint(tl.div_rn(x, scale))
    q = tl.minimum(tl.maximum(q + zero, 0.0), QMAX)
    tl.store(OUT + row * D + j, (q - zero) * scale, valid)


@triton.jit
def _last_hh_a4(X, CORRECTION, OUT, D: tl.constexpr, QMAX: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 16384)
    valid = j < D
    x = tl.load(X + row * D + j, valid, 0).to(tl.float32)
    correction = tl.load(CORRECTION + row * D + j, valid, 0).to(tl.float32)
    x = (x - correction).to(tl.float16).to(tl.float32)
    _quantize(x, OUT, row, j, valid, D, QMAX)


@triton.jit
def _outer_hh_a4(X, HAD, U, OUT, D: tl.constexpr, BLOCK: tl.constexpr,
                 HH_COUNT: tl.constexpr, QMAX: tl.constexpr,
                 OUTER: tl.constexpr, INNER: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)
    m = tl.arange(0, M)
    k = tl.arange(0, 32)
    n = tl.arange(0, INNER)
    z = tl.full((M, INNER), 0.0, tl.float32)
    for tile in range(tl.cdiv(OUTER, 32)):
        kk = tile * 32 + k
        a = tl.load(HAD + m[:, None] * OUTER + kk[None, :],
                    (m[:, None] < OUTER) & (kk[None, :] < OUTER), 0)
        b = tl.load(X + row * D + kk[:, None] * INNER + n[None, :],
                    kk[:, None] < OUTER, 0)
        z = tl.dot(a, b, z)
    x = tl.reshape(z.to(X.dtype.element_ty).to(tl.float32), (BLOCK,))
    j = tl.arange(0, BLOCK)
    valid = j < D
    for reflection in tl.static_range(HH_COUNT):
        u = tl.load(U + reflection * D + j, valid, 0).to(tl.float32)
        dot = tl.sum(x * u, 0).to(X.dtype.element_ty).to(tl.float32)
        two_dot = (2.0 * dot).to(X.dtype.element_ty).to(tl.float32)
        correction = (two_dot * u).to(X.dtype.element_ty).to(tl.float32)
        x = (x - correction).to(X.dtype.element_ty).to(tl.float32)
    _quantize(x, OUT, row, j, valid, D, QMAX)



_FACTORS = {11008: 172, 13824: 108, 14336: 28}


def enable_fusion(layer):
    width = layer.weight.shape[1]
    outer = _FACTORS.get(width)
    q = layer.quantizer
    if (not layer.online_full_had or layer.fp32_had or outer is None or layer.K != outer
            or layer.had_K.shape != (outer, outer) or layer.online_householder.shape != (4, width)
            or layer.weight.dtype not in (torch.float16, torch.bfloat16) or not layer.weight.is_cuda
            or q.bits not in (4, 8) or q.groupsize != -1 or q.sym or q.clip_ratio != 0.9 or q.residual
            or layer.out_quantizer.bits != 16 or layer.input_perm.numel()
            or layer.input_quant_householder.numel()):
        raise ValueError("Fused R4 requires FP16/BF16 Llama, HH4 and asymmetric per-token A4/A8 (clip 0.9)")
    vectors = layer.online_householder.to(layer.weight)
    layer.had_K = layer.had_K.to(layer.weight).contiguous()
    layer.r4_unit = torch.stack([v / (v.norm() + 1e-6) for v in vectors]).contiguous()


def fused_r4_a4(x, had, unit, bits=4):
    qmax = (1 << bits) - 1
    width = x.shape[-1]
    if x.dtype != unit.dtype or not x.is_cuda or width != unit.shape[-1]:
        raise ValueError("R4 activations must match the checkpoint width and inference dtype")
    outer = had.size(0)
    inner_width = width // outer
    flat = x.contiguous().view(-1, outer, inner_width)
    inner = fast_hadamard_transform.hadamard_transform(flat, 1.0 / torch.tensor(width).sqrt())
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.dtype == torch.float16:
        # Keep the same FP16 GEMM reductions as eager before fusing the last update.
        z = (had @ inner).reshape(x.shape)
        for u in unit[:3]:
            z = z - 2.0 * z.matmul(u).unsqueeze(-1) * u
        correction = 2.0 * z.matmul(unit[3]).unsqueeze(-1) * unit[3]
        _last_hh_a4[(flat.size(0),)](z, correction, out, width, qmax, num_warps=8, enable_fp_fusion=False)
        return out
    _outer_hh_a4[(flat.size(0),)](
        inner, had, unit, out, width, 16384, 4, qmax, outer, inner_width,
        triton.next_power_of_2(outer), num_warps=16 if width == 11008 and flat.size(0) > 1 else 8,
    )
    return out
