import model_utils
import torch
import typing
import utils
import tqdm
import math
import logging
import quant_utils
import os
from hadamard_utils import random_hadamard_matrix, apply_exact_had_to_linear, is_pow2
from fast_hadamard_transform import hadamard_transform


def fuse_ln_linear(layernorm: torch.nn.Module, linear_layers: typing.Iterable[torch.nn.Linear]) -> None:
    """
    fuse the linear operations in Layernorm into the adjacent linear blocks.
    """
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype

        # Calculating new weight and bias
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)

        if hasattr(layernorm, 'bias'):
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(torch.zeros(linear.out_features, dtype=torch.float64))
            linear.bias.data = linear.bias.data.double() + torch.matmul(W_, layernorm.bias.double())
            linear.bias.data = linear.bias.data.to(linear_dtype)


def bake_mean_into_linear(linear: torch.nn.Linear) -> None:
    """
    This function takes a linear layer and subtracts the means from the
    weights and biases. This will result in the linear layer performing
    the mean substitution which is usually done inside layernorm.
    """
    linear_dtype = linear.weight.dtype
    W_ = linear.weight.data.double()
    linear.weight.data = W_ - W_.mean(dim=-2, keepdim=True)
    linear.weight.data = linear.weight.data.to(linear_dtype)
    if linear.bias is not None:
        b_ = linear.bias.data.double()
        linear.bias.data = b_ - b_.mean()
        linear.bias.data = linear.bias.data.to(linear_dtype)


def has_tied_input_output_embeddings(model) -> bool:
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    if input_embeddings is None or output_embeddings is None:
        return False
    input_weight = getattr(input_embeddings, "weight", None)
    output_weight = getattr(output_embeddings, "weight", None)
    if input_weight is None or output_weight is None:
        return False
    return input_weight is output_weight or input_weight.data_ptr() == output_weight.data_ptr()


def fuse_layer_norms(model):

    model_type = model_utils.get_model_type(model)

    # Qwen2.5-1.5B/3B tie the token embedding and lm_head weights. Separate
    # them before preprocessing and final-norm fusion so each path is
    # transformed exactly once by the later basis rotation.
    if has_tied_input_output_embeddings(model):
        output_embeddings = model.get_output_embeddings()
        output_embeddings.weight = torch.nn.Parameter(
            output_embeddings.weight.detach().clone(),
            requires_grad=False,
        )
        model._dartquant_embeddings_were_tied = True
        logging.info("Untied input/output embeddings before LayerNorm fusion.")

    kwargs = {'model': model, 'model_type': model_type}

    # Embedding fusion
    for W in model_utils.get_embeddings(**kwargs):
        W_ = W.weight.data.double()
        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)

    layers = model_utils.get_transformer_layers(**kwargs)

    # Fuse the linear operations in Layernorm into the adjacent linear blocks.
    for layer in layers:

        # fuse the input layernorms into the linear layers
        if model_utils.is_llama_like_model_type(model_type):
            fuse_ln_linear(layer.post_attention_layernorm, [layer.mlp.up_proj, layer.mlp.gate_proj])
            fuse_ln_linear(layer.input_layernorm, [layer.self_attn.q_proj,
                           layer.self_attn.k_proj, layer.self_attn.v_proj])
        elif model_type == model_utils.OPT_MODEL:
            fuse_ln_linear(
                layer.self_attn_layer_norm, [
                    layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj])
            fuse_ln_linear(layer.final_layer_norm, [layer.fc1])
        else:
            raise ValueError(f'Unknown model type {model_type}')

        if model_type == model_utils.OPT_MODEL:
            bake_mean_into_linear(layer.self_attn.out_proj)
            bake_mean_into_linear(layer.fc2)

    fuse_ln_linear(model_utils.get_pre_head_layernorm(**kwargs), [model_utils.get_lm_head(**kwargs)])

    model_utils.replace_modules(
        model,
        model_utils.llama_like_rmsnorm_class(model_type) if model_utils.is_llama_like_model_type(model_type) else torch.nn.LayerNorm,
        lambda _: model_utils.RMSN(model.config.hidden_size, eps=getattr(model.config, "rms_norm_eps", 1e-5)),
        replace_layers=False,
    )


def random_orthogonal_matrix(size, device):
    """
    Generate a random orthogonal matrix of the specified size.
    First, we generate a random matrix with entries from a standard distribution.
    Then, we use QR decomposition to obtain an orthogonal matrix.
    Finally, we multiply by a diagonal matrix with diag r to adjust the signs.

    Args:
    size (int): The size of the matrix (size x size).

    Returns:
    torch.Tensor: An orthogonal matrix of the specified size.
    """
    torch.cuda.empty_cache()
    random_matrix = torch.randn(size, size, dtype=torch.float64).to(device)
    q, r = torch.linalg.qr(random_matrix)
    q *= torch.sign(torch.diag(r)).unsqueeze(0)
    return q


def get_orthogonal_matrix(size, mode, device=utils.DEV):
    if mode == 'random':
        return random_orthogonal_matrix(size, device)
    elif mode == 'hadamard':
        return random_hadamard_matrix(size, device)
    else:
        raise ValueError(f'Unknown mode {mode}')


def rotate_embeddings(model, Q: torch.Tensor) -> None:
    # Rotate the embeddings.
    model_type = model_utils.model_type_extractor(model)
    for W in model_utils.get_embeddings(model, model_type):
        dtype = W.weight.data.dtype
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_attention_inputs(layer, Q, model_type) -> None:
    # Rotate the WQ, WK and WV matrices of the self-attention layer.
    for W in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]:
        dtype = W.weight.dtype
        W_ = W.weight.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_attention_output(layer, Q, model_type) -> None:
    # Rotate output matrix of the self-attention layer.
    if model_utils.is_llama_like_model_type(model_type):
        W = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.self_attn.out_proj
    else:
        raise ValueError(f'Unknown model type {model_type}')

    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def rotate_mlp_input(layer, Q, model_type, l_id, smooth):
    # Rotate the MLP input weights.
    if model_utils.is_llama_like_model_type(model_type):
        mlp_inputs = [layer.mlp.up_proj, layer.mlp.gate_proj]
    elif model_type == model_utils.OPT_MODEL:
        mlp_inputs = [layer.fc1]
    else:
        raise ValueError(f'Unknown model type {model_type}')
    for W in mlp_inputs:
        dtype = W.weight.dtype
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)

    if smooth is not None:
        up_proj = layer.mlp.up_proj.to(device=utils.DEV, dtype=torch.float64)
        down_smooth = smooth[f'model.layers.{l_id}.mlp.down_smooth'].to(device=utils.DEV, dtype=torch.float64)
        up_proj.weight.data = torch.div(up_proj.weight.data.t(
        ), down_smooth).t().to(device="cpu", dtype=dtype)


def rotate_mlp_output(layer, Q, model_type, use_r4, l_id, smooth, r4_base_mode='hadamard'):
    # Rotate the MLP output weights and bias.
    if model_utils.is_llama_like_model_type(model_type):
        W = layer.mlp.down_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.fc2
    else:
        raise ValueError(f'Unknown model type {model_type}')
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_)
    if smooth is not None:
        down_smooth = smooth[f'model.layers.{l_id}.mlp.down_smooth'].to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.mul(W.weight.data,
                                  down_smooth)
    W.weight.data = W.weight.data.to(device="cpu", dtype=dtype)

    if use_r4 and r4_base_mode == 'hadamard':
        # apply exact (inverse) hadamard on the weights of mlp output
        apply_exact_had_to_linear(W, had_dim=-1, output=False)
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def rotate_head(model, Q: torch.Tensor) -> None:
    # Rotate the head.
    W = model_utils.get_lm_head(model, model_type=model_utils.model_type_extractor(model))
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_ov_proj(layer, model_type, head_dim, kv_head,
                   l_id, use_r2, r2_mode, r2_path=None,
                   smooth=None):
    v_proj = layer.self_attn.v_proj
    if model_utils.is_llama_like_model_type(model_type):
        o_proj = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        o_proj = layer.self_attn.out_proj
    else:
        raise ValueError(f'Unknown model type {model_type}')

    if use_r2 == 'online':  # QuaRot 源码：
        apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
        apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)

    if 'offline' in use_r2:  # 获取 r2 并将其融入到模型中
        if r2_path is not None:
            r2s = torch.load(r2_path, map_location='cpu')
            Q = r2s[f"model.layers.{l_id}.self_attn.R2"].to(device=utils.DEV,
                                                            dtype=torch.float64)
        else:
            Q = get_orthogonal_matrix(head_dim, r2_mode)
            if len(Q.shape) != 3:
                Q = Q.repeat(kv_head, 1, 1)
        apply_multi_head_rotate(v_proj, Q, head_dim, l_id,
                                kv_head, output=True, smooth=smooth)
        apply_multi_head_rotate(o_proj, Q, head_dim, l_id,
                                kv_head, output=False, smooth=smooth)


def apply_multi_head_rotate(module, Q, head_dim, l_id,
                            kv_head, output=False,
                            smooth=None):
    assert isinstance(module, torch.nn.Linear)

    W_ = module.weight.data
    dtype = W_.dtype
    dev = W_.device
    init_shape = W_.shape
    num_head = init_shape[1] // head_dim
    n_rep = num_head // kv_head
    W_ = W_.to(device=utils.DEV, dtype=torch.float64)

    if output:
        W_ = W_.t()
        transposed_shape = W_.shape
        W_ = W_.reshape(-1, kv_head, head_dim).transpose(0, 1)
        if smooth is not None:
            o_smooth = smooth['model.layers.{}.self_attn.o_smooth'.format(
                l_id)].to(device=utils.DEV, dtype=torch.float64)
            W_ = W_ / o_smooth.view(kv_head, 1, head_dim)
        W_ = torch.matmul(W_, Q)
        W_ = W_.transpose(0, 1).reshape(transposed_shape).t()
    else:
        W_ = W_.reshape(-1, init_shape[1] // head_dim,
                        head_dim).transpose(0, 1)
        if len(Q.shape) == 3:
            Q = Q[:, None, :, :].expand(kv_head, n_rep, head_dim, head_dim)
            Q = Q.reshape(num_head, head_dim, head_dim)
        if smooth is not None:
            o_smooth = smooth['model.layers.{}.self_attn.o_smooth'.format(l_id)]
            o_smooth = o_smooth[:, None, :].expand(kv_head, n_rep, head_dim)
            o_smooth = o_smooth.reshape(num_head, head_dim).to(device=utils.DEV, dtype=torch.float64)
            W_ = W_ * o_smooth.view(kv_head, 1, head_dim)
        W_ = torch.matmul(W_, Q)
        W_ = W_.transpose(0, 1).reshape(init_shape)

    module.weight.data = W_.to(device=dev, dtype=dtype)

    if output and module.bias is not None:
        b_dtype = module.bias.data.dtype
        b_dev = module.bias.data.device
        b_ = module.bias.data.to(device=utils.DEV, dtype=torch.float64)
        out_heads = b_.numel() // head_dim
        if out_heads * head_dim != b_.numel():
            raise ValueError(
                f"Cannot reshape output bias of length {b_.numel()} into head_dim={head_dim}"
            )
        b_ = b_.reshape(out_heads, head_dim)
        if smooth is not None:
            o_smooth = smooth['model.layers.{}.self_attn.o_smooth'.format(
                l_id)].to(device=utils.DEV, dtype=torch.float64)
            b_ = b_ / o_smooth.view(out_heads, head_dim)
        if len(Q.shape) == 3:
            if Q.shape[0] != out_heads:
                raise ValueError(
                    f"R2 head count {Q.shape[0]} does not match output bias heads {out_heads}"
                )
            b_ = torch.matmul(b_.unsqueeze(1), Q).squeeze(1)
        else:
            b_ = torch.matmul(b_, Q)
        module.bias.data = b_.reshape(-1).to(device=b_dev, dtype=b_dtype)


@torch.inference_mode()
def rotate_model(model, args):
    if args.r1_path is not None:  # Q: r1 获取 r1 并将其融入到模型中
        Q = torch.load(args.r1_path, map_location=torch.device(utils.DEV))['R1'].to(dtype=torch.float64)
    else:
        Q = get_orthogonal_matrix(model.config.hidden_size,
                                  args.rotate_mode)

    smooth_scale = torch.load(args.smooth) if args.smooth is not None else None
    if smooth_scale is not None:
        logging.info(f'Use smooth scale load from: {args.smooth}')
    config = model.config
    num_heads = config.num_attention_heads
    model_dim = config.hidden_size
    head_dim = model_dim // num_heads
    kv_head = config.num_key_value_heads

    model_type = model_utils.model_type_extractor(model)
    tied_embeddings = getattr(
        model, '_dartquant_embeddings_were_tied',
        has_tied_input_output_embeddings(model),
    )
    rotate_embeddings(model, Q)
    if tied_embeddings:
        logging.info("Detected originally tied embeddings; rotating input and lm_head once each.")
    rotate_head(model, Q)
    utils.cleanup_memory()
    layers = model_utils.get_transformer_layers(model,
                                                model_type=model_type)
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        rotate_attention_inputs(layers[idx], Q, model_type)
        rotate_attention_output(layers[idx], Q, model_type)
        rotate_mlp_input(layers[idx], Q, model_type, idx, smooth_scale)
        rotate_mlp_output(
            layers[idx], Q, model_type, args.use_r4, idx, smooth_scale,
            getattr(args, 'r4_base_mode', 'hadamard'),
        )
        if args.use_r2 != 'none':
            rotate_ov_proj(layers[idx], model_type, head_dim, kv_head, idx, args.use_r2,
                           args.rotate_mode, args.r2_path, smooth_scale)


class QKRotationWrapper(torch.nn.Module):

    def __init__(self, func, config, *args, **kwargs):
        super().__init__()
        self.config = config
        num_heads = config.num_attention_heads
        model_dim = config.hidden_size
        head_dim = model_dim // num_heads
        assert is_pow2(head_dim), f'Only power of 2 head_dim is supported for K-cache Quantization!'
        self.func = func
        self.k_quantizer = quant_utils.ActQuantizer()
        self.k_bits = 16
        if kwargs is not None:
            assert kwargs['k_groupsize'] in [-1,
                                             head_dim], f'Only token-wise/{head_dim}g quantization is supported for K-cache'
            self.k_bits = kwargs['k_bits']
            self.k_groupsize = kwargs['k_groupsize']
            self.k_sym = kwargs['k_sym']
            self.k_clip_ratio = kwargs['k_clip_ratio']
            self.use_r3 = kwargs['use_r3']
            self.k_quant_axis = kwargs.get('k_quant_axis', 'head_dim')
            if self.k_quant_axis not in ('head_dim', 'token'):
                raise ValueError(f"Unsupported k_quant_axis={self.k_quant_axis}")
            self.layer_id = kwargs.get('layer_id', -1)
            self.k_debug = os.environ.get("DARTQUANT_K_DEBUG", "0") == "1"
            self._k_debug_done = False
            self.k_quantizer.configure(bits=self.k_bits, groupsize=-1,  # we put -1 to be toke-wise quantization and handle head-wise quantization by ourself
                                       sym=self.k_sym, clip_ratio=self.k_clip_ratio)

    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        if self.use_r3:
            q = hadamard_transform(q.float(), scale=1 / math.sqrt(q.shape[-1])).to(dtype)
            k = hadamard_transform(k.float(), scale=1 / math.sqrt(k.shape[-1])).to(dtype)
        (bsz, num_heads, seq_len, head_dim) = k.shape
        k_ref = k.detach() if self.k_debug and not self._k_debug_done else None

        if self.k_quant_axis == 'token':
            k = self._quantize_k_along_token(k)
        elif self.k_groupsize == -1:  # token-wise quantization
            token_wise_k = k.transpose(1, 2).reshape(-1, num_heads * head_dim)  # 源码：(-1, self.config.hidden_size)报错
            self.k_quantizer.find_params(token_wise_k)
            k = self.k_quantizer(token_wise_k).reshape((bsz, seq_len, num_heads, head_dim)).transpose(1, 2).to(q)
        else:  # head-wise quantization
            per_head_k = k.reshape(-1, head_dim)  # 源码：per_head_k = k.view(-1, head_dim)报错
            self.k_quantizer.find_params(per_head_k)
            k = self.k_quantizer(per_head_k).reshape((bsz, num_heads, seq_len, head_dim)).to(q)

        if k_ref is not None:
            self._debug_quantize_k(q.detach(), k_ref, k.detach())
            self._k_debug_done = True

        self.k_quantizer.free()

        return q, k

    def _quantize_k_along_token(self, k):
        x_dtype = k.dtype
        x = k.float()
        minq, maxq = quant_utils.get_minq_maxq(self.k_bits, self.k_sym)
        maxq = maxq.to(x.device, dtype=x.dtype)
        if self.k_sym:
            xmax = x.abs().amax(dim=-2, keepdim=True) * self.k_clip_ratio
            scale = xmax / maxq
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
            zero = torch.zeros_like(scale)
            out = scale * q
        else:
            xmax = torch.maximum(x.amax(dim=-2, keepdim=True), torch.zeros((), device=x.device, dtype=x.dtype)) * self.k_clip_ratio
            xmin = torch.minimum(x.amin(dim=-2, keepdim=True), torch.zeros((), device=x.device, dtype=x.dtype)) * self.k_clip_ratio
            empty = (xmin == 0) & (xmax == 0)
            xmin = torch.where(empty, torch.full_like(xmin, -1), xmin)
            xmax = torch.where(empty, torch.ones_like(xmax), xmax)
            scale = (xmax - xmin) / maxq
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            zero = torch.round(-xmin / scale).clamp(0, maxq)
            q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
            out = scale * (q - zero)
        self.k_quantizer.scale = scale.expand_as(x)
        self.k_quantizer.zero = zero.expand_as(x)
        return out.to(x_dtype)

    @torch.no_grad()
    def _debug_quantize_k(self, q, k_ref, k_qdq):
        if not (self.k_debug and not self._k_debug_done):
            return
        qf = q.float()
        kr = k_ref.float()
        kq = k_qdq.float()
        err = kq - kr
        mse = torch.mean(err.pow(2)).item()
        ref_mse = torch.mean(kr.pow(2)).item()
        rel = mse / (ref_mse + 1e-12)
        max_abs = err.abs().max().item()
        scale = self.k_quantizer.scale
        zero = self.k_quantizer.zero
        scale_min = float(scale.min().item()) if scale is not None else float("nan")
        scale_max = float(scale.max().item()) if scale is not None else float("nan")
        zero_min = float(zero.min().item()) if zero is not None else float("nan")
        zero_max = float(zero.max().item()) if zero is not None else float("nan")
        finite = bool(torch.isfinite(kq).all().item() and torch.isfinite(scale).all().item())

        # Approximate the attention-logit perturbation on a small prefix.  This catches axis/layout
        # and scale mistakes much more directly than K MSE alone.
        t = min(64, kr.shape[-2])
        groups = qf.shape[1] // kr.shape[1]
        kr_rep = kr[:, :, :t, :].repeat_interleave(groups, dim=1)
        kq_rep = kq[:, :, :t, :].repeat_interleave(groups, dim=1)
        q_small = qf[:, :, :t, :]
        logits_ref = torch.matmul(q_small, kr_rep.transpose(2, 3)) / math.sqrt(q_small.shape[-1])
        logits_qdq = torch.matmul(q_small, kq_rep.transpose(2, 3)) / math.sqrt(q_small.shape[-1])
        logit_mse = torch.mean((logits_qdq - logits_ref).pow(2)).item()
        logit_ref = torch.mean(logits_ref.pow(2)).item()
        logit_rel = logit_mse / (logit_ref + 1e-12)

        logging.info(
            "K4 debug layer=%s shape=%s q_heads=%d kv_heads=%d group=%s sym=%s use_r3=%s "
            "axis=%s k_mse=%.4e k_rel=%.4e k_maxerr=%.4e scale=[%.4e, %.4e] zero=[%.2f, %.2f] "
            "finite=%s logit_rel64=%.4e",
            self.layer_id, tuple(kr.shape), qf.shape[1], kr.shape[1], self.k_groupsize,
            self.k_sym, self.use_r3, self.k_quant_axis, mse, rel, max_abs, scale_min, scale_max,
            zero_min, zero_max, finite, logit_rel,
        )


def add_qk_rotation_wrapper_after_function_call_in_forward(module, function_name, *args, **kwargs):
    '''
    This function adds a rotation wrapper after the output of a function call in forward.
    Only calls directly in the forward function are affected. calls by other functions called in forward are not affected.
    '''
    import monkeypatch
    import functools
    attr_name = f"{function_name}_qk_rotation_wrapper"
    assert not hasattr(module, attr_name)
    wrapper = monkeypatch.add_wrapper_after_function_call_in_method(module, "forward",
                                                                    function_name, functools.partial(QKRotationWrapper, *args, **kwargs))
    setattr(module, attr_name, wrapper)
