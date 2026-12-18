import torch
import transformers
import utils
import os
import logging
import hf_cache_utils

OPT_MODEL = transformers.models.opt.modeling_opt.OPTForCausalLM
OPT_LAYER = transformers.models.opt.modeling_opt.OPTDecoderLayer
LLAMA_MODEL = transformers.models.llama.modeling_llama.LlamaForCausalLM
LLAMA_LAYER = transformers.models.llama.modeling_llama.LlamaDecoderLayer
QWEN2_MODEL = transformers.models.qwen2.modeling_qwen2.Qwen2ForCausalLM
QWEN2_LAYER = transformers.models.qwen2.modeling_qwen2.Qwen2DecoderLayer
QWEN2_RMSNORM = transformers.models.qwen2.modeling_qwen2.Qwen2RMSNorm


def is_llama_like_model_type(model_type) -> bool:
    return model_type in (LLAMA_MODEL, QWEN2_MODEL)


def llama_like_rmsnorm_class(model_type):
    if model_type == LLAMA_MODEL:
        return transformers.models.llama.modeling_llama.LlamaRMSNorm
    if model_type == QWEN2_MODEL:
        return QWEN2_RMSNORM
    raise ValueError(f'Unknown Llama-like model type {model_type}')


def resolve_hf_token(hf_token=None):
    if hf_token:
        return hf_token
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )


def model_type_extractor(model):
    if isinstance(model, LLAMA_MODEL):
        return LLAMA_MODEL
    elif isinstance(model, QWEN2_MODEL):
        return QWEN2_MODEL
    elif isinstance(model, OPT_MODEL):
        return OPT_MODEL
    else:
        raise ValueError(f'Unknown model type {model}')


def skip(*args, **kwargs):
    # This is a helper function to save time during the initialization!
    pass


def get_rope_function_name(model):
    if isinstance(model, (LLAMA_MODEL, QWEN2_MODEL)):
        return "apply_rotary_pos_emb"
    raise NotImplementedError


def get_layers(model):
    if isinstance(model, OPT_MODEL):
        return model.model.decoder.layers
    if isinstance(model, LLAMA_MODEL):
        return model.model.layers
    if isinstance(model, QWEN2_MODEL):
        return model.model.layers
    raise NotImplementedError


def get_llama(model_name, hf_token):
    hf_token = resolve_hf_token(hf_token)
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    model_kwargs = hf_cache_utils.with_model_cache(
        model_name,
        {
            "torch_dtype": "auto",
            "use_auth_token": hf_token,
            "low_cpu_mem_usage": True,
        },
    )
    model = transformers.LlamaForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.seqlen = 2048
    logging.info('---> Loading {} Model with seq_len: {}'.format(model_name, model.seqlen))
    return model


def get_opt(model_name):
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    model_kwargs = hf_cache_utils.with_model_cache(
        model_name,
        {
            "torch_dtype": "auto",
            "low_cpu_mem_usage": True,
        },
    )
    model = transformers.OPTForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.seqlen = model.config.max_position_embeddings
    logging.info('---> Loading {} Model with seq_len: {}'.format(model_name, model.seqlen))
    return model


def get_qwen2(model_name, hf_token):
    hf_token = resolve_hf_token(hf_token)
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    model_kwargs = hf_cache_utils.with_model_cache(
        model_name,
        {
            "torch_dtype": "auto",
            "use_auth_token": hf_token,
            "low_cpu_mem_usage": True,
        },
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.seqlen = min(getattr(model.config, "max_position_embeddings", 2048), 2048)
    logging.info('---> Loading {} Model with seq_len: {}'.format(model_name, model.seqlen))
    return model


def get_model(
    model_name, hf_token=None
):
    model_name_lower = model_name.lower()
    if 'llama' in model_name_lower:
        return get_llama(model_name, hf_token)
    elif 'qwen' in model_name_lower:
        return get_qwen2(model_name, hf_token)
    elif 'opt' in model_name_lower:
        return get_opt(model_name)
    else:
        raise ValueError(f'Unknown model {model_name}')


def get_model_type(model):
    if isinstance(model, OPT_MODEL):
        model_type = OPT_MODEL
    elif isinstance(model, LLAMA_MODEL):
        model_type = LLAMA_MODEL
    elif isinstance(model, QWEN2_MODEL):
        model_type = QWEN2_MODEL
    else:
        raise ValueError(f'Unknown model type {model}')
    return model_type


def get_embeddings(model, model_type) -> list[torch.nn.Module]:
    if is_llama_like_model_type(model_type):
        return [model.model.embed_tokens]
    elif model_type == OPT_MODEL:
        return [model.model.decoder.embed_tokens, model.model.decoder.embed_positions]
    else:
        raise ValueError(f'Unknown model type {model_type}')


def get_transformer_layers(model, model_type):
    if is_llama_like_model_type(model_type):
        return [layer for layer in model.model.layers]
    elif model_type == OPT_MODEL:
        return [layer for layer in model.model.decoder.layers]
    else:
        raise ValueError(f'Unknown model type {model_type}')


def get_lm_head(model, model_type):
    if is_llama_like_model_type(model_type):
        return model.lm_head
    elif model_type == OPT_MODEL:
        return model.lm_head
    else:
        raise ValueError(f'Unknown model type {model_type}')


def get_pre_head_layernorm(model, model_type):
    if is_llama_like_model_type(model_type):
        pre_head_layernorm = model.model.norm
        assert isinstance(pre_head_layernorm, llama_like_rmsnorm_class(model_type))
    elif model_type == OPT_MODEL:
        pre_head_layernorm = model.model.decoder.final_layer_norm
        assert pre_head_layernorm is not None
    else:
        raise ValueError(f'Unknown model type {model_type}')
    return pre_head_layernorm


def replace_modules(
    root: torch.nn.Module,
    type_to_replace,
    new_module_factory,
    replace_layers: bool,
) -> None:
    """Replace modules of given type using the supplied module factory.

    Perform a depth-first search of a module hierarchy starting at root
    and replace all instances of type_to_replace with modules created by
    new_module_factory. Children of replaced modules are not processed.

    Args:
        root: the root of the module hierarchy where modules should be replaced
        type_to_replace: a type instances of which will be replaced
        new_module_factory: a function that given a module that should be replaced
            produces a module to replace it with.
    """
    for name, module in root.named_children():
        new_module = None
        if isinstance(module, type_to_replace):
            if replace_layers:  # layernorm_fusion.replace_layers case where transformer layers are replaced
                new_module = new_module_factory(module, int(name))
            else:  # layernorm_fusion.fuse_modules case where layernorms are fused
                new_module = new_module_factory(module)
        elif len(list(module.children())) > 0:
            replace_modules(module, type_to_replace, new_module_factory, replace_layers)

        if new_module is not None:
            setattr(root, name, new_module)


class RMSN(torch.nn.Module):
    """
    This class implements the Root Mean Square Normalization (RMSN) layer.
    We use the implementation from LLAMARMSNorm here:
    https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L75
    """

    def __init__(self, mean_dim: int, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.mean_dim = mean_dim
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        if x.dtype == torch.float16:
            x = x.to(torch.float32)
        variance = x.pow(2).sum(-1, keepdim=True) / self.mean_dim
        x = x * torch.rsqrt(variance + self.eps)

        return x.to(input_dtype)
