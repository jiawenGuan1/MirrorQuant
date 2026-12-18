import argparse
import gc
import logging

import torch
import transformers

import data_utils
import gptq_utils
import hadamard_utils
import model_utils
import quant_utils
import rotation_utils
import utils


def matches_activation_quant_filter(name, include):
    if not include:
        return True

    aliases = {
        "all": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "qkv": ("q_proj", "k_proj", "v_proj"),
        "o": ("o_proj",),
        "mlp": ("gate_proj", "up_proj", "down_proj"),
        "upgate": ("gate_proj", "up_proj"),
        "down": ("down_proj",),
    }
    for item in include:
        item = item.strip()
        if not item:
            continue
        if item == "all":
            return True
        needles = aliases.get(item, (item,))
        if any(needle in name for needle in needles):
            return True
    return False


def activation_clip_ratio_for_name(name, args):
    if any(proj in name for proj in ("q_proj", "k_proj", "v_proj")):
        return args.a_clip_ratio_qkv if args.a_clip_ratio_qkv is not None else args.a_clip_ratio
    if "o_proj" in name:
        return args.a_clip_ratio_o if args.a_clip_ratio_o is not None else args.a_clip_ratio
    if "gate_proj" in name or "up_proj" in name:
        return args.a_clip_ratio_upgate if args.a_clip_ratio_upgate is not None else args.a_clip_ratio
    if "down_proj" in name:
        return args.a_clip_ratio_down if args.a_clip_ratio_down is not None else args.a_clip_ratio
    return args.a_clip_ratio


def make_deploy_args(**overrides):
    defaults = dict(
        model="meta-llama/Llama-2-7b-hf",
        hf_token=None,
        seed=0,
        fuse_norm=True,
        smooth=None,
        use_r1=True,
        r1_path=None,
        use_r2="offline",
        r2_path=None,
        use_r3=True,
        use_r4=True,
        rotate_mode="hadamard",
        fp32_had=False,
        w_bits=4,
        w_groupsize=128,
        w_static_groups=False,
        w_asym=False,
        w_rtn=False,
        w_clip=True,
        nsamples=128,
        cal_dataset="wikitext2",
        percdamp=0.1,
        act_order=False,
        w_bits_down_proj=None,
        a_bits=4,
        a_groupsize=-1,
        a_asym=True,
        a_clip_ratio=0.9,
        a_clip_ratio_qkv=None,
        a_clip_ratio_o=None,
        a_clip_ratio_upgate=None,
        a_clip_ratio_down=None,
        a_residual=False,
        a_quant_include=None,
        a_bits_down_proj=None,
        o_per_head=True,
        v_bits=16,
        v_groupsize=128,
        v_asym=True,
        v_clip_ratio=1.0,
        k_bits=16,
        k_groupsize=128,
        k_asym=True,
        k_clip_ratio=1.0,
        k_pre_rope=False,
        use_adaptive_r4=False,
        adaptive_r4_path=None,
        adaptive_r4_quant_only=False,
        w_ft=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def configure_down_and_o_hadamards(model, args):
    qlayers = quant_utils.find_qlayers(model)
    for name, wrapper in qlayers.items():
        if args.use_r4 and "down_proj" in name:
            had_k_mat, had_k = hadamard_utils.get_hadK(model.config.intermediate_size)
            wrapper.online_full_had = True
            wrapper.had_K = had_k_mat
            wrapper.K = had_k
            wrapper.fp32_had = args.fp32_had
        if args.use_r2 == "online" and "o_proj" in name:
            had_k_mat, had_k = hadamard_utils.get_hadK(model.config.num_attention_heads)
            wrapper.online_partial_had = True
            wrapper.had_K = had_k_mat
            wrapper.K = had_k
            wrapper.had_dim = model.config.hidden_size // model.config.num_attention_heads
            wrapper.fp32_had = args.fp32_had


def configure_activation_quantizers(model, args):
    if args.a_bits >= 16 and args.v_bits >= 16:
        return

    qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
    down_proj_groupsize = -1
    if args.a_groupsize > 0 and "llama" in args.model:
        down_proj_groupsize = utils.llama_down_proj_groupsize(model, args.a_groupsize)

    for name, wrapper in qlayers.items():
        layer_input_bits = args.a_bits
        layer_groupsize = args.a_groupsize
        layer_a_sym = not args.a_asym
        layer_a_clip = activation_clip_ratio_for_name(name, args)
        residual = args.a_residual

        if "v_proj" in name and args.v_bits < 16:
            wrapper.out_quantizer.configure(
                bits=args.v_bits,
                groupsize=args.v_groupsize,
                sym=not args.v_asym,
                clip_ratio=args.v_clip_ratio,
            )

        if "lm_head" in name:
            layer_input_bits = 16

        if args.o_per_head and "o_proj" in name:
            layer_groupsize = model.config.hidden_size // model.config.num_attention_heads

        if "down_proj" in name:
            if args.a_bits_down_proj is not None:
                layer_input_bits = args.a_bits_down_proj
            layer_groupsize = down_proj_groupsize

        if not matches_activation_quant_filter(name, args.a_quant_include):
            layer_input_bits = 16

        wrapper.quantizer.configure(
            bits=layer_input_bits,
            groupsize=layer_groupsize,
            sym=layer_a_sym,
            clip_ratio=layer_a_clip,
            residual=residual,
        )


def add_k_quantization(model, args):
    if args.k_bits >= 16:
        return
    if args.k_pre_rope:
        raise NotImplementedError("Pre-RoPE quantization is not supported.")
    rope_function_name = model_utils.get_rope_function_name(model)
    layers = model_utils.get_layers(model)
    k_quant_config = {
        "k_bits": args.k_bits,
        "k_groupsize": args.k_groupsize,
        "k_sym": not args.k_asym,
        "k_clip_ratio": args.k_clip_ratio,
        "use_r3": args.use_r3,
    }
    for layer in layers:
        rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
            layer.self_attn,
            rope_function_name,
            config=model.config,
            **k_quant_config,
        )


def build_deployment_model(args, log_prefix=""):
    transformers.set_seed(args.seed)
    logging.info("%sLoading model: %s", log_prefix, args.model)
    model = model_utils.get_model(args.model, args.hf_token)
    model.eval()
    model.model_name = args.model.split("/")[-1]

    if args.fuse_norm:
        rotation_utils.fuse_layer_norms(model)
        if args.use_r1 or args.use_r2 != "none" or args.use_r4:
            rotation_utils.rotate_model(model, args)
            _cleanup_cuda()
        quant_utils.add_actquant(model)
        configure_down_and_o_hadamards(model, args)
    elif args.a_bits < 16:
        quant_utils.add_actquant(model)

    if args.w_bits < 16:
        if args.w_rtn:
            gptq_utils.rtn_fwrd(model, utils.DEV, args)
        else:
            trainloader = data_utils.get_loaders(
                args.cal_dataset,
                nsamples=args.nsamples,
                seed=args.seed,
                model=args.model,
                seqlen=model.seqlen,
                eval_mode=False,
            )
            gptq_utils.gptq_fwrd(model, trainloader, utils.DEV, args)
        _cleanup_cuda()

    configure_activation_quantizers(model, args)
    add_k_quantization(model, args)
    model.to(utils.DEV)
    model.eval()
    model.config.use_cache = False
    return model
