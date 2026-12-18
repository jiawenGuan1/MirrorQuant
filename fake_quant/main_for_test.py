import utils
import torch
import model_utils
import data_utils
import transformers
import quant_utils
import rotation_utils
import gptq_utils
import eval_utils
import args_config_gen
import hadamard_utils
import adaptive_hh_utils
import hf_cache_utils
import logging
import os


MMLU_FALLBACK_DATASET = os.environ.get("DARTQUANT_MMLU_DATASET_PATH", "lukaemon/mmlu")
MMLU_ROOT_GROUP = "mmlu"


def _patch_filelock_missing_release():
    """Ignore stale lock-file release errors from copied/offline HF dataset caches."""
    try:
        import filelock._unix as filelock_unix
    except Exception:
        return

    original_release = getattr(filelock_unix.UnixFileLock, "_release", None)
    if original_release is None or getattr(original_release, "_dartquant_safe_release", False):
        return

    def safe_release(self):
        try:
            return original_release(self)
        except FileNotFoundError:
            self._context.lock_file_fd = None
            logging.warning("Ignored missing HuggingFace dataset lock file during release: %s", self.lock_file)

    safe_release._dartquant_safe_release = True
    filelock_unix.UnixFileLock._release = safe_release


def _matches_activation_quant_filter(name, include):
    if not include:
        return True

    aliases = {
        'all': ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'),
        'attn': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
        'qkv': ('q_proj', 'k_proj', 'v_proj'),
        'o': ('o_proj',),
        'mlp': ('gate_proj', 'up_proj', 'down_proj'),
        'upgate': ('gate_proj', 'up_proj'),
        'down': ('down_proj',),
    }

    for item in include:
        item = item.strip()
        if not item:
            continue
        if item == 'all':
            return True
        needles = aliases.get(item, (item,))
        if any(needle in name for needle in needles):
            return True
    return False


def _activation_clip_ratio_for_name(name, args):
    """Return the activation clip ratio for one Linear input quantizer."""
    if any(proj in name for proj in ('q_proj', 'k_proj', 'v_proj')):
        return args.a_clip_ratio_qkv if args.a_clip_ratio_qkv is not None else args.a_clip_ratio
    if 'o_proj' in name:
        return args.a_clip_ratio_o if args.a_clip_ratio_o is not None else args.a_clip_ratio
    if 'gate_proj' in name or 'up_proj' in name:
        return args.a_clip_ratio_upgate if args.a_clip_ratio_upgate is not None else args.a_clip_ratio
    if 'down_proj' in name:
        return args.a_clip_ratio_down if args.a_clip_ratio_down is not None else args.a_clip_ratio
    return args.a_clip_ratio


def _mmlu_group_tree(task_manager):
    group_config = task_manager._get_config(MMLU_ROOT_GROUP)
    return {
        group_name: list(task_manager.task_index[group_name]["task"])
        for group_name in group_config["task"]
    }


def _default_mmlu_names(task_manager):
    group_tree = _mmlu_group_tree(task_manager)
    names = {MMLU_ROOT_GROUP, *group_tree.keys()}
    for subtasks in group_tree.values():
        names.update(subtasks)
    return names


def _mmlu_task_config(task_manager, task_name, dataset_path):
    config = dict(task_manager._get_config(task_name))
    config["dataset_path"] = dataset_path

    if dataset_path == "lukaemon/mmlu":
        config["fewshot_split"] = "train"
        config["doc_to_text"] = (
            "{{input.strip()}}\n"
            "A. {{A}}\n"
            "B. {{B}}\n"
            "C. {{C}}\n"
            "D. {{D}}\n"
            "Answer:"
        )
        config["doc_to_choice"] = ["A", "B", "C", "D"]
        config["doc_to_target"] = "{{target}}"

    return config


def _build_mmlu_config(task_manager, task_name, dataset_path):
    group_tree = _mmlu_group_tree(task_manager)
    task_to_group = {
        subtask: group_name
        for group_name, subtasks in group_tree.items()
        for subtask in subtasks
    }

    def build_group(group_name):
        return {
            "group": group_name,
            "task": [
                _mmlu_task_config(task_manager, subtask, dataset_path)
                for subtask in group_tree[group_name]
            ],
        }

    if task_name == MMLU_ROOT_GROUP:
        return {
            "group": MMLU_ROOT_GROUP,
            "task": [build_group(group_name) for group_name in group_tree],
        }
    if task_name in group_tree:
        return build_group(task_name)
    if task_name in task_to_group:
        return _mmlu_task_config(task_manager, task_name, dataset_path)
    return None


def _resolve_lm_eval_tasks(task_names):
    from lm_eval.tasks import TaskManager

    default_task_manager = TaskManager()
    eval_task_manager = TaskManager()
    eval_tasks = []
    default_mmlu_names = _default_mmlu_names(default_task_manager)

    for task_name in task_names:
        mmlu_config = _build_mmlu_config(
            default_task_manager,
            task_name,
            MMLU_FALLBACK_DATASET,
        )
        if mmlu_config is None:
            eval_tasks.append(task_name)
        else:
            eval_tasks.append(mmlu_config)

    if any(isinstance(task, dict) for task in eval_tasks):
        for registered_task_name in default_mmlu_names:
            eval_task_manager.task_index.pop(registered_task_name, None)
        eval_task_manager._all_tasks = sorted(eval_task_manager.task_index.keys())
        logging.info("Using %s for lm_eval MMLU tasks.", MMLU_FALLBACK_DATASET)

    return eval_tasks, eval_task_manager


def main():
    _patch_filelock_missing_release()

    args = args_config_gen.parser_gen()

    if args.r1_path and '.pt' not in args.r1_path and '.bin' not in args.r1_path:
        args.r1_path += '/' + args.r1_path.split('/')[-1] + '.pt'

    if args.r2_path and '.pt' not in args.r2_path and '.bin' not in args.r2_path:
        args.r2_path += '/' + args.r2_path.split('/')[-1] + '.pt'

    if args.adaptive_r4_path and '.pt' not in args.adaptive_r4_path and '.bin' not in args.adaptive_r4_path:
        args.adaptive_r4_path += '/' + args.adaptive_r4_path.split('/')[-1] + '.pt'
    adaptive_r4_state = {}
    if args.use_adaptive_r4:
        if not args.use_r4:
            raise ValueError("--use_adaptive_r4 requires --use_r4")
        if args.adaptive_r4_quant_only and args.a_bits >= 16:
            logging.warning("--adaptive_r4_quant_only is enabled but --a_bits >= 16; adaptive R4 will be inactive unless a down_proj activation quantizer uses <16 bits.")
        adaptive_r4_state = adaptive_hh_utils.load_adaptive_householder_state(args.adaptive_r4_path)
        logging.info(
            "Loaded adaptive R4 Householder state from %s (quant_only=%s)",
            args.adaptive_r4_path,
            args.adaptive_r4_quant_only,
        )

    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project, entity=args.wandb_id)
        wandb.config.update(args)

    transformers.set_seed(args.seed)
    model = model_utils.get_model(args.model, args.hf_token)
    model.eval()
    model.model_name = args.model.split('/')[-1]

    # Rotate the weights
    if args.fuse_norm:
        logging.info("Fuse LayerNorms")
        logging.info("Rotate the model use_r1={}, use_r2={}, use_r4={}, use_r3={}".format(
            args.use_r1, args.use_r2, args.use_r4, args.use_r3))

        rotation_utils.fuse_layer_norms(model)
        if args.use_r1 or args.use_r2 != 'none' or args.use_r4:
            rotation_utils.rotate_model(model, args)
        utils.cleanup_memory(verbos=True)

        quant_utils.add_actquant(model)  # Add Activation Wrapper to the model
        qlayers = quant_utils.find_qlayers(model)
        for name in qlayers:
            if args.use_r4 and 'down_proj' in name:
                had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
                if args.r4_base_mode == 'hadamard':
                    qlayers[name].online_full_had = True
                    qlayers[name].had_K = had_K
                    qlayers[name].K = K
                qlayers[name].fp32_had = args.fp32_had
                if args.use_adaptive_r4:
                    layer_id = adaptive_hh_utils.layer_id_from_name(name)
                    if layer_id is None:
                        raise ValueError(f"cannot parse layer id from down_proj wrapper name: {name}")
                    vectors = adaptive_hh_utils.get_layer_vectors(adaptive_r4_state, layer_id, "r4")
                    if vectors is None:
                        if adaptive_hh_utils.is_layer_gated_off(adaptive_r4_state, layer_id):
                            logging.info("Skip adaptive R4 for gated-off layer %s", layer_id)
                            continue
                        raise KeyError(f"adaptive R4 vectors for layer {layer_id} not found in {args.adaptive_r4_path}")
                    vectors = vectors.to(device=utils.DEV)
                    if args.adaptive_r4_quant_only:
                        qlayers[name].set_input_quant_householder(vectors)
                    else:
                        adaptive_hh_utils.apply_input_householder_to_linear_weight(qlayers[name].module, vectors)
                        qlayers[name].set_online_householder(vectors)
            if args.use_r2 == 'online' and 'o_proj' in name:
                had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
                qlayers[name].online_partial_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].had_dim = model.config.hidden_size // model.config.num_attention_heads
                qlayers[name].fp32_had = args.fp32_had
    elif args.a_bits < 16:
        logging.info("Add activation quantization: a_bits={}, a_groupsize={}, a_sym={}, a_clip_ratio={}".format(
            args.a_bits, args.a_groupsize, not (args.a_asym), args.a_clip_ratio))
        # Add Activation Wrapper to the model as the rest of the code assumes it is present
        quant_utils.add_actquant(model)

    if args.w_bits < 16:
        logging.info("Add weight quantization: w_rtn = {}, w_bits = {}, w_groupsize = {}, w_sym = {}, w_clip = {}".format(
            args.w_rtn, args.w_bits, args.w_groupsize, not (args.w_asym), args.w_clip))

        save_dict = {}
        if args.load_qmodel_path:  # Load Quantized Rotated Model
            # assert args.fuse_norm, "Model should be fused to load a quantized model!"
            assert not args.save_qmodel_path, "Cannot save a quantized model if it is already loaded!"
            logging.info("Load quantized model from: {}.".format(args.load_qmodel_path))
            utils.load_model_in_parts(model, args.load_qmodel_path)
            # save_dict = torch.load(args.load_qmodel_path, map_location='cpu')
            # model.load_state_dict(save_dict["model"])

        elif not args.w_rtn:  # GPTQ Weight Quantization
            model_type = model_utils.model_type_extractor(model)
            assert model_utils.is_llama_like_model_type(model_type), (
                f"Only Llama-like models are supported for GPTQ, got {model_type}!"
            )

            trainloader = data_utils.get_loaders(
                args.cal_dataset, nsamples=args.nsamples,
                seed=args.seed, model=args.model,
                seqlen=model.seqlen, eval_mode=False
            )
            # 精度补偿：
            if args.w_ft:
                w_fine_tuning.w_ft(model, trainloader, utils.DEV, args)
            quantizers = gptq_utils.gptq_fwrd(model, trainloader, utils.DEV, args)
            save_dict["w_quantizers"] = quantizers
        else:  # RTN Weight Quantization

            if args.w_ft:  # 精度补偿：
                trainloader = data_utils.get_loaders(
                    args.cal_dataset, nsamples=args.nsamples,
                    seed=args.seed, model=args.model,
                    seqlen=model.seqlen, eval_mode=False
                )
                w_fine_tuning.w_ft(model, trainloader, utils.DEV, args)
            quantizers = gptq_utils.rtn_fwrd(model, utils.DEV, args)
            save_dict["w_quantizers"] = quantizers

        if args.save_qmodel_path:
            folder_name = f'{model.model_name}'
            folder_name += f'_w{args.w_bits}'
            folder_name += '_r1' if args.use_r1 else ''
            folder_name += '_r2' if args.use_r2 != 'none' else ''
            folder_name += '' if args.r2_path else '_r'
            folder_name += '_r3' if args.use_r3 else ''
            folder_name += '_r4' if args.use_r4 else ''
            folder_name += '_rtn' if args.w_rtn else '_gptq'
            folder_name += '_clip' if args.w_clip else ''
            folder_name += f'_g{args.w_groupsize}' if args.w_groupsize > 0 else ''
            folder_name += '_asym' if args.w_asym else ''
            folder_name += '_smooth' if args.smooth else ''
            folder_name += '_ft' if args.w_ft else ''
            args.save_qmodel_path = os.path.join(args.save_qmodel_path, folder_name)
            if not os.path.exists(args.save_qmodel_path):
                os.makedirs(args.save_qmodel_path)
            logging.info("Save quantized model to: {}.".format(args.save_qmodel_path))
            utils.save_model_in_parts(model, args.save_qmodel_path, prefix=f'{model.model_name}_part')
            # save_dict["model"] = model.state_dict()
            # torch.save(save_dict, args.save_qmodel_path)

    # Add Input Quantization
    if args.a_bits < 16 or args.v_bits < 16:
        logging.info("Add v quantization: v_bits={}, v_groupsize={}, v_sym={}, v_clip_ratio={}".format(
            args.v_bits, args.v_groupsize, not (args.v_asym), args.v_clip_ratio))
        if any(value is not None for value in (
            args.a_clip_ratio_qkv,
            args.a_clip_ratio_o,
            args.a_clip_ratio_upgate,
            args.a_clip_ratio_down,
        )):
            logging.info(
                "Activation clip overrides: global=%s, qkv=%s, o=%s, upgate=%s, down=%s",
                args.a_clip_ratio,
                args.a_clip_ratio_qkv,
                args.a_clip_ratio_o,
                args.a_clip_ratio_upgate,
                args.a_clip_ratio_down,
            )
        if args.a_quant_include:
            logging.info("Activation quantization include filter: {}".format(args.a_quant_include))

        qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
        down_proj_groupsize = -1
        if args.a_groupsize > 0 and "llama" in args.model:
            down_proj_groupsize = utils.llama_down_proj_groupsize(model, args.a_groupsize)

        for name in qlayers:
            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize
            layer_a_sym = not (args.a_asym)
            layer_a_clip = _activation_clip_ratio_for_name(name, args)
            residual = args.a_residual

            if 'v_proj' in name and args.v_bits < 16:  # Set the v_proj precision
                qlayers[name].out_quantizer.configure(bits=args.v_bits,
                                                      groupsize=args.v_groupsize,
                                                      sym=not (args.v_asym),
                                                      clip_ratio=args.v_clip_ratio)

            if 'lm_head' in name:  # Skip lm_head quantization
                layer_input_bits = 16

            if args.o_per_head and 'o_proj' in name:  # Set the o_proj precision
                num_heads = model.config.num_attention_heads
                model_dim = model.config.hidden_size
                layer_groupsize = model_dim // num_heads

            if 'down_proj' in name:  # Set the down_proj precision
                if args.a_bits_down_proj is not None:
                    layer_input_bits = args.a_bits_down_proj
                layer_groupsize = down_proj_groupsize

            if not _matches_activation_quant_filter(name, args.a_quant_include):
                layer_input_bits = 16

            qlayers[name].quantizer.configure(bits=layer_input_bits,
                                              groupsize=layer_groupsize,
                                              sym=layer_a_sym,
                                              clip_ratio=layer_a_clip,
                                              residual=residual)

    if args.k_bits < 16:
        logging.info("Add k quantization: k_bits={}, k_groupsize={}, k_sym={}, k_clip_ratio={}".format(
            args.k_bits, args.k_groupsize, not (args.k_asym), args.k_clip_ratio))

        if args.k_pre_rope:
            raise NotImplementedError("Pre-RoPE quantization is not supported yet!")
        else:
            rope_function_name = model_utils.get_rope_function_name(model)
            layers = model_utils.get_layers(model)
            k_quant_config = {'k_bits': args.k_bits, "k_groupsize": args.k_groupsize,
                              "k_sym": not (args.k_asym), "k_clip_ratio": args.k_clip_ratio,
                              'use_r3': args.use_r3, 'k_quant_axis': args.k_quant_axis}
            for layer_id, layer in enumerate(layers):
                k_quant_config['layer_id'] = layer_id
                rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
                    layer.self_attn,
                    rope_function_name,
                    config=model.config,
                    **k_quant_config)

    if args.distribute:
        utils.distribute_model(model)
    else:
        model.to(utils.DEV)

    # Keep GPTQ calibration unchanged. Only the two evaluation passes use fusion.
    backend = os.environ.get("R4_BACKEND", "fused")
    if backend not in ("fused", "eager"):
        raise ValueError("R4_BACKEND must be fused or eager")
    fused_layers = []
    if backend == "fused":
        from r4_fused import enable_fusion
        fused_layers = [layer.mlp.down_proj for layer in model.model.layers]
        if len(fused_layers) != model.config.num_hidden_layers:
            raise RuntimeError("Expected one down projection per decoder layer")
        for layer in fused_layers:
            enable_fusion(layer)
    logging.info("R4 backend=%s, fused layers=%d", backend, len(fused_layers))

    def check_fusion(stage):
        if not fused_layers:
            return
        counts = [layer.fused_calls for layer in fused_layers]
        if min(counts) == 0:
            raise RuntimeError(f"{stage}: missing fused R4 calls: {counts}")
        logging.info("%s: fused R4+A%d active on all %d layers, calls/layer=%d..%d",
                     stage, fused_layers[0].quantizer.bits, len(counts), min(counts), max(counts))
        for layer in fused_layers:
            layer.fused_calls = 0

    if args.ppl_eval:
        logging.info("Evaluating PPL on datasets: {}".format(args.ppl_eval_dataset))
        for dataset in args.ppl_eval_dataset:
            testenc = data_utils.get_loaders(
                dataset,
                seed=args.seed,
                model=args.model,
                seqlen=model.seqlen,
                hf_token=args.hf_token,
                eval_mode=True)
            dataset_ppl = eval_utils.ppl_evaluator(model, testenc, utils.DEV, args)
            logging.info(f'{dataset.upper()} PPL: {dataset_ppl:.2f}')

            if not args.log_to_console:
                print(f'{dataset.upper()} PPL: {dataset_ppl:.2f}')

            if args.wandb:
                wandb.log({'ppl/{}'.format(dataset.upper()): dataset_ppl})

        check_fusion("PPL")

    if args.lm_eval:
        logging.info("Evaluating on downstream tasks: {}".format(args.tasks))
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        from lm_eval.tasks import TaskManager   # lm_eval==0.4.3

        hf_token = model_utils.resolve_hf_token(args.hf_token)
        tokenizer_kwargs = hf_cache_utils.with_model_cache(
            args.model, {"use_fast": False, "use_auth_token": hf_token}
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
        hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.lm_eval_batch_size)

        task_manager = TaskManager()
        task_names = task_manager.match_tasks(args.tasks)
        eval_tasks, eval_task_manager = _resolve_lm_eval_tasks(task_names)

        results = lm_eval.simple_evaluate(
            hflm,
            tasks=eval_tasks,
            task_manager=eval_task_manager,
            limit=args.lm_eval_limit,
        )['results']
        if args.lm_eval_limit is not None:
            logging.info("lm_eval proxy limit: %s", args.lm_eval_limit)

        # Keep the paper's task metrics explicit.  Falling back to whichever
        # metric happens to be present can silently mix acc and acc_norm across
        # runs when lm_eval task definitions or caches change.
        normalized_tasks = {
            'piqa', 'hellaswag', 'arc_easy', 'arc_challenge', 'openbookqa'
        }
        metric_vals = {}
        selected_metrics = {}
        for task, result in results.items():
            preferred_key = 'acc_norm,none' if task in normalized_tasks else 'acc,none'
            if preferred_key not in result:
                available = sorted(key for key in result if key.startswith('acc'))
                raise RuntimeError(
                    f"Missing required lm_eval metric {preferred_key!r} for {task!r}; "
                    f"available accuracy metrics: {available}"
                )
            metric_vals[task] = round(result[preferred_key] * 100, 2)
            selected_metrics[task] = preferred_key

        logging.info("Selected lm_eval metrics: %s", selected_metrics)

        primary_tasks = [task for task in args.tasks if task in metric_vals]
        if not primary_tasks:
            primary_tasks = list(metric_vals.keys())
            logging.warning(
                "Could not match requested top-level tasks in lm_eval results; "
                "falling back to averaging all returned result keys."
            )
        missing_tasks = [task for task in args.tasks if task not in metric_vals]
        if missing_tasks:
            logging.warning("Requested tasks missing from lm_eval results: %s", missing_tasks)

        metric_vals['acc_avg'] = round(
            sum(metric_vals[task] for task in primary_tasks) / len(primary_tasks), 2)
        logging.info("acc_avg is averaged over top-level tasks: %s", primary_tasks)

        logging.info(metric_vals)
        check_fusion("lm-eval")

        if args.wandb:
            wandb.log(metric_vals)

    logging.info('--' * 30 + '\n\n')
    print("The end")


if __name__ == '__main__':
    main()
