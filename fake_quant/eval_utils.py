import model_utils
import torch
import torch.nn as nn
import math
from tqdm import tqdm




@torch.no_grad()
def ppl_evaluator(model, testenc, dev, args):

    model.eval()

    model_type = model_utils.model_type_extractor(model)
    if 'opt' in args.model:
        opt_type = True
        llama_type = False
        model.model.decoder = model.model.decoder.to(dev)
    elif model_utils.is_llama_like_model_type(model_type):
        llama_type = True
        opt_type = False
        # model = model.to(dev)

    else:
        raise ValueError(f'Unknown model {args.model} ({model_type})')

    use_cache = model.config.use_cache
    model.config.use_cache = False

    # Convert the whole text of evaluation dataset into batches of sequences.
    input_ids = testenc.input_ids  # (1, text_len)
    nsamples = input_ids.numel() // model.seqlen
    input_ids = input_ids[:, :nsamples * model.seqlen].view(nsamples, model.seqlen)  # (nsamples, seqlen)

    batch_size = args.ppl_eval_batch_size
    input_batches = [input_ids[i:i + batch_size] for i in range(0, nsamples, batch_size)]
    nll_sum = torch.tensor(0.0, device=dev)
    token_count = 0

    # 初始化带有动态描述的tqdm
    pbar = tqdm(input_batches, desc="Evaluating PPL")

    for batch_cpu in pbar:
        batch = batch_cpu.to(dev)
        if opt_type:
            outputs = model.model.decoder(batch)
        elif llama_type:
            outputs = model.model(batch)
        hidden_states = outputs[0]
        logits = model.lm_head(hidden_states)
        shift_logits = logits[:, :-1, :]
        shift_labels = batch_cpu[:, 1:].to(model.lm_head.weight.device)
        loss_fct = nn.CrossEntropyLoss(reduction="sum")
        loss = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        if not math.isnan(loss.float()):
            nll_sum += loss.float().to(nll_sum.device)
            token_count += shift_labels.numel()

        # 动态更新tqdm描述中的PPL
        if token_count > 0:
            current_ppl = torch.exp(nll_sum / token_count)
            pbar.set_description(f"PPL: {current_ppl.item():.2f}")

    final_ppl = torch.exp(nll_sum / token_count)
    model.config.use_cache = use_cache

    return final_ppl.item()
