import datasets
import os
import random
import transformers
import hf_cache_utils


DEFAULT_HF_DATASETS_CACHE = os.path.join(
    os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface")),
    "datasets",
)


def _datasets_cache_root():
    return os.environ.get("HF_DATASETS_CACHE", DEFAULT_HF_DATASETS_CACHE)


def _load_arrow_dataset(relative_path):
    arrow_path = os.path.join(_datasets_cache_root(), *relative_path)
    if not os.path.exists(arrow_path):
        raise FileNotFoundError(arrow_path)
    return datasets.Dataset.from_file(arrow_path)


def _load_wikitext2_cached(split):
    filename = {
        "train": "wikitext-train.arrow",
        "test": "wikitext-test.arrow",
        "validation": "wikitext-validation.arrow",
    }[split]
    return _load_arrow_dataset(
        [
            "wikitext",
            "wikitext-2-raw-v1",
            "0.0.0",
            "b08601e04326c79dfdd32d625aee71d232d685c3",
            filename,
        ]
    )


def _load_ptb_cached(split):
    filename = {
        "train": "ptb_text_only-train.arrow",
        "test": "ptb_text_only-test.arrow",
        "validation": "ptb_text_only-validation.arrow",
    }[split]
    return _load_arrow_dataset(
        [
            "ptb_text_only",
            "penn_treebank",
            "1.1.0",
            "8d1b97746fb9765d140e569ec5ddd35e20af4d37761f5e1bf357ea0b081f2c1f",
            filename,
        ]
    )


def _resolve_hf_token(hf_token=None):
    if hf_token:
        return hf_token
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )


def _load_c4_validation_cached():
    try:
        return datasets.load_dataset(
            'allenai/c4',
            data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
            split='validation',
        )
    except Exception as exc:
        message = str(exc)
        cached_config = 'default-c7bc8b0aefc5e48f'
        if "Couldn't find cache for allenai/c4" not in message or cached_config not in message:
            try:
                return _load_arrow_dataset(
                    [
                        'allenai___c4',
                        'default-c7bc8b0aefc5e48f',
                        '0.0.0',
                        '1588ec454efa1a09f29cd18ddd04fe05fc8653a2',
                        'c4-validation.arrow',
                    ]
                )
            except FileNotFoundError:
                raise
        try:
            return datasets.load_dataset('allenai/c4', cached_config, split='validation')
        except Exception:
            return _load_arrow_dataset(
                [
                    'allenai___c4',
                    'default-c7bc8b0aefc5e48f',
                    '0.0.0',
                    '1588ec454efa1a09f29cd18ddd04fe05fc8653a2',
                    'c4-validation.arrow',
                ]
            )


def get_wikitext2(nsamples, seed, seqlen, model, hf_token, eval_mode=False):
    hf_token = _resolve_hf_token(hf_token)

    tokenizer_kwargs = hf_cache_utils.with_model_cache(model, {"use_fast": False})
    if hf_token is not None:
        tokenizer_kwargs["use_auth_token"] = hf_token
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)

    if eval_mode:
        try:
            testdata = datasets.load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        except Exception:
            testdata = _load_wikitext2_cached('test')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
        return testenc
    else:
        try:
            traindata = datasets.load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
        except Exception:
            traindata = _load_wikitext2_cached('train')
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
        random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_c4_new(nsamples, seed, seqlen, model, hf_token=None, eval_mode=False):
    hf_token = _resolve_hf_token(hf_token)

    tokenizer_kwargs = hf_cache_utils.with_model_cache(model, {"use_fast": False})
    if hf_token is not None:
        tokenizer_kwargs["use_auth_token"] = hf_token
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)

    if eval_mode:
        # ~/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f
        # , data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}
        # valdata = datasets.load_dataset(
        #    'allenai/c4', 'default-c7bc8b0aefc5e48f', split='validation')
        valdata = _load_c4_validation_cached()
        valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
        valenc = valenc.input_ids[:, :(256 * seqlen)]

        class TokenizerWrapper:
            def __init__(self, input_ids):
                self.input_ids = input_ids
        valenc = TokenizerWrapper(valenc)
        return valenc
    else:
        # ~/.cache/huggingface/datasets/allenai___c4/default-b04fc8a0b8562884
        # data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}
        # traindata = datasets.load_dataset(
        #     'allenai/c4', 'default-b04fc8a0b8562884', split='train')
        traindata = datasets.load_dataset('allenai/c4', 'en', split='train', trust_remote_code=True)

        random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_ptb_new(nsamples, seed, seqlen, model, hf_token, eval_mode=False):
    hf_token = _resolve_hf_token(hf_token)

    tokenizer_kwargs = hf_cache_utils.with_model_cache(model, {"use_fast": False})
    if hf_token is not None:
        tokenizer_kwargs["use_auth_token"] = hf_token
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)

    if eval_mode:
        try:
            testdata = datasets.load_dataset('ptb_text_only', 'penn_treebank', split='test', trust_remote_code=True)
        except Exception:
            testdata = _load_ptb_cached('test')
        testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')
        return testenc
    else:
        try:
            traindata = datasets.load_dataset('ptb_text_only', 'penn_treebank', split='train', trust_remote_code=True)
        except Exception:
            traindata = _load_ptb_cached('train')
        trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
        random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_loaders(
    name, nsamples=128, seed=0, seqlen=2048, model='', hf_token=None, eval_mode=False
):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model, hf_token, eval_mode)
    if 'ptb' in name:
        return get_ptb_new(nsamples, seed, seqlen, model, hf_token, eval_mode)
    if 'c4' in name:
        return get_c4_new(nsamples, seed, seqlen, model, hf_token, eval_mode)
