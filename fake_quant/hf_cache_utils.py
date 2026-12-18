import os
from pathlib import Path


DEFAULT_MODEL_CACHE = os.path.join(
    os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface")),
    "hub",
)
LARGE_LLAMA_MODEL_IDS = {
    "meta-llama/Llama-2-70b-hf",
    "meta-llama/Meta-Llama-3-70B",
    "meta-llama/Llama-3.1-70B",
}


def get_model_cache_dir(model_name: str | None) -> str | None:
    """Return a model-only cache override.

    This intentionally does not touch dataset cache locations.  It is only used
    as the `cache_dir` argument for HuggingFace model/tokenizer/config loading.
    """
    model_name_str = str(model_name)
    model_name_lower = model_name_str.lower()
    is_large_llama = (
        model_name_str in LARGE_LLAMA_MODEL_IDS
        or "llama-2-70b-hf" in model_name_lower
        or "meta-llama-3-70b" in model_name_lower
        or "llama-3.1-70b" in model_name_lower
    )
    if not is_large_llama:
        return None
    cache_dir = os.environ.get(
        "DARTQUANT_MODEL_CACHE",
        os.environ.get(
            "DARTQUANT_LLAMA2_70B_MODEL_CACHE",
            os.environ.get(
                "LLAMA2_70B_MODEL_CACHE",
                os.environ.get("HF_HUB_CACHE", DEFAULT_MODEL_CACHE),
            ),
        ),
    )
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return cache_dir


def with_model_cache(model_name: str | None, kwargs: dict | None = None) -> dict:
    kwargs = dict(kwargs or {})
    cache_dir = get_model_cache_dir(model_name)
    if cache_dir is not None:
        kwargs.setdefault("cache_dir", cache_dir)
    return kwargs
