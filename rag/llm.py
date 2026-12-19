"""Local open-weight LLM (needed so attention outputs are available)."""
import gc
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_GPU_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
DEFAULT_CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_cache = {}


def get_model_name(model_name=None):
    if model_name:
        return model_name
    env_model = os.getenv("MODEL_NAME")
    if env_model:
        return env_model
    return DEFAULT_GPU_MODEL if torch.cuda.is_available() else DEFAULT_CPU_MODEL


def load(model_name=None):
    target = get_model_name(model_name)
    use_cuda = torch.cuda.is_available()
    use_4bit = use_cuda and os.getenv("LOAD_4BIT", "1") == "1"
    key = (target, use_4bit)

    if _cache.get("key") != key:
        if "model" in _cache:
            _cache.clear()
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        tok = AutoTokenizer.from_pretrained(target)
        kw = {"attn_implementation": "eager"}  # eager => attentions available
        if use_cuda:
            kw["device_map"] = "auto"
            if use_4bit:
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            else:
                kw["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(target, **kw).eval()
        _cache.update(key=key, tok=tok, model=model)
    return _cache["tok"], _cache["model"]


def _locate_spans(full, chunk_texts, raw_spans, user):
    off = full.find(user)
    if off != -1:
        return [(a + off, b + off) for a, b in raw_spans]
    spans = []
    cursor = 0
    for i, t in enumerate(chunk_texts, 1):
        label = f"[{i}] "
        idx = full.find(label + t, cursor)
        if idx != -1:
            start = idx + len(label)
        else:
            start = full.find(t, cursor)
            if start == -1:
                raise ValueError(f"Could not locate chunk [{i}] inside formatted prompt.")
        end = start + len(t)
        spans.append((start, end))
        cursor = end
    return spans


def build_prompt(question, chunk_texts, model_name=None):
    """Returns (full_prompt, [(start,end) char span of each chunk inside full_prompt])."""
    tok, _ = load(model_name)
    question = question.strip()
    header = (
        "Answer the question using ONLY the numbered context passages. Cite passages like [1]. "
        "If the context does not contain the answer, say you don't know.\n\nContext:\n"
    )
    ctx, raw_spans, pos = "", [], len(header)
    for i, t in enumerate(chunk_texts, 1):
        label = f"[{i}] "
        start = pos + len(ctx) + len(label)
        raw_spans.append((start, start + len(t)))
        ctx += label + t + "\n\n"
    user = header + ctx + f"Question: {question}"
    if getattr(tok, "chat_template", None):
        full = tok.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        full = user + "\n\nAnswer:\n"
    return full, _locate_spans(full, chunk_texts, raw_spans, user)


@torch.no_grad()
def generate(prompt, max_new_tokens=300, model_name=None):
    tok, model = load(model_name)
    device = next(model.parameters()).device
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gen_kw = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if pad_id is not None:
        gen_kw["pad_token_id"] = pad_id
    out = model.generate(**ids, **gen_kw)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
