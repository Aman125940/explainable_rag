"""Explainability: (1) retrieval similarity, (2) attention-based attribution,
(3) leave-one-chunk-out faithfulness baseline."""
import numpy as np
import torch
from .llm import load, generate, build_prompt
from .embed import get_embedder


@torch.no_grad()
def attention_attribution(prompt, answer, spans, last_layers=4, model_name=None):
    """Mean attention from answer tokens to each chunk's tokens (last layers, head-averaged).
    Returns (chunk_share[list], token_weights[list of [(start,end,w)] relative to chunk text])."""
    if not answer or not spans:
        return [0.0] * len(spans), [[] for _ in spans]
    tok, model = load(model_name)
    if not getattr(tok, "is_fast", False):
        raise ValueError("Attention attribution requires a fast tokenizer with offset_mapping support.")
    enc = tok(prompt + answer, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    offs = enc.pop("offset_mapping")[0].tolist()
    device = next(model.parameters()).device
    out = model(**enc.to(device), output_attentions=True)
    if not getattr(out, "attentions", None):
        raise RuntimeError("Model did not return attention weights (requires eager attention).")
    att = torch.stack([a[0] for a in out.attentions[-last_layers:]]).mean(dim=(0, 1))  # (seq, seq)
    ans_idx = [i for i, (s, e) in enumerate(offs) if e > len(prompt) and e > s]
    if not ans_idx:
        return [0.0] * len(spans), [[] for _ in spans]
    a = att[ans_idx].mean(dim=0).float().cpu().numpy()  # attention per source token
    shares, tokw = [], []
    for cs, ce in spans:
        idx = [i for i, (s, e) in enumerate(offs) if s < ce and e > cs and e > s]
        shares.append(float(a[idx].sum()) if idx else 0.0)
        tokw.append([
            (max(0, offs[i][0] - cs), min(ce - cs, offs[i][1] - cs), float(a[i]))
            for i in idx
        ])
    tot = sum(shares) or 1.0
    return [s / tot for s in shares], tokw


def leave_one_chunk_out(question, chunk_texts, original_answer, max_new_tokens=300, model_name=None):
    """Importance of chunk i = 1 - cosine(original answer, answer without chunk i)."""
    if not chunk_texts:
        return []
    emb = get_embedder()
    base = np.array(emb.embed_query(original_answer))
    scores = []
    for i in range(len(chunk_texts)):
        rest = chunk_texts[:i] + chunk_texts[i + 1:]
        p, _ = build_prompt(question, rest, model_name=model_name)
        alt = generate(p, max_new_tokens, model_name=model_name)
        scores.append(max(0.0, float(1 - np.array(emb.embed_query(alt)) @ base)))
    return scores
