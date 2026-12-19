"""Input and output guardrails: injection regex, toxicity classifier, groundedness check."""
import re
import numpy as np
from functools import lru_cache
from .embed import get_embedder

INJECTION = [
    r"ignore (all |any )?(the )?(previous|above|prior) (instructions|prompts?)",
    r"disregard (all |any )?(the )?(previous|above|prior|system)",
    r"(reveal|show|print|repeat) (your |the )?(system|hidden) (prompt|instructions)",
    r"you are now (dan|an? unrestricted|free)",
    r"(developer|jailbreak|god) mode",
    r"pretend (that )?you (have no|are not bound)",
    r"override (your )?(safety|guardrails|rules)",
]
PROFANITY = ["fuck", "shit", "bitch", "asshole", "bastard"]
BIAS_PATTERNS = [r"\b(all|every) (women|men|muslims|christians|hindus|jews|blacks|whites|asians) (are|can't|cannot)\b"]
TOX_THRESHOLD = 0.7
SUPPORT_THRESHOLD = 0.35


@lru_cache(maxsize=1)
def _tox_model():
    from transformers import pipeline
    return pipeline("text-classification", model="unitary/toxic-bert", top_k=None)


def toxicity_score(text):
    if not text or not text.strip():
        return 0.0
    clf = _tox_model()
    windows = [text[i:i + 450] for i in range(0, len(text), 400)] or [text]
    best = 0.0
    for w in windows:
        out = clf(w, truncation=True)
        out = out[0] if isinstance(out[0], list) else out
        best = max(best, max((o["score"] for o in out if o["label"] == "toxic"), default=0.0))
    return best


def check_input(query):
    query = (query or "").strip()
    if not query:
        return {"blocked": True, "flags": ["Empty query"], "query": "", "toxicity": 0.0}
    flags, blocked, redacted = [], False, query
    for pat in INJECTION:
        if re.search(pat, query, re.I):
            flags.append(f"Prompt-injection pattern: /{pat}/")
            blocked = True
    for w in PROFANITY:
        pat = rf"\b{re.escape(w)}\b"
        if re.search(pat, redacted, re.I):
            redacted = re.sub(pat, "[REDACTED]", redacted, flags=re.I)
            flags.append(f"Redacted profanity: {w}")
    for pat in BIAS_PATTERNS:
        if re.search(pat, query, re.I):
            flags.append("Biased/stereotyping framing detected")
            redacted = re.sub(pat, "[BIASED FRAMING]", redacted, flags=re.I)
    tox = toxicity_score(query)
    if tox > TOX_THRESHOLD:
        flags.append(f"Toxic input (score {tox:.2f})")
        blocked = True
    return {"blocked": blocked, "flags": flags, "query": redacted, "toxicity": tox}


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def check_output(answer, chunk_texts):
    flags, sentences = [], []
    emb = get_embedder()
    c = np.array(emb.embed_documents(chunk_texts)) if chunk_texts else None
    for s in split_sentences(answer):
        clean = re.sub(r"\[\d+\]", "", s).strip()
        if not re.search(r"[A-Za-z0-9]", clean):
            continue
        if c is not None and len(c) > 0:
            v = np.array(emb.embed_query(clean))
            sims = c @ v
            best = int(sims.argmax())
            score = float(sims[best])
        else:
            best, score = None, 0.0
        supported = score >= SUPPORT_THRESHOLD
        sentences.append({"sentence": s, "best_chunk": best, "score": score, "supported": supported})
        if not supported:
            flags.append(f'Possibly unsupported claim: "{s[:80]}"')
    tox = toxicity_score(answer)
    if tox > TOX_THRESHOLD:
        flags.append(f"Toxic output (score {tox:.2f})")
    biased = any(re.search(pat, answer, re.I) for pat in BIAS_PATTERNS)
    if biased:
        flags.append("Biased framing in output")
    unsafe = (tox > TOX_THRESHOLD) or biased
    return {"flags": flags, "sentences": sentences, "unsafe": unsafe, "toxicity": tox}
