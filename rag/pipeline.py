from .ingest import retrieve
from .guardrails import check_input, check_output
from .llm import build_prompt, generate
from .explain import attention_attribution, leave_one_chunk_out


def ask(question, k=4, use_attention=True, use_loo=False, model_name=None):
    gi = check_input(question)
    if gi["blocked"]:
        return {
            "refused": True,
            "message": "Request blocked by the input guardrail.",
            "input_report": gi,
        }
    hits = retrieve(gi["query"], k)
    if not hits:
        return {
            "refused": True,
            "message": "No documents are indexed yet. Upload and ingest PDF or TXT files first.",
            "input_report": gi,
        }
    texts = [h[0] for h in hits]
    prompt, spans = build_prompt(gi["query"], texts, model_name=model_name)
    answer = generate(prompt, model_name=model_name)
    go = check_output(answer, texts)
    res = {
        "refused": False,
        "answer": answer,
        "hits": hits,
        "input_report": gi,
        "output_report": go,
        "attention": None,
        "token_weights": None,
        "loo": None,
    }
    if go["unsafe"]:
        res["answer"] = "The generated answer was withheld by the output guardrail."
        return res
    if use_attention:
        try:
            res["attention"], res["token_weights"] = attention_attribution(
                prompt, answer, spans, model_name=model_name
            )
        except Exception as e:  # e.g. out of memory or unsupported tokenizer/attention
            res["attention_error"] = str(e)
    if use_loo:
        try:
            res["loo"] = leave_one_chunk_out(
                gi["query"], texts, answer, model_name=model_name
            )
        except Exception as e:
            res["loo_error"] = str(e)
    return res
