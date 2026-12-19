# Explainable RAG System with Ethical Guardrails & Dynamic Source Attribution
Aman Kumar (SAP 500125940) – Gen AI Project, Milestone 1

## Run
From the `explainable_rag` directory:
```bash
cd explainable_rag
pip install -r requirements.txt
python -m streamlit run app.py
```
(For Colab: run Streamlit with `npx localtunnel` or use `rag.pipeline.ask()` directly in a notebook.)

Upload PDFs/TXT in the sidebar, click **Ingest**, then ask questions.

### Model & Hardware Selection
- **GPU (CUDA):** defaults to `mistralai/Mistral-7B-Instruct-v0.2` in 4-bit quantization (requires accepting the Mistral license on Hugging Face and logging in with `huggingface-cli login` or setting `HF_TOKEN`).
- **CPU-only:** automatically defaults to `Qwen/Qwen2.5-0.5B-Instruct` so it runs without OOM crashes.
- Override anytime via `MODEL_NAME=<hf-repo-id>` or the **HuggingFace model** field in the sidebar.
- If you see `ImportError: huggingface-hub>=0.34.0,<1.0 is required`, run:
  `pip install "huggingface-hub>=0.34.0,<1.0"`

## Layout
- `rag/ingest.py` – load, chunk, deduplicate, embed (`all-MiniLM-L6-v2`), ChromaDB retrieval
- `rag/guardrails.py` – input (injection regex, word-boundary profanity redaction, bias patterns, `toxic-bert`) and output (toxicity, bias, per-sentence groundedness) checks
- `rag/llm.py` – local LLM loader (Mistral-7B 4-bit on GPU, Qwen2.5-0.5B on CPU). Override with `MODEL_NAME=...`
- `rag/explain.py` – attention attribution, leave-one-chunk-out baseline
- `rag/pipeline.py` – orchestration; `app.py` – Streamlit UI

## Notes
- Attention needs the model run locally with eager attention; `output_attentions` is memory-heavy
  (reduce chunk count/size or use a smaller model if you hit OOM).
- Compare attention share vs leave-one-chunk-out impact to test attention faithfulness (your open question).
- Llama Guard / NeMo Guardrails can be added in `check_input`/`check_output`; RAGAS evaluation not included yet.
