import html
import tempfile
from pathlib import Path
import streamlit as st
import torch
from rag.ingest import chunk_count, clear_store, ingest_files
from rag.llm import get_model_name
from rag.pipeline import ask

st.set_page_config(
    page_title="Explainable RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Explainable RAG with Ethical Guardrails")


def _ingest_uploaded(uploaded_files):
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in uploaded_files:
            p = Path(tmp) / Path(f.name).name
            with open(p, "wb") as out:
                out.write(f.getbuffer())
            paths.append(p)
        with st.spinner("Chunking and embedding..."):
            return ingest_files(paths)


def _safe_chunk_count():
    try:
        return chunk_count()
    except Exception:
        return None


with st.sidebar:
    st.header("Admin: upload corpus")
    files = st.file_uploader("PDF / TXT", type=["pdf", "txt"], accept_multiple_files=True, key="sidebar_uploader")
    if st.button("Ingest", key="sidebar_ingest") and files:
        try:
            stored = _ingest_uploaded(files)
            if stored:
                st.success(f"Stored {stored} chunks")
            else:
                st.warning("No readable text chunks were extracted from the uploaded file(s).")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

    indexed = _safe_chunk_count()
    if indexed is not None:
        st.caption(f"Indexed chunks: **{indexed}**")

    if st.button("Clear knowledge base"):
        try:
            clear_store()
            st.success("Knowledge base cleared.")
            st.rerun()
        except Exception as e:
            st.error(f"Could not clear knowledge base: {e}")

    st.divider()
    device_label = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    st.caption(f"Compute device: **{device_label}**")
    model_name = st.text_input("HuggingFace model", value=get_model_name())
    k = st.slider("Chunks to retrieve", 2, 6, 4)
    use_att = st.checkbox("Attention attribution", True)
    use_loo = st.checkbox("Leave-one-chunk-out (slow)", False)


def highlight(text, toks):
    if not toks:
        return html.escape(text)
    ws = sorted(w for _, _, w in toks)
    thr = ws[int(len(ws) * 0.8)] if len(ws) > 4 else 0
    out, last = "", 0
    for s, e, w in sorted(toks):
        s, e = max(0, s), min(len(text), e)
        if w >= thr and s >= last and e > s:
            out += html.escape(text[last:s]) + f"<mark>{html.escape(text[s:e])}</mark>"
            last = e
    return out + html.escape(text[last:])


main_files = None
if not indexed:
    st.info("No documents are indexed yet. Upload PDF or TXT files below (or in the left sidebar) and click **Ingest**.")
    main_files = st.file_uploader("Upload PDF / TXT", type=["pdf", "txt"], accept_multiple_files=True, key="main_uploader")
    if st.button("Ingest uploaded documents", key="main_ingest") and main_files:
        try:
            stored = _ingest_uploaded(main_files)
            if stored:
                st.success(f"Stored {stored} chunks")
                st.rerun()
            else:
                st.warning("No readable text chunks were extracted from the uploaded file(s).")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

q = st.text_input("Ask a question about the documents")
if st.button("Ask") and q:
    r = None
    try:
        pending_files = files or main_files
        if not indexed and pending_files:
            stored = _ingest_uploaded(pending_files)
            if not stored:
                st.warning("No readable text chunks were extracted from the uploaded file(s).")
        with st.spinner("Running guarded RAG pipeline..."):
            r = ask(q, k, use_att, use_loo, model_name=model_name.strip() or None)
    except Exception as e:
        st.error(f"Pipeline error: {e}")
    if r is not None:
        if r["refused"]:
            if r["input_report"].get("blocked"):
                st.error(r["message"])
                st.json(r["input_report"])
            else:
                st.warning(r["message"])
        else:
            st.subheader("Answer")
            st.write(r["answer"])
            st.subheader("Evidence")
            for i, (txt, src, page, sim) in enumerate(r["hits"]):
                page_str = f" p.{page + 1}" if isinstance(page, int) else ""
                cap = f"[{i + 1}] {src}{page_str} | similarity {sim:.2f}"
                if r["attention"]:
                    cap += f" | attention share {r['attention'][i]:.0%}"
                if r["loo"]:
                    cap += f" | leave-one-out impact {r['loo'][i]:.2f}"
                with st.expander(cap, expanded=i == 0):
                    tw = r["token_weights"][i] if r["token_weights"] else None
                    st.markdown(highlight(txt, tw), unsafe_allow_html=True)
            if r.get("attention_error"):
                st.warning("Attention attribution failed: " + r["attention_error"])
            if r.get("loo_error"):
                st.warning("Leave-one-out attribution failed: " + r["loo_error"])
            st.subheader("Safety report")
            st.write("**Input flags:**", r["input_report"]["flags"] or "none")
            st.write("**Output flags:**", r["output_report"]["flags"] or "none")
            with st.expander("Per-sentence support"):
                for s in r["output_report"]["sentences"]:
                    ref = f"[{s['best_chunk'] + 1}]" if s["best_chunk"] is not None else "none"
                    st.write(("✅ " if s["supported"] else "⚠️ ") + s["sentence"] + f" (→ {ref}, {s['score']:.2f})")
