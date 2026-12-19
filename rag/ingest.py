"""Ingest PDFs/text -> chunks -> embeddings -> ChromaDB (cosine)."""
import hashlib
import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from .embed import get_embedder

DB_DIR = os.getenv("CHROMA_DIR", str(Path(__file__).resolve().parent.parent / "chroma_db"))

def get_store():
    return Chroma(
        collection_name="docs",
        embedding_function=get_embedder(),
        persist_directory=DB_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )

def chunk_count():
    return get_store()._collection.count()

def clear_store():
    get_store().reset_collection()

def ingest_files(paths):
    docs = []
    for p in map(Path, paths):
        if p.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(p))
        else:
            loader = TextLoader(str(p), autodetect_encoding=True)
        docs.extend(loader.load())
    if not docs:
        return 0
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    if not chunks:
        return 0
    ids = []
    for i, c in enumerate(chunks):
        src = Path(c.metadata.get("source", "doc")).name
        c.metadata["source"] = src
        key = f"{src}|{c.metadata.get('page', '')}|{i}|{c.page_content}"
        ids.append(hashlib.sha256(key.encode("utf-8")).hexdigest()[:24])
    get_store().add_documents(chunks, ids=ids)
    return len(chunks)

def retrieve(query, k=4):
    """Return [(text, source, page, similarity)]."""
    store = get_store()
    count = store._collection.count()
    if count == 0:
        return []
    res = store.similarity_search_with_score(query, k=min(k, count))
    return [
        (d.page_content, d.metadata.get("source", "?"), d.metadata.get("page"), 1 - dist)
        for d, dist in res
    ]
