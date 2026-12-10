"""
SBERT (all-mpnet-base-v2): texts split into chunks; a group's score is its highest cosine similarity over the
chunks (max-pooling); one embedding per group text (name + description). Gives the prediction (top k) and the
RAG candidates (top RAG_K, group names only).
"""
import re
import time

import numpy as np
import pandas as pd

from .config import CHUNK_WORDS, SBERT_MODEL
from .texts import group_texts


def scored_groups(con):
    """Group texts (as for TF-IDF) with the group name shown to the LLM for RAG."""
    return group_texts(con).merge(
        con.execute("SELECT l3_uri, l3_category FROM silver.esco_l3_active").df(), on="l3_uri")


def load_model():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(SBERT_MODEL)
    print(f"{SBERT_MODEL}: max_seq_length {model.max_seq_length}")
    return model


def chunks(text):
    """Split at blank lines (fields), then long parts at sentence ends into <= CHUNK_WORDS words."""
    out = []
    for part in str(text).split("\n\n"):
        current = []
        for sent in re.split(r"(?<=[.!?])\s+", part.strip()):
            if current and len(" ".join(current + [sent]).split()) > CHUNK_WORDS:
                out.append(" ".join(current))
                current = []
            current.append(sent)
        if current:
            out.append(" ".join(current))
    return [c for c in out if c.strip()] or [""]


def similarities(model, texts, groups, vector_text):
    """Texts x groups cosine similarity: chunks, then the highest similarity over the chunks (max-pooling)."""
    t0 = time.time()
    g_emb = model.encode(groups["text"].tolist(), batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    t1 = time.time()
    pieces = [(i, c) for i, t in enumerate(texts["text"].fillna("").map(vector_text)) for c in chunks(t)]
    c_emb = model.encode([c for _, c in pieces], batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    t2 = time.time()
    owner = np.array([i for i, _ in pieces])
    chunk_sims = c_emb @ g_emb.T                             # chunks x 420 groups
    print(f"{len(groups)} groups encoded in {t1 - t0:.0f} s; {len(texts)} texts ({len(pieces)} chunks) in {t2 - t1:.0f} s")
    return np.vstack([chunk_sims[owner == i].max(axis=0) for i in range(len(texts))])   # max-pooling


def rank_outputs(texts, groups, sims, top_k, rag_k):
    """Predictions (top_k groups, a dict by text type) and RAG candidates (rag_k groups) per text."""
    preds, cands = [], []
    for i, (tid, ttype) in enumerate(zip(texts["text_id"], texts["text_type"])):
        order = np.argsort(-sims[i])
        for j in order[:top_k[ttype]]:
            preds.append({"text_id": tid, "l3_uri": groups["l3_uri"].iat[j], "score": float(sims[i, j])})
        for rank, j in enumerate(order[:rag_k], start=1):
            cands.append({"text_id": tid, "rank": rank, "l3_uri": groups["l3_uri"].iat[j],
                          "l3_category": groups["l3_category"].iat[j], "score": float(sims[i, j])})
    return pd.DataFrame(preds), pd.DataFrame(cands)
