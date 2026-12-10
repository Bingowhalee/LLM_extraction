"""
TF-IDF: cosine similarity between each text and each group text; the top k groups are the prediction.
The vocabulary is fitted on the group texts and the texts being scored.
"""
import numpy as np
import pandas as pd

from .config import TFIDF
from .texts import vector_text


def run_tfidf(texts, groups, k):
    """Top k groups per text by TF-IDF cosine similarity; k is a number or a dict by text type."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(**TFIDF)
    docs = texts["text"].fillna("").map(vector_text)
    vec.fit(list(groups["text"]) + list(docs))
    sims = cosine_similarity(vec.transform(docs), vec.transform(groups["text"]))
    rows = []
    for i, (tid, ttype) in enumerate(zip(texts["text_id"], texts["text_type"])):
        for j in np.argsort(-sims[i])[:(k[ttype] if isinstance(k, dict) else k)]:
            rows.append({"text_id": tid, "l3_uri": groups["l3_uri"].iat[j], "score": float(sims[i, j])})
    return pd.DataFrame(rows)
