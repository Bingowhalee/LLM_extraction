"""
TF-IDF: the k groups with the highest cosine similarity to the text. Fitted on the 420 group texts.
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
    vec.fit(groups["text"])
    sims = cosine_similarity(vec.transform(docs), vec.transform(groups["text"]))
    uri_rank = groups["l3_uri"].rank(method="first").to_numpy()   # tie-break: group URI
    rows = []
    for i, (tid, ttype) in enumerate(zip(texts["text_id"], texts["text_type"])):
        for j in np.lexsort((uri_rank, -sims[i]))[:(k[ttype] if isinstance(k, dict) else k)]:
            rows.append({"text_id": tid, "l3_uri": groups["l3_uri"].iat[j], "score": float(sims[i, j])})
    return pd.DataFrame(rows)
