"""
Gold step 9: predict the gold texts with the six configurations.

Run (after 08_gold_sample.py), on the Mac:
    python pipeline/gold/09_predict_gold.py tfidf-sbert   # 1. TF-IDF and SBERT (+ RAG candidates)
    python pipeline/gold/09_predict_gold.py qwen3         # 2. Qwen3-8B: zero-shot and RAG
    python pipeline/gold/09_predict_gold.py gemini        # 3. Gemini: zero-shot and RAG (.env: GEMINI_PAID_TIER=yes)
An interrupted LLM run continues where it stopped when the same command is run again.

Steps:
1. tfidf-sbert: add the text to each gold text; TF-IDF and SBERT top TOP_K groups; top RAG_CANDIDATES SBERT
   groups as RAG candidates.
2. qwen3 / gemini: zero-shot (all 420 groups) and RAG (the candidates), at most MAX_GROUPS groups per text.
Method code and settings: pipeline/models (config.py).

Output (confidential, stays in data/): data/gold/gold_texts_text.parquet, data/gold/rag_candidates.parquet,
data/gold/preds_<config>.parquet (tfidf, embedding, zeroshot_qwen3, rag_qwen3, zeroshot_gemini, rag_gemini);
run logs outputs/gold/llm_log_<qwen3|gemini>.csv
"""
import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from pipeline.models import llm, sbert, tfidf  # noqa: E402
from pipeline.models.config import RAG_CANDIDATES, TOP_K  # noqa: E402
from pipeline.models.texts import vector_text, with_text, zero_shot_groups  # noqa: E402

DB = PROJECT / "data" / "warehouse.duckdb"
GOLD = PROJECT / "data" / "gold"
OUT = PROJECT / "outputs" / "gold"
TEXTS = GOLD / "gold_texts_text.parquet"


def vectors():
    with duckdb.connect(str(DB), read_only=True) as con:
        groups = sbert.scored_groups(con)
        texts = with_text(con, pd.read_parquet(GOLD / "gold_texts.parquet"))
    empty = texts["text"].fillna("").str.strip() == ""
    print(f"{len(texts)} gold texts ({texts['text_type'].value_counts().to_dict()}); without text: {int(empty.sum())}")
    texts.to_parquet(TEXTS, index=False)

    tfidf.run_tfidf(texts, groups, TOP_K).to_parquet(GOLD / "preds_tfidf.parquet", index=False)
    sims = sbert.similarities(sbert.load_model(), texts, groups, vector_text)
    preds, cands = sbert.rank_outputs(texts, groups, sims, TOP_K, RAG_CANDIDATES)
    preds.to_parquet(GOLD / "preds_embedding.parquet", index=False)
    cands.to_parquet(GOLD / "rag_candidates.parquet", index=False)
    print("written: preds_tfidf, preds_embedding, rag_candidates (data/gold)")


def run_llm(tag):
    if not TEXTS.exists():
        raise SystemExit("Run the tfidf-sbert step first.")
    llm.load_env(PROJECT / ".env")
    llm.check_paid(tag)
    with duckdb.connect(str(DB), read_only=True) as con:
        groups = zero_shot_groups(con)
    llm.run(llm.make_llm(tag), tag, pd.read_parquet(TEXTS), pd.read_parquet(GOLD / "rag_candidates.parquet"),
            groups, OUT, GOLD, log_name="llm_log", resume=True)


def main():
    ap = argparse.ArgumentParser(description="Predict the gold texts. Run the three steps in this order.")
    ap.add_argument("step", choices=["tfidf-sbert", "qwen3", "gemini"],
                    help="tfidf-sbert = TF-IDF and SBERT (and the RAG candidates); "
                         "qwen3 = open model, zero-shot and RAG; gemini = closed model, zero-shot and RAG")
    args = ap.parse_args()
    if (GOLD / "annotation").exists():
        raise SystemExit("The annotation workbooks exist: rerunning would change the predictions they are based on.")
    if args.step == "tfidf-sbert":
        vectors()
    else:
        run_llm(args.step)


if __name__ == "__main__":
    main()
