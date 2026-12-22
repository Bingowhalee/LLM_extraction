"""
Step 9: predict the skill groups of the gold texts with the six configurations.

Run, in this order (after step 8):
    python pipeline/gold/09_predict_gold.py tfidf-sbert   # TF-IDF, SBERT and the RAG candidates
    python pipeline/gold/09_predict_gold.py qwen3         # zero-shot and RAG, open model
    python pipeline/gold/09_predict_gold.py gemini        # zero-shot and RAG, closed model (needs .env)
    --course-only redoes the programmes and keeps the graduates

LLM runs can be resumed. Stops if annotation workbooks exist. Settings: pipeline/models/config.py.

Output (data/gold/): gold_texts_text.parquet, rag_candidates.parquet, preds_<configuration>.parquet;
outputs/gold/llm_log_<model>.csv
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


def replace_rows(path, new_df, drop_ids):
    """Replace rows for `drop_ids` in an existing Parquet file while keeping all other rows intact."""
    if not path.exists():
        new_df.to_parquet(path, index=False)
        return
    old = pd.read_parquet(path)
    kept = old[~old["text_id"].isin(drop_ids)]
    parts = [x for x in (kept, new_df) if len(x)]
    out = pd.concat(parts, ignore_index=True) if parts else new_df
    out.to_parquet(path, index=False)


def clear_llm_rows(drop_ids):
    """Remove stale LLM log and prediction rows for `drop_ids` so resumed LLM runs re-score them."""
    for tag in ("qwen3", "gemini"):
        log_path = OUT / f"llm_log_{tag}.csv"
        if log_path.exists():
            old = pd.read_csv(log_path)
            n_drop = int(old["text_id"].isin(drop_ids).sum())
            if n_drop:
                old[~old["text_id"].isin(drop_ids)].to_csv(log_path, index=False)
                print(f"  cleared {n_drop} stale course rows from {log_path.name}")
        for method in (f"zeroshot_{tag}", f"rag_{tag}"):
            p = GOLD / f"preds_{method}.parquet"
            if p.exists():
                old = pd.read_parquet(p)
                if old["text_id"].isin(drop_ids).any():
                    old[~old["text_id"].isin(drop_ids)].to_parquet(p, index=False)


def vectors(course_only=False):
    gold_texts = pd.read_parquet(GOLD / "gold_texts.parquet")
    if course_only:
        gold_texts = gold_texts[gold_texts["text_type"] == "course"].copy()
    with duckdb.connect(str(DB), read_only=True) as con:
        groups = sbert.scored_groups(con)
        texts = with_text(con, gold_texts)
    empty = texts["text"].fillna("").str.strip() == ""
    print(f"{len(texts)} gold texts ({texts['text_type'].value_counts().to_dict()}); without text: {int(empty.sum())}")
    assert not empty.any(), "some gold texts have empty text"
    course_mask = texts["text_type"] == "course"
    texts.loc[course_mask, "n_words"] = texts.loc[course_mask, "text"].str.split().str.len()

    tfidf_preds = tfidf.run_tfidf(texts, groups, TOP_K)
    sims = sbert.similarities(sbert.load_model(), texts, groups, vector_text)
    sbert_preds, cands = sbert.rank_outputs(texts, groups, sims, TOP_K, RAG_CANDIDATES)

    if course_only:
        course_ids = set(texts["text_id"])
        replace_rows(TEXTS, texts, course_ids)
        replace_rows(GOLD / "preds_tfidf.parquet", tfidf_preds, course_ids)
        replace_rows(GOLD / "preds_embedding.parquet", sbert_preds, course_ids)
        replace_rows(GOLD / "rag_candidates.parquet", cands, course_ids)
        clear_llm_rows(course_ids)
        print("updated course rows only: gold_texts_text, preds_tfidf, preds_embedding, rag_candidates (hwkz untouched)")
    else:
        texts.to_parquet(TEXTS, index=False)
        tfidf_preds.to_parquet(GOLD / "preds_tfidf.parquet", index=False)
        sbert_preds.to_parquet(GOLD / "preds_embedding.parquet", index=False)
        cands.to_parquet(GOLD / "rag_candidates.parquet", index=False)
        print("written: preds_tfidf, preds_embedding, rag_candidates (data/gold)")


def run_llm(tag, course_only=False):
    if not TEXTS.exists():
        raise SystemExit("Run the tfidf-sbert step first.")
    llm.load_env(PROJECT / ".env")
    llm.check_paid(tag)
    with duckdb.connect(str(DB), read_only=True) as con:
        groups = zero_shot_groups(con)
    texts = pd.read_parquet(TEXTS)
    if course_only:
        texts = texts[texts["text_type"] == "course"].copy()
    llm.run(llm.make_llm(tag), tag, texts, pd.read_parquet(GOLD / "rag_candidates.parquet"),
            groups, OUT, GOLD, log_name="llm_log", resume=True)


def main():
    ap = argparse.ArgumentParser(description="Predict the gold texts. Run the three steps in this order.")
    ap.add_argument("step", choices=["tfidf-sbert", "qwen3", "gemini"],
                    help="tfidf-sbert = TF-IDF and SBERT (and the RAG candidates); "
                         "qwen3 = open model, zero-shot and RAG; gemini = closed model, zero-shot and RAG")
    ap.add_argument("--course-only", action="store_true",
                    help="rerun only programme texts; keep all graduate (hwkz) outputs untouched")
    args = ap.parse_args()
    ann = GOLD / "annotation"
    if args.course_only:
        if ann.exists() and any(ann.glob("annotation_course*.xlsx")):
            raise SystemExit("Course annotation workbooks exist: archive or move annotation_course*.xlsx before rerunning.")
    elif ann.exists() and any(ann.glob("*.xlsx")):
        raise SystemExit("The annotation workbooks exist: rerunning would change the predictions they are based on.")
    if args.step == "tfidf-sbert":
        vectors(course_only=args.course_only)
    else:
        run_llm(args.step, course_only=args.course_only)


if __name__ == "__main__":
    main()
