"""
Step 12: predict the skill groups of all programmes and graduates with Gemini RAG, the best configuration on the
gold standard, and of the programmes also with Gemini zero-shot (robustness check).

Run: python pipeline/alignment/12_predict_all.py   (after step 11; needs .env; can be resumed)

Population: as in step 8. Settings: pipeline/models/config.py.

Output (data/alignment/): texts.parquet, rag_candidates.parquet, preds_rag_gemini.parquet,
preds_zeroshot_gemini.parquet; outputs/alignment/llm_log_gemini.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import duckdb
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from pipeline.models import llm, sbert  # noqa: E402
from pipeline.models.config import RAG_CANDIDATES, TOP_K  # noqa: E402
from pipeline.models.texts import vector_text, with_text, zero_shot_groups  # noqa: E402

frames = import_module("pipeline.gold.08_gold_sample")
DB = PROJECT / "data" / "warehouse.duckdb"
DATA = PROJECT / "data" / "alignment"
OUT = PROJECT / "outputs" / "alignment"


def all_texts(con):
    texts = pd.concat([frames.course_frame(con).assign(text_type="course"),
                       frames.hwkz_frame(con).assign(text_type="hwkz")], ignore_index=True)
    texts = with_text(con, texts)
    assert texts["text_id"].is_unique and not (texts["text"].fillna("").str.strip() == "").any()
    return texts


def rag_candidates(con, texts):
    path = DATA / "rag_candidates.parquet"
    if path.exists():
        cands = pd.read_parquet(path)
        if set(cands["text_id"]) == set(texts["text_id"]):
            return cands
    groups = sbert.scored_groups(con)
    sims = sbert.similarities(sbert.load_model(), texts, groups, vector_text)
    _, cands = sbert.rank_outputs(texts, groups, sims, TOP_K, RAG_CANDIDATES)
    cands.to_parquet(path, index=False)
    return cands


def main():
    llm.load_env(PROJECT / ".env")
    llm.check_paid("gemini")
    DATA.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB), read_only=True) as con:
        texts = all_texts(con)
        texts.to_parquet(DATA / "texts.parquet", index=False)
        print(f"texts: {texts['text_type'].value_counts().to_dict()}")
        cands = rag_candidates(con, texts)
        groups = zero_shot_groups(con)
    model = llm.make_llm("gemini")
    programmes = texts[texts["text_type"] == "course"]
    for approach, part in [("rag", texts), ("zeroshot", programmes)]:
        print(f"\n{approach}: {len(part)} texts")
        llm.run(model, "gemini", part, cands, groups, OUT, DATA, approaches=(approach,), resume=True, save_every=25)


if __name__ == "__main__":
    main()
