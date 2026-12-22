# Gold standard steps

Run in this order, once. The outputs stay in `data/gold/` (confidential, git-ignored).

| step | script | output |
|---|---|---|
| 6 | `06_link_programmes_hbo.py` | `gold.hbo_monitor_linked` |
| 7 | `07_curricula_programmes.py` | `gold.curricula_programmes_en` (one text per programme) |
| 8 | `08_gold_sample.py` | `gold_texts.parquet`, `gold_programmes.csv`, `gold_strata.csv` (36 programmes, 64 graduates) |
| 9 | `09_predict_gold.py tfidf-sbert`, then `qwen3`, then `gemini` | `gold_texts_text.parquet`, `rag_candidates.parquet`, `preds_<config>.parquet` |
| 10 | `10_annotation_sheets.py` | `gold_groups.csv`, `annotation/annotation_<type>.xlsx` (+ `_second`) |
| 11 | `11_evaluate.py` (after annotating) | `outputs/gold/evaluation.csv`, `comparison.csv`, `error_analysis.csv`, `agreement.csv` |

Steps 9 and 10 stop once `data/gold/annotation/` holds workbooks, so the annotated matrices cannot change.

## Method code: `pipeline/models/`

| file | content |
|---|---|
| `config.py` | all method settings |
| `texts.py` | texts of the gold texts and of the 420 ESCO groups |
| `tfidf.py` | TF-IDF top-k prediction |
| `sbert.py` | SBERT prediction and RAG candidates |
| `llm.py` | Qwen3 (MLX) and Gemini: zero-shot and RAG |
