# Alignment steps

Run in this order, after the gold standard steps. The outputs stay in `data/alignment/` and `outputs/alignment/`.

| step | script | output |
|---|---|---|
| 12 | `12_predict_all.py` | `texts.parquet`, `rag_candidates.parquet`, `preds_rag_gemini.parquet` (all programmes and graduates), `preds_zeroshot_gemini.parquet` (programmes, robustness check) |
| 13 | `13_alignment.py` | `alignment_domain.csv`, `alignment_groups.csv`, `alignment_programme.csv` |
| 14 | `14_match_regression.py` | `match_regression.csv`, `match_by_coverage.csv` (alignment and the reported job-programme match) |

The three metrics (weighted mean gap, importance-weighted coverage, Spearman rank correlation) follow Varpina et al.
(2026, Sec. 3.6). Differences: demand is the weighted share of graduates with a skill group (no revealed comparative
advantage), supply is the share of programmes that teach it (no course credits), and coverage is averaged over the
programmes of a domain.
