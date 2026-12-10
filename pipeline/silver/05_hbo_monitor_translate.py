"""
Silver step 5: hbo_monitor_en - translate the open-text columns of silver.hbo_monitor.

Same model, prompt, language check and cache as step 3 (translation.py). Each answer is one unit (no splitting).

Run (after 04_hbo_monitor_filter.py):
    python pipeline/silver/05_hbo_monitor_translate.py --dry-run
    python pipeline/silver/05_hbo_monitor_translate.py              # resumable

- Translated: TEXT_COLUMNS (hwkz first). Not translated: hnmbdr (company names), brinnr (code).

Output: silver.hbo_monitor_en (all columns + <col>_en, mt_model, mt_revision),
        data/silver/hbo_monitor_en.parquet, outputs/hbo_monitor_en.csv
"""
import argparse
import time

import duckdb
import pandas as pd

import translation as _mt   # model, prompt, language check, cache

CACHE_PATH, DB_PATH, EN_CONFIDENCE, MODEL_NAME, MODEL_PATH = (
    _mt.CACHE_PATH, _mt.DB_PATH, _mt.EN_CONFIDENCE, _mt.MODEL_NAME, _mt.MODEL_PATH)
PROJECT, SAVE_EVERY, SILVER = _mt.PROJECT, _mt.SAVE_EVERY, _mt.SILVER
english_confidence, has_dutch_part, load_cache = _mt.english_confidence, _mt.has_dutch_part, _mt.load_cache
load_model, mt_input, save_cache, translate_one = _mt.load_model, _mt.mt_input, _mt.save_cache, _mt.translate_one

TEXT_COLUMNS = [
    "hwkz",            # main tasks in current job (demand side)
    "hprod", "i_hber", "i_hbra",
    "hwkzbi", "hwkzbu", "vgio", "i_hberbi", "i_hbrabi", "i_hberbu", "i_hbrabu",
    "woovb1",          # how the programme could be improved
    "oplnaam", "pOpleiding", "go2", "go2_precodeAN", "labcrohocode",
]
CSV = PROJECT / "outputs" / "hbo_monitor_en.csv"


def clean(v):
    """None for missing / empty answers, else the stripped text."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    v = str(v).strip()
    return v or None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="count texts, do not load the model")
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    args = parser.parse_args()

    con = duckdb.connect(str(DB_PATH), read_only=args.dry_run)
    hbo = con.execute("SELECT * FROM silver.hbo_monitor").df()
    cols = [c for c in TEXT_COLUMNS if c in hbo.columns]
    print(f"{len(hbo):,} respondents, {len(cols)} text columns")

    # 1. Unique texts, in column order (so hwkz is translated first), with language check
    seen, order = set(), []
    for c in cols:
        for v in hbo[c].map(clean).dropna():
            if v not in seen:
                seen.add(v)
                order.append(v)
    unique = pd.DataFrame({"text_nl": order})
    unique["lang_conf_en"] = unique["text_nl"].map(english_confidence).round(3)
    is_english = (unique["lang_conf_en"] >= EN_CONFIDENCE) & ~unique["text_nl"].map(has_dutch_part)
    unique["lang"] = is_english.map({True: "en", False: "nl"})
    unique["mt_input"] = unique["text_nl"].map(mt_input)
    for c in cols:
        n = hbo[c].map(clean).notna().sum()
        print(f"  {c:14s} {n:5,} answers")

    if args.dry_run:
        cache = load_cache()
        done = set(cache.loc[cache["mt_model"] == MODEL_NAME, "mt_input"])
        nl = unique.loc[unique["lang"] == "nl", "mt_input"].drop_duplicates()
        print(f"\n  {len(unique):,} unique texts, {int(is_english.sum()):,} already English, "
              f"{int((~nl.isin(done)).sum()):,} to translate (dry run: model not loaded)")
        return

    # 2. Translate what is not cached yet (same cache as the course sentences)
    model, tokenizer, revision = load_model(args.model_path)
    cache = load_cache()
    done = set(cache.loc[(cache["mt_model"] == MODEL_NAME) & (cache["mt_revision"] == revision), "mt_input"])
    to_do = [t for t in unique.loc[unique["lang"] == "nl", "mt_input"].drop_duplicates() if t not in done]
    print(f"  {len(unique):,} unique texts, {int(is_english.sum()):,} already English, "
          f"{len(to_do):,} to translate ({len(done):,} in cache)")
    rows, start = [], time.time()
    for i, t in enumerate(to_do, 1):
        out, trunc = translate_one(t, model, tokenizer)
        rows.append([MODEL_NAME, revision, t, out, trunc])
        if i % SAVE_EVERY == 0 or i == len(to_do):
            cache = save_cache(cache, rows)
            rows = []
            rate = i / (time.time() - start)
            print(f"  {i:,}/{len(to_do):,} texts  ({rate:.2f}/s, ~{(len(to_do) - i) / rate / 60:.0f} min left)")

    # 3. Join back: one <col>_en per text column
    tower = cache[(cache["mt_model"] == MODEL_NAME) & (cache["mt_revision"] == revision)]
    unique = unique.merge(tower[["mt_input", "text_en"]].drop_duplicates("mt_input"), on="mt_input", how="left")
    english = unique["lang"] == "en"
    unique.loc[english, "text_en"] = unique.loc[english, "text_nl"]
    to_en = dict(zip(unique["text_nl"], unique["text_en"]))
    to_lang = dict(zip(unique["text_nl"], unique["lang"]))
    out = hbo.copy()
    for c in cols:
        v = out[c].map(clean)
        out[f"{c}_en"] = v.map(to_en)
        missing = v.notna() & out[f"{c}_en"].isna()
        assert not missing.any(), f"{c}: {int(missing.sum())} answers without translation"
    out["mt_model"] = MODEL_NAME
    out["mt_revision"] = revision

    # 4. Save
    path = SILVER / "hbo_monitor_en.parquet"
    out.to_parquet(path, index=False)
    out.to_csv(CSV, index=False)
    con.register("tmp", out)
    con.execute("CREATE OR REPLACE TABLE silver.hbo_monitor_en AS SELECT * FROM tmp")
    con.close()
    print(f"\n  silver.hbo_monitor_en: {len(out):,} rows x {out.shape[1]} columns -> {path}")
    for c in cols:
        lang = hbo[c].map(clean).dropna().map(to_lang).value_counts()
        print(f"  {c:14s} translated {lang.get('nl', 0):5,}  copied as English {lang.get('en', 0):5,}")


if __name__ == "__main__":
    main()
