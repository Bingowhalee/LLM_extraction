"""
Silver step 3: curricula_fields_en - translate each text field to English as a whole, so the
model sees the full field. Model, prompt, language check and cache: translation.py.

Run (after 02_curricula_fields.py):
    python pipeline/silver/03_curricula_translate.py --dry-run   # count only
    python pipeline/silver/03_curricula_translate.py --limit 20  # try-out
    python pipeline/silver/03_curricula_translate.py             # all (resumable)

- Website button text is removed first. MAX_NEW_TOKENS = 2048 for long fields.
- If more than LOOP_SHARE of the output sentences are repeats, or the output is truncated, the
  field is split into sentences (at . ! ?) and translated sentence by sentence instead
  (fallback_sentences = True).

Output: silver.curricula_fields_en, data/silver/curricula_fields_en.parquet, outputs/curricula_fields_en.csv
"""
import argparse
import re
import time
from pathlib import Path

import duckdb

import translation as mt   # model, prompt, language check, cache

PROJECT = Path(__file__).resolve().parents[2]
SILVER = PROJECT / "data" / "silver"
CSV = PROJECT / "outputs" / "curricula_fields_en.csv"
MAX_NEW_TOKENS = 2048
SENTENCE_MAX_NEW_TOKENS = mt.MAX_NEW_TOKENS   # fallback: one sentence per prompt
UI_TEXT = re.compile(r"Verbergen|Lees meer|Toon meer")   # website button text
LOOP_SHARE = 0.5          # share of repeated sentences above which an output counts as a loop


def clean(text):
    return re.sub(r"\s+", " ", UI_TEXT.sub(" ", text)).strip()


def repeated_share(text):
    """Share of sentences in a text that repeat an earlier sentence (0 = no repeats)."""
    sents = split_sentences(text)
    return 1 - len(set(sents)) / len(sents) if len(sents) > 2 else 0.0


def split_sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]


def translate_by_sentence(text, model, tokenizer, revision):
    """Fallback for one field: translate each sentence separately (English sentences are copied)."""
    cache = mt.load_cache()
    cache = cache[(cache["mt_model"] == mt.MODEL_NAME) & (cache["mt_revision"] == revision)]
    known = dict(zip(cache["mt_input"], cache["text_en"]))
    out, new_rows = [], []
    for sent in split_sentences(text):
        if mt.english_confidence(sent) >= mt.EN_CONFIDENCE and not mt.has_dutch_part(sent):
            out.append(sent)
            continue
        key = mt.mt_input(sent)
        if key not in known:
            known[key], trunc = mt.translate_one(key, model, tokenizer)
            new_rows.append([mt.MODEL_NAME, revision, key, known[key], trunc])
        out.append(known[key])
    if new_rows:
        mt.save_cache(mt.load_cache(), new_rows)
    return " ".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N fields (try-out)")
    parser.add_argument("--dry-run", action="store_true", help="count fields, do not load the model")
    args = parser.parse_args()

    # The database is opened only briefly (read now, write at the end), so other steps can use
    # it while this long translation runs.
    with duckdb.connect(str(mt.DB_PATH), read_only=True) as con:
        f = con.execute("SELECT programme_id, hogeschool, name, field, field_order, field_role, text "
                        "FROM silver.curricula_fields WHERE dup_of IS NULL "
                        "ORDER BY programme_id, field_order").df()
    if args.limit:
        f = f.head(args.limit)
    f["text_nl"] = f["text"].map(clean)
    f = f[f["text_nl"] != ""].drop(columns=["text"]).reset_index(drop=True)
    f["n_words_nl"] = f["text_nl"].str.split().str.len()

    # 1. Language check and model input
    f["lang_conf_en"] = f["text_nl"].map(mt.english_confidence).round(3)
    is_english = (f["lang_conf_en"] >= mt.EN_CONFIDENCE) & ~f["text_nl"].map(mt.has_dutch_part)
    f["lang"] = is_english.map({True: "en", False: "nl"})
    f["mt_input"] = f["text_nl"].map(mt.mt_input)
    print(f"{len(f):,} fields, {int(is_english.sum()):,} already English, "
          f"median {int(f['n_words_nl'].median())} words, longest {int(f['n_words_nl'].max())}")
    if args.dry_run:
        return

    # 2. Translate what is not cached yet (whole field per prompt)
    mt.MAX_NEW_TOKENS = MAX_NEW_TOKENS              # translate_one reads this setting
    model, tokenizer, revision = mt.load_model(mt.MODEL_PATH)
    cache = mt.load_cache()
    done = set(cache.loc[(cache["mt_model"] == mt.MODEL_NAME) & (cache["mt_revision"] == revision), "mt_input"])
    to_do = [t for t in f.loc[f["lang"] == "nl", "mt_input"].drop_duplicates() if t not in done]
    print(f"  {len(to_do):,} fields to translate ({len(f) - len(to_do):,} cached or English)")
    rows, start = [], time.time()
    for i, t in enumerate(to_do, 1):
        out, trunc = mt.translate_one(t, model, tokenizer)
        rows.append([mt.MODEL_NAME, revision, t, out, trunc])
        if i % 10 == 0 or i == len(to_do):
            cache = mt.save_cache(cache, rows)
            rows = []
            rate = i / (time.time() - start)
            print(f"  {i:,}/{len(to_do):,} fields  ({rate * 60:.1f}/min, ~{(len(to_do) - i) / rate / 60:.0f} min left)")

    # 3. Join back
    tower = cache[(cache["mt_model"] == mt.MODEL_NAME) & (cache["mt_revision"] == revision)]
    f = f.merge(tower[["mt_input", "text_en", "truncated"]].drop_duplicates("mt_input"), on="mt_input", how="left")
    english = f["lang"] == "en"
    f.loc[english, "text_en"] = f.loc[english, "text_nl"]
    f.loc[english, "truncated"] = False
    f["translated"] = ~english
    f["truncated"] = f["truncated"].astype(bool)

    # 4. Repetition check: loops / truncated outputs are translated again sentence by sentence
    loop = (f["text_en"].map(repeated_share) > LOOP_SHARE) | f["truncated"]
    f["fallback_sentences"] = loop
    if loop.any():
        mt.MAX_NEW_TOKENS = SENTENCE_MAX_NEW_TOKENS
        f.loc[loop, "text_en"] = [translate_by_sentence(t, model, tokenizer, revision)
                                  for t in f.loc[loop, "text_nl"]]
        f.loc[loop, "truncated"] = False
        print(f"  repetition loop or truncated: {int(loop.sum())} field(s) translated sentence by sentence")
    f["mt_model"] = mt.MODEL_NAME
    f["mt_revision"] = revision
    assert f["text_en"].notna().all(), "some fields have no translation"
    f = f.drop(columns=["field_order"])

    # 5. Save
    path = SILVER / "curricula_fields_en.parquet"
    f.to_parquet(path, index=False)
    f.to_csv(CSV, index=False)
    with duckdb.connect(str(mt.DB_PATH)) as con:
        con.register("tmp", f)
        con.execute("CREATE OR REPLACE TABLE silver.curricula_fields_en AS SELECT * FROM tmp")
    ratio = (f["text_en"].str.split().str.len() / f["n_words_nl"])
    print(f"\n  silver.curricula_fields_en: {len(f):,} rows -> {path}")
    print(f"  translated {int(f['translated'].sum()):,}, copied as English {int(english.sum()):,}, "
          f"truncated {int(f['truncated'].sum())}, words en/nl median {ratio.median():.2f}")


if __name__ == "__main__":
    main()
