"""
Gold step 7: one curriculum text per programme (its taught fields joined).

Run (after pipeline/silver/03_curricula_translate.py):
    python pipeline/gold/07_curricula_programmes.py

Steps:
1. Keep the taught fields (field_role = 'taught'); description and future_jobs are not used.
2. Join them in the order of TAUGHT_ORDER, separated by a blank line, without field labels.
3. Programmes without a taught field are left out.

Output: gold.curricula_programmes_en, data/gold/curricula_programmes_en.parquet
"""
from pathlib import Path

import duckdb

PROJECT = Path(__file__).resolve().parents[2]
DB = PROJECT / "data" / "warehouse.duckdb"
GOLD = PROJECT / "data" / "gold"
TAUGHT_ORDER = ["content_general", "content_year1", "content_year2", "content_year3", "content_year4",
                "content_stage", "acquired_skills"]


def main():
    with duckdb.connect(str(DB)) as con:
        f = con.execute("SELECT programme_id, hogeschool, name, field, text_en "
                        "FROM silver.curricula_fields_en WHERE field_role = 'taught'").df()
        all_ids = set(con.execute("SELECT DISTINCT programme_id FROM silver.curricula_fields").df()["programme_id"])

        unknown = set(f["field"]) - set(TAUGHT_ORDER)
        assert not unknown, f"taught fields without a place in TAUGHT_ORDER: {unknown}"
        f["order"] = f["field"].map(TAUGHT_ORDER.index)
        f = f.sort_values(["programme_id", "order"])
        p = (f.groupby(["programme_id", "hogeschool", "name"], as_index=False, dropna=False)
              .agg(fields=("field", ",".join), text_en=("text_en", "\n\n".join)))
        assert p["programme_id"].is_unique, "one row per programme expected"
        p["n_fields"] = p["fields"].str.count(",") + 1
        p["has_acquired_skills"] = p["fields"].str.contains("acquired_skills")
        p["n_words"] = p["text_en"].str.split().str.len()

        GOLD.mkdir(parents=True, exist_ok=True)
        p.to_parquet(GOLD / "curricula_programmes_en.parquet", index=False)
        con.register("tmp", p)
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")
        con.execute("CREATE OR REPLACE TABLE gold.curricula_programmes_en AS SELECT * FROM tmp")

    missing = sorted(all_ids - set(p["programme_id"]))
    print(f"gold.curricula_programmes_en: {len(p)} programmes, median {int(p['n_words'].median())} words "
          f"(min {p['n_words'].min()}, max {p['n_words'].max()}), {int(p['has_acquired_skills'].sum())} with acquired_skills")
    print(f"left out (no taught field): {len(missing)} {missing}")


if __name__ == "__main__":
    main()
