"""
Silver step 2: curricula_fields - one row per programme x text field.

Run (after pipeline/bronze/01_load_raw.py):
    python pipeline/silver/02_curricula_fields.py

- Bachelor programmes only; text fields in FIELDS, each with a field_role; empty fields dropped.
- Light normalisation only (Unicode NFC, invisible characters, whitespace).
- dup_of: name of an earlier field of the same programme with exactly the same text.

Output: silver.curricula_fields, data/silver/curricula_fields.parquet
"""

import re
import unicodedata
from pathlib import Path

import duckdb
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[2]
SILVER = PROJECT / "data" / "silver"
DB_PATH = PROJECT / "data" / "warehouse.duckdb"

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
KEEP_TYPES = ["B"]   # B = bachelor (AD and M are out of scope)

# Text fields to keep, in reading order, with their role:
#   taught       = what the programme teaches (main corpus)
#   marketing    = programme introduction, mostly promotional (comparison only)
#   outcome_jobs = jobs after graduation (kept apart, not "taught")
FIELDS = {
    "study_programme_description":     "marketing",
    "study_programme_content_general": "taught",
    "study_programme_content_year1":   "taught",
    "study_programme_content_year2":   "taught",
    "study_programme_content_year3":   "taught",
    "study_programme_content_year4":   "taught",
    "study_programme_content_stage":   "taught",
    "study_programme_acquired_skills": "taught",
    "study_programme_future_jobs":     "outcome_jobs",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def slug(text):
    keep = [c.lower() if c.isalnum() else "_" for c in str(text)]
    return "_".join("".join(keep).split("_")).strip("_")


INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")   # zero-width chars, soft hyphen


def normalise(text):
    """Unicode NFC, drop invisible characters, non-breaking space -> space, collapse whitespace."""
    if text is None or pd.isna(text):
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = INVISIBLE.sub("", text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def load_programmes(con):
    """Bachelor programmes from bronze, with a stable programme_id."""
    df = con.execute("SELECT * FROM bronze.curricula").df()
    df = df[df["study_programme_type"].isin(KEEP_TYPES)].copy()

    # Fields that never occur in the JSON files are simply missing columns
    for field in FIELDS:
        if field not in df.columns:
            df[field] = None

    # programme_id = school file + programme name + study mode, e.g. saxion__technische_natuurkunde__voltijd
    df["programme_id"] = (
        df["_file"].str.replace("_study_programmes.txt", "", regex=False).map(slug)
        + "__" + df["study_programme_name"].map(slug)
        + "__" + df["study_programme_length_type"].map(slug)
    )
    dupes = df["programme_id"][df["programme_id"].duplicated()]
    assert dupes.empty, f"programme_id is not unique: {sorted(set(dupes))}"
    return df


def to_long(df):
    """One row per programme x non-empty field."""
    rows = []
    for _, p in df.iterrows():
        seen = {}   # normalised text -> first field that had it
        for order, (field, role) in enumerate(FIELDS.items(), start=1):
            text = normalise(p[field])
            if not text:
                continue
            short = field.replace("study_programme_", "")
            rows.append({
                "programme_id": p["programme_id"],
                "hogeschool":   p["hogeschool"],
                "name":         p["study_programme_name"],
                "field":        short,
                "field_order":  order,
                "field_role":   role,
                "n_chars":      len(text),
                "dup_of":       seen.get(text),
                "text":         text,
            })
            seen.setdefault(text, short)
    return pd.DataFrame(rows)


def save(con, df, table):
    SILVER.mkdir(parents=True, exist_ok=True)
    path = SILVER / f"{table}.parquet"
    df.to_parquet(path, index=False)
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    con.register("tmp", df)
    con.execute(f"CREATE OR REPLACE TABLE silver.{table} AS SELECT * FROM tmp")
    con.unregister("tmp")
    print(f"  silver.{table}: {len(df):,} rows -> {path}")


def main():
    con = duckdb.connect(str(DB_PATH))
    programmes = load_programmes(con)
    fields = to_long(programmes)
    save(con, fields, "curricula_fields")
    con.close()

    # Short report
    print(f"\n{programmes['programme_id'].nunique()} programmes, {len(fields)} programme x field rows")
    print(fields.groupby(["field_order", "field", "field_role"]).size().rename("rows").to_string())
    dup = fields[fields["dup_of"].notna()]
    print(f"\nFields identical to an earlier field of the same programme: {len(dup)}")
    if len(dup):
        print(dup.groupby(["field", "dup_of"]).size().rename("rows").to_string())


if __name__ == "__main__":
    main()
