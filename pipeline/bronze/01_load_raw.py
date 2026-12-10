"""
Bronze step 1: load the raw sources as-is into Parquet and DuckDB (schema "bronze").

Run:   python pipeline/bronze/01_load_raw.py
Needs: pip install pandas pyarrow pyreadstat openpyxl duckdb

- No cleaning, filtering or joining; adds _source_file and _loaded_at.
- Mixed-type text columns are stored as strings.
- Tables: HBO Monitor, curricula, CROHO, and the ESCO v1.2.1 skill-pillar files.

Output: data/bronze/<table>.parquet, data/warehouse.duckdb (bronze + _manifest)
Keep data/ out of git: it contains personal survey data.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
import pyreadstat

# ---------------------------------------------------------------------------
# Paths & settings
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[2]
RAW = PROJECT / "data" / "raw"
NICKEL_REPO = PROJECT.parent / "STEM_Curriculum_Diversification"   # Laurence's repo, next to the project

HBO_SAV = RAW / "hbomonitor" / "Sis2025hbo tot desan.sav"
CURRICULA_DIR = NICKEL_REPO / "JSON_files"
CROHO_XLSX = NICKEL_REPO / "data" / "CrohoActueel14-10-2024.xlsx"

ESCO_VERSION = "v1.2.1"
ESCO_DIR = RAW / "esco" / ESCO_VERSION
ESCO_FILES = [
    "skills_en.csv",
    "skillsHierarchy_en.csv",
    "broaderRelationsSkillPillar_en.csv",
    "languageSkillsCollection_en.csv",
    "skillGroups_en.csv",
]

BRONZE = PROJECT / "data" / "bronze"
DB_PATH = PROJECT / "data" / "warehouse.duckdb"

LOADED_AT = datetime.now(timezone.utc)
manifest = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def slug(text):
    keep = [c.lower() if c.isalnum() else "_" for c in text]
    return "_".join("".join(keep).split("_")).strip("_")


def save(df, table, source_file):
    """Add metadata, write Parquet, and remember it for the manifest."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype("string")
    df["_source_file"] = str(source_file)
    df["_loaded_at"] = LOADED_AT

    path = BRONZE / f"{table}.parquet"
    df.to_parquet(path, index=False)
    manifest.append({"table": table, "rows": len(df), "columns": df.shape[1] - 2,
                     "source_file": str(source_file), "loaded_at": LOADED_AT})
    print(f"  {table:48s} {len(df):>8,} rows  {df.shape[1] - 2:>4} cols")


def skip(name, path):
    print(f"  skipped {name}: {path} not found")


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def load_hbo():
    if not HBO_SAV.exists():
        return skip("HBO Monitor", HBO_SAV)
    df, meta = pyreadstat.read_sav(HBO_SAV)
    save(df, "hbo_monitor_2025", HBO_SAV.name)

    codebook = pd.DataFrame({"variable": meta.column_names, "label": meta.column_labels})
    save(codebook, "hbo_codebook", HBO_SAV.name)

    rows = []
    for var, labels in meta.variable_value_labels.items():
        for code, label in labels.items():
            rows.append({"variable": var, "code": str(code), "label": label})
    save(pd.DataFrame(rows), "hbo_value_labels", HBO_SAV.name)


def load_curricula():
    if not CURRICULA_DIR.exists():
        return skip("curricula", CURRICULA_DIR)
    rows = []
    for f in sorted(CURRICULA_DIR.glob("*.txt")):
        for programme in json.loads(f.read_text(encoding="utf-8")):
            programme["_file"] = f.name
            rows.append(programme)
    save(pd.DataFrame(rows), "curricula", CURRICULA_DIR)


def load_croho():
    if not CROHO_XLSX.exists():
        return skip("CROHO", CROHO_XLSX)
    save(pd.read_excel(CROHO_XLSX), "croho", CROHO_XLSX.name)


def load_esco():
    if not ESCO_DIR.exists():
        return skip(f"ESCO {ESCO_VERSION}", ESCO_DIR)
    prefix = f"esco_{slug(ESCO_VERSION)}"
    for fname in ESCO_FILES:
        f = ESCO_DIR / fname
        if not f.exists():
            skip(fname, f)
            continue
        df = pd.read_csv(f, dtype=str)
        save(df, f"{prefix}_{slug(f.stem)}", f"{ESCO_VERSION}/{f.name}")


# ---------------------------------------------------------------------------
# DuckDB
# ---------------------------------------------------------------------------
def build_duckdb():
    con = duckdb.connect(str(DB_PATH))
    # Rebuild bronze schema cleanly so stale unused tables are dropped (silver/gold untouched)
    con.execute("DROP SCHEMA IF EXISTS bronze CASCADE")
    con.execute("CREATE SCHEMA bronze")
    for item in manifest:
        table = item["table"]
        path = BRONZE / f"{table}.parquet"
        con.execute(f"CREATE OR REPLACE TABLE bronze.{table} AS SELECT * FROM read_parquet('{path}')")

    man = pd.DataFrame(manifest)
    con.register("man", man)
    con.execute("CREATE OR REPLACE TABLE bronze._manifest AS SELECT * FROM man")
    con.close()


def main():
    BRONZE.mkdir(parents=True, exist_ok=True)
    print("Loading core sources into", BRONZE)
    load_hbo()
    load_curricula()
    load_croho()
    load_esco()

    if not manifest:
        print("\nNothing loaded: check the paths at the top of this script.")
        print("Project folder:", PROJECT)
        return
    build_duckdb()
    print(f"\n{len(manifest)} tables written to {DB_PATH} (schema: bronze)")


if __name__ == "__main__":
    main()
