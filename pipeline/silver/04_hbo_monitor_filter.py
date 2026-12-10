"""
Silver step 4: hbo_monitor - valid STEM bachelor respondents, selected columns.

Run: python pipeline/silver/04_hbo_monitor_filter.py

- Filter: n_sector = 3, n_bama = 1, respons IN (1, 2, 10).
- Columns: those highlighted in docs/hbo2025_codebook_en.xlsx, minus columns empty after the filter.

Output: silver.hbo_monitor, data/silver/hbo_monitor.parquet, outputs/hbo_monitor.csv,
        docs/hbo_monitor_codebook.xlsx
"""
from pathlib import Path

import duckdb
import openpyxl
import openpyxl.styles
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
CODEBOOK = PROJECT / "docs" / "hbo2025_codebook_en.xlsx"
BRONZE = PROJECT / "data" / "bronze" / "hbo_monitor_2025.parquet"
OUT = PROJECT / "data" / "silver" / "hbo_monitor.parquet"
DB = PROJECT / "data" / "warehouse.duckdb"
CSV = PROJECT / "outputs" / "hbo_monitor.csv"
VALUE_LABELS = PROJECT / "data" / "bronze" / "hbo_value_labels.parquet"
CODEBOOK_OUT = PROJECT / "docs" / "hbo_monitor_codebook.xlsx"
YELLOW = "FFFFFF00"


def marked_columns():
    ws = openpyxl.load_workbook(CODEBOOK).active
    cols = []
    for row in ws.iter_rows(min_row=2):
        if any(c.fill.fill_type and c.fill.fgColor.rgb == YELLOW for c in row):
            cols.append(row[0].value)
    return cols


def is_empty(s):
    """Missing value: NaN, or an empty / whitespace-only string."""
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        return s.isna() | (s.astype(str).str.strip() == "")
    return s.isna()


def fmt_code(c):
    try:
        return f"{float(c):g}"
    except (TypeError, ValueError):
        return str(c)


ALL_LABELS_UP_TO = 10  # up to this many value labels: show all
EXAMPLE_LABELS = 3     # more than that: show the first few as examples


def short_labels(pairs):
    """All value labels if there are at most ALL_LABELS_UP_TO, else the first EXAMPLE_LABELS."""
    pairs = list(pairs)
    if len(pairs) <= ALL_LABELS_UP_TO:
        return "; ".join(pairs)
    return "; ".join(pairs[:EXAMPLE_LABELS]) + "; ..."


def write_codebook(out):
    """One row per kept column: labels, % missing in silver.hbo_monitor, value labels."""
    book = pd.read_excel(CODEBOOK).set_index("variable")
    vl = pd.read_parquet(VALUE_LABELS)
    vl["pair"] = vl["code"].map(fmt_code) + " = " + vl["label"].astype(str)
    values = vl.groupby("variable")["pair"].agg(short_labels)
    n_labels = vl.groupby("variable").size()
    rows = []
    for c in out.columns:
        s = out[c]
        empty = is_empty(s)
        rows.append({
            "variable": c,
            "label_en": book.at[c, "label_en"] if c in book.index else None,
            "label_nl": book.at[c, "label_nl"] if c in book.index else None,
            "pct_missing": round(100 * empty.mean(), 1),
            "n_unique": s[~empty].nunique(),
            "n_value_labels": int(n_labels.get(c, 0)),
            "value_labels": values.get(c),
        })
    explain = {
        "variable": "Variable name in the data",
        "label_en": "Question / variable label (English)",
        "label_nl": "Question / variable label (Dutch, original)",
        "pct_missing": f"% of the {len(out):,} rows that are empty",
        "n_unique": "Number of different values that actually occur in the data",
        "n_value_labels": "Number of codes the codebook defines (possible answers)",
        "value_labels": "Meaning of the codes (all if at most 10, else first 3 as examples)",
    }
    book_out = pd.DataFrame(rows)
    book_out = pd.concat([pd.DataFrame([explain]), book_out], ignore_index=True)
    book_out.to_excel(CODEBOOK_OUT, index=False)
    wb = openpyxl.load_workbook(CODEBOOK_OUT)
    ws = wb.active
    for cell in ws[2]:
        cell.font = openpyxl.styles.Font(italic=True, color="666666")
    ws.freeze_panes = "B3"
    wb.save(CODEBOOK_OUT)


def main():
    cols = marked_columns()
    d = pd.read_parquet(BRONZE)
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise SystemExit(f"columns not in data: {missing}")
    keep = (d["n_sector"] == 3) & (d["n_bama"] == 1) & d["respons"].isin([1, 2, 10])
    out = d.loc[keep, cols].reset_index(drop=True)
    empty = [c for c in out.columns if is_empty(out[c]).all()]
    out = out.drop(columns=empty)
    print(f"dropped {len(empty)} empty columns: {empty}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    out.to_csv(CSV, index=False)
    write_codebook(out)
    with duckdb.connect(str(DB)) as con:
        con.sql("CREATE SCHEMA IF NOT EXISTS silver")
        con.sql("CREATE OR REPLACE TABLE silver.hbo_monitor AS SELECT * FROM out")
    print(f"silver.hbo_monitor: {len(out):,} rows x {out.shape[1]} columns")


if __name__ == "__main__":
    main()
