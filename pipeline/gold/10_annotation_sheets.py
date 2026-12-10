"""
Gold step 10: draw the skill groups to annotate and write the annotation workbooks (blind to the methods).

Run (after 09_predict_gold.py):
    python pipeline/gold/10_annotation_sheets.py

Steps (per text type, one matrix each):
1. Strata from the predictions on that text type (Marconi et al. 2025, Sec. 4.2): S1 = union of each
   configuration's TOP_N most often predicted groups; S2a = other groups predicted by one configuration;
   S2b = by two or more; S3 = by none.
2. S1 complete; PER_STRATUM groups drawn at random from S2a, S2b and S3 (10 each). Weight = N / n (S1: 1).
3. Workbook: rows = gold texts, columns = the drawn groups, both in a random order (the same group order for
   every text). No predictions, strata or weights are shown.
   Programmes: one sheet per programme, groups on the left, all curriculum fields with their names on the right
   (taught fields in black, description and future_jobs in grey). Graduates: one sheet, a row per text.
   Cells accept 1 only; a done mark (x) per text; a note column. Sheet "groups": name, Level 1, ESCO
   description, example skills.
4. Second annotator: a random subset of SECOND texts in a separate workbook with the same layout.
Seed 809. Stops if workbooks exist (annotation may have started).

Output (confidential, stays in data/): data/gold/gold_groups.csv (text_type, l3_uri, l3_category, level_1,
stratum, N, n, weight); data/gold/annotation/annotation_<type>.xlsx and annotation_<type>_second.xlsx
(type: course, hwkz)
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from pipeline.models.config import SEED  # noqa: E402

DB = PROJECT / "data" / "warehouse.duckdb"
GOLD = PROJECT / "data" / "gold"
ANN = GOLD / "annotation"
TOP_N = 5                 # most frequently predicted groups per configuration (S1)
PER_STRATUM = {"S2a": 10, "S2b": 10, "S3": 10}   # groups drawn per stratum
CONFIGS = ["tfidf", "embedding", "zeroshot_qwen3", "rag_qwen3", "zeroshot_gemini", "rag_gemini"]
SECOND = {"course": 5, "hwkz": 20}   # texts annotated independently by a supervisor (agreement)
WRAP = Alignment(wrap_text=True, vertical="top")
BOLD = Font(bold=True)
HEAD = PatternFill("solid", fgColor="DDEBF7")
GREY = Font(color="808080", italic=True)
FIELD_ORDER = ["description", "content_general", "content_year1", "content_year2", "content_year3",
               "content_year4", "content_stage", "acquired_skills", "future_jobs"]
CONTEXT = {"description": "context only: programme description, not read by the methods",
           "future_jobs": "context only: future jobs, not read by the methods"}


def load_predictions(pred_dir, configs, texts):
    """All configurations' predictions on the given texts; stops if a configuration is missing."""
    missing = [c for c in configs if not (pred_dir / f"preds_{c}.parquet").exists()]
    if missing:
        raise SystemExit(f"missing predictions: {missing}")
    preds = pd.concat([pd.read_parquet(pred_dir / f"preds_{c}.parquet").assign(method=c) for c in configs])
    preds = preds.merge(texts[["text_id", "text_type"]], on="text_id")        # gold texts only
    for c in configs:
        n = preds.loc[preds["method"] == c, "text_id"].nunique()
        print(f"  {c:<18} predictions for {n} of {len(texts)} texts")
    return preds


def assign_strata(preds, groups, top_n):
    """One stratum per group: S1, S2a, S2b or S3."""
    freq = preds.groupby(["method", "text_type", "l3_uri"]).size().rename("n").reset_index()
    top = (freq.sort_values(["n", "l3_uri"], ascending=[False, True])
               .groupby(["method", "text_type"]).head(top_n))
    s1 = set(top["l3_uri"])
    found_by = preds.groupby("l3_uri")["method"].nunique()

    def stratum(uri):
        if uri in s1:
            return "S1"
        k = found_by.get(uri, 0)
        return "S3" if k == 0 else ("S2a" if k == 1 else "S2b")

    out = groups.copy()
    out["stratum"] = out["l3_uri"].map(stratum)
    return out


def draw_groups(strata, per_stratum, rng):
    """S1 complete; a simple random sample of per_stratum[stratum] groups from each other stratum."""
    parts = []
    for name, g in strata.sort_values("l3_uri").groupby("stratum"):
        n = len(g) if name == "S1" else min(per_stratum[name], len(g))
        pick = g if n == len(g) else g.iloc[np.sort(rng.choice(len(g), size=n, replace=False))]
        parts.append(pick.assign(N=len(g), n=n, weight=len(g) / n))
    return pd.concat(parts, ignore_index=True)


def course_fields(con, programme_ids):
    """All translated curriculum fields of the given programmes, in FIELD_ORDER."""
    f = con.execute("SELECT programme_id, field, text_en FROM silver.curricula_fields_en").df()
    f = f[f["programme_id"].isin(programme_ids) & f["text_en"].fillna("").str.strip().ne("")].copy()
    unknown = set(f["field"]) - set(FIELD_ORDER)
    assert not unknown, f"fields without a place in FIELD_ORDER: {unknown}"
    f["order"] = f["field"].map(FIELD_ORDER.index)
    return f.sort_values(["programme_id", "order"])


def group_table(con, groups, rng):
    info = con.execute("SELECT l3_uri, description, sample_leaves FROM silver.esco_l3_active").df()
    g = groups.merge(info, on="l3_uri").sort_values("l3_uri")
    g = g.iloc[rng.permutation(len(g))].reset_index(drop=True)            # random, fixed order
    g["code"] = [f"G{i:02d}" for i in range(1, len(g) + 1)]
    g["description"] = g["description"].fillna("").str.replace(" === ", "\n\n", regex=False)
    g["examples"] = g["sample_leaves"].fillna("").map(lambda s: "; ".join(s.split("; ")[:8]))
    return g[["code", "l3_uri", "l3_category", "level_1", "description", "examples"]]


def groups_sheet(wb, g):
    ws = wb.create_sheet("groups")
    ws.append(["code", "skill group", "Level 1", "ESCO description", "example skills", "l3_uri"])
    for r in g.itertuples():
        ws.append([r.code, r.l3_category, r.level_1, r.description, r.examples, r.l3_uri])
    for col, width in zip("ABCDEF", [7, 40, 30, 90, 60, 20]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows():
        for c in row:
            c.alignment = WRAP
    for c in ws[1]:
        c.font, c.fill = BOLD, HEAD
    ws.freeze_panes = "B2"


def text_rows(text):
    """Paragraphs, long ones split at sentence ends into pieces of at most 120 words."""
    rows = []
    for para in str(text).split("\n\n"):
        cur = []
        for sent in pd.Series(para).str.split(r"(?<=[.!?])\s+", regex=True).iat[0]:
            if cur and len(" ".join(cur + [sent]).split()) > 120:
                rows.append(" ".join(cur))
                cur = []
            cur.append(sent)
        if cur:
            rows.append(" ".join(cur))
    return [r for r in rows if r.strip()]


def course_book(texts, g, fields):
    wb = Workbook()
    index = wb.active
    index.title = "index"
    index.append(["sheet", "text_id", "taught words", "done"])
    for i, t in enumerate(texts.itertuples(), start=1):
        name = f"P{i:02d}"
        ws = wb.create_sheet(name)
        ws.append(["code", "skill group", "1 = yes", "note", "", f"{t.text_id}  ({t.n_words} taught words)"])
        for r in g.itertuples():
            ws.append([r.code, r.l3_category, None, None])
        done_row = len(g) + 3
        ws.cell(row=done_row, column=2, value="Text finished: all groups checked (x)").font = BOLD
        ws.cell(row=done_row, column=3).fill = HEAD
        k = 2
        for fr in fields[fields["programme_id"] == t.programme_id].itertuples():
            context = fr.field in CONTEXT
            head = ws.cell(row=k, column=6, value=f"[{fr.field}]" + (f"  ({CONTEXT[fr.field]})" if context else "  (taught)"))
            head.font = Font(bold=True, color="808080" if context else "000000")
            k += 1
            for piece in text_rows(fr.text_en):
                c = ws.cell(row=k, column=6, value=piece)
                c.alignment = WRAP
                if context:
                    c.font = GREY
                k += 1
            k += 1                                       # blank row between fields
        dv = DataValidation(type="list", formula1='"1"', allow_blank=True)
        done = DataValidation(type="list", formula1='"x"', allow_blank=True)
        ws.add_data_validation(dv)
        ws.add_data_validation(done)
        dv.add(f"C2:C{len(g) + 1}")
        done.add(f"C{done_row}")
        for col, width in zip("ABCDEF", [7, 45, 11, 25, 2, 110]):
            ws.column_dimensions[col].width = width
        for c in ws[1]:
            c.font, c.fill = BOLD, HEAD
        ws.freeze_panes = "A2"
        index.append([name, t.text_id, t.n_words, f'=IF({name}!C{done_row}="x","yes","")'])
    index.column_dimensions["B"].width = 60
    groups_sheet(wb, g)
    return wb


def hwkz_book(texts, g):
    wb = Workbook()
    ws = wb.active
    ws.title = "annotate"
    ws.append(["text_id", "text"] + [f"{r.code} {r.l3_category}" for r in g.itertuples()] + ["done (x)", "note"])
    for t in texts.itertuples():
        ws.append([t.text_id, t.text] + [None] * len(g) + [None, None])
    last_col = ws.cell(row=1, column=2 + len(g)).column_letter
    done_col = ws.cell(row=1, column=3 + len(g)).column_letter
    dv = DataValidation(type="list", formula1='"1"', allow_blank=True)
    done = DataValidation(type="list", formula1='"x"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(done)
    dv.add(f"C2:{last_col}{len(texts) + 1}")
    done.add(f"{done_col}2:{done_col}{len(texts) + 1}")
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 60
    for j in range(3, 3 + len(g)):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = 4
    ws.column_dimensions[done_col].width = 6
    ws.column_dimensions[ws.cell(row=1, column=4 + len(g)).column_letter].width = 30
    ws.row_dimensions[1].height = 230
    for c in ws[1]:
        c.font, c.fill = BOLD, HEAD
        c.alignment = Alignment(text_rotation=90, vertical="bottom", wrap_text=True)
    ws["A1"].alignment = ws["B1"].alignment = Alignment(vertical="bottom")
    for row in ws.iter_rows(min_row=2, max_col=2):
        for c in row:
            c.alignment = WRAP
    ws.freeze_panes = "C2"
    groups_sheet(wb, g)
    return wb

def group_sample(texts, groups, preds):
    rng = np.random.default_rng(SEED)
    parts = []
    for text_type in sorted(texts["text_type"].unique()):          # one matrix per text type
        strata = assign_strata(preds[preds["text_type"] == text_type], groups, TOP_N)
        parts.append(draw_groups(strata, PER_STRATUM, rng).assign(text_type=text_type))
    sample = pd.concat(parts, ignore_index=True)
    sample = sample[["text_type", "l3_uri", "l3_category", "level_1", "stratum", "N", "n", "weight"]]
    print(sample.groupby(["text_type", "stratum"]).agg(N=("N", "first"), n=("n", "first"),
                                                       weight=("weight", "first")).to_string())
    return sample


def write_workbooks(con, sample, texts):
    ANN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)              # group and text order
    rng_second = np.random.default_rng(SEED + 1)   # subset for the second annotator
    for text_type in ["course", "hwkz"]:
        g = group_table(con, sample[sample["text_type"] == text_type], rng)
        t = texts[texts["text_type"] == text_type].sort_values("text_id")
        t = t.iloc[rng.permutation(len(t))]
        sub = t.iloc[np.sort(rng_second.choice(len(t), size=SECOND[text_type], replace=False))]
        for out, part in [(ANN / f"annotation_{text_type}.xlsx", t),
                          (ANN / f"annotation_{text_type}_second.xlsx", sub)]:
            fields = course_fields(con, set(part["programme_id"])) if text_type == "course" else None
            book = course_book(part, g, fields) if text_type == "course" else hwkz_book(part, g)
            book.save(out)
            print(f"{out.name}: {len(part)} texts x {len(g)} groups = {len(part) * len(g):,} cells")


def main():
    if ANN.exists() and any(ANN.glob("*.xlsx")):
        raise SystemExit("The annotation workbooks exist (annotation may have started): not redrawn or overwritten.")
    texts = pd.read_parquet(GOLD / "gold_texts_text.parquet")
    with duckdb.connect(str(DB), read_only=True) as con:
        groups = con.execute("SELECT l3_uri, l3_category, level_1 FROM silver.esco_l3_active").df()
        preds = load_predictions(GOLD, CONFIGS, texts)
        sample = group_sample(texts, groups, preds)
        sample.to_csv(GOLD / "gold_groups.csv", index=False)
        write_workbooks(con, sample, texts)


if __name__ == "__main__":
    main()
