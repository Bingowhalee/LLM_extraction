"""
Step 10: draw the skill groups to annotate and write the annotation workbooks.

Run: python pipeline/gold/10_annotation_sheets.py   (after step 9)
     --course-only    only the programme groups and workbook
     --second-only    only the second annotator's workbooks
     --add-hierarchy  only the ESCO columns of the "groups" sheets

1. Strata per text type (Marconi et al. 2025, Sec. 4.2): S1 = the TOP_N most predicted groups of each configuration;
   of the other groups, S2a = predicted by one configuration, S2b = by several, S3 = by none.
2. All of S1 and 10 random groups from each other stratum; weight = N / n.
3. One workbook per text type with every text and every drawn group, in random order. Predictions, strata and
   weights are not shown.
4. A second workbook with a random subset (SECOND) for the second annotator.
5. Sheet "groups": description, example skills, ESCO code, parent and parallel groups.

Existing annotations are never overwritten.

Output (data/gold/): gold_groups.csv, annotation/annotation_<type>.xlsx, annotation/annotation_<type>_second.xlsx
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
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
SECOND = {"course": 10, "hwkz": 25}  # texts annotated independently by a supervisor (agreement)
SECOND_FIRST = {"course": 5, "hwkz": 25}
WRAP = Alignment(wrap_text=True, vertical="top")
BOLD = Font(bold=True)
HEAD = PatternFill("solid", fgColor="DDEBF7")
GREY = Font(color="808080", italic=True)
FIELD_ORDER = ["description", "content_general", "content_year1", "content_year2", "content_year3",
               "content_year4", "content_stage", "acquired_skills", "future_jobs"]
CONTEXT = {"future_jobs": "context only: future jobs, not read by the methods"}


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
    index.append(["sheet", "text_id", "words", "done"])
    for i, t in enumerate(texts.itertuples(), start=1):
        name = f"P{i:02d}"
        ws = wb.create_sheet(name)
        ws.append(["code", "skill group", "1 = yes", "note", "", f"{t.text_id}  ({t.n_words} words)"])
        for r in g.itertuples():
            ws.append([r.code, r.l3_category, None, None])
        done_row = len(g) + 3
        ws.cell(row=done_row, column=2, value="Text finished: all groups checked (x)").font = BOLD
        ws.cell(row=done_row, column=3).fill = HEAD
        k = 2
        for fr in fields[fields["programme_id"] == t.programme_id].itertuples():
            context = fr.field in CONTEXT
            head = ws.cell(row=k, column=6, value=f"[{fr.field}]" + (f"  ({CONTEXT[fr.field]})" if context else "  (included)"))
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


def write_workbooks(con, sample, texts, text_types=("course", "hwkz")):
    ANN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)              # group and text order
    for text_type in text_types:
        g = group_table(con, sample[sample["text_type"] == text_type], rng)
        t = texts[texts["text_type"] == text_type].sort_values("text_id")
        t = t.iloc[rng.permutation(len(t))]
        fields = course_fields(con, set(t["programme_id"])) if text_type == "course" else None
        book = course_book(t, g, fields) if text_type == "course" else hwkz_book(t, g)
        out = ANN / f"annotation_{text_type}.xlsx"
        book.save(out)
        print(f"{out.name}: {len(t)} texts x {len(g)} groups = {len(t) * len(g):,} cells")


def main_groups(path):
    """Group table (codes, order, texts) of a main workbook, so the second workbook shows the same groups."""
    wb = load_workbook(path, read_only=True)
    rows = [r[:6] for r in wb["groups"].iter_rows(min_row=2, values_only=True) if r[0]]
    wb.close()
    return pd.DataFrame(rows, columns=["code", "l3_category", "level_1", "description", "examples", "l3_uri"])


def has_labels(path):
    """True if a workbook holds any entry (1, x or note) in its annotation cells."""
    wb = load_workbook(path, read_only=True)
    try:
        for ws in wb.worksheets:
            if ws.title in ("index", "groups"):
                continue
            for r in ws.iter_rows(min_row=2, values_only=True):
                cells = r[2:] if ws.title == "annotate" else r[2:4]   # graduates: groups, done, note; programmes: C-D
                if any(v not in (None, "") for v in cells):
                    return True
    finally:
        wb.close()
    return False


def write_second(con, texts, text_types=("course", "hwkz")):
    """Second annotator's workbooks: SECOND random texts per type, groups as in the main workbooks."""
    rng = np.random.default_rng(SEED + 1)
    rng_more = np.random.default_rng(SEED + 2)
    for text_type in text_types:                 # course before hwkz, as in the draw order
        g = main_groups(ANN / f"annotation_{text_type}.xlsx")
        t = texts[texts["text_type"] == text_type].sort_values("text_id")
        sub = t.iloc[np.sort(rng.choice(len(t), size=SECOND_FIRST[text_type], replace=False))]
        sub = sub.iloc[rng.permutation(len(sub))]
        rest = t[~t["text_id"].isin(sub["text_id"])]
        more = rest.iloc[np.sort(rng_more.choice(len(rest), size=SECOND[text_type] - len(sub), replace=False))]
        sub = pd.concat([sub, more.iloc[rng_more.permutation(len(more))]])
        fields = course_fields(con, set(sub["programme_id"])) if text_type == "course" else None
        book = course_book(sub, g, fields) if text_type == "course" else hwkz_book(sub, g)
        out = ANN / f"annotation_{text_type}_second.xlsx"
        book.save(out)
        print(f"{out.name}: {len(sub)} texts x {len(g)} groups = {len(sub) * len(g):,} cells")


HIER_COLS = ["ESCO code", "parent (one level up)", "parallel groups (code, or not sampled)"]


def hierarchy(con):
    """ESCO code, parent and parent term of every active group (Level 3, or Level 2 for transversal)."""
    h = con.execute("""SELECT "Level 1 code" c1, "Level 1 preferred term" t1, "Level 2 URI" u2, "Level 2 code" c2,
                              "Level 2 preferred term" t2, "Level 3 URI" u3, "Level 3 code" c3
                       FROM bronze.esco_v1_2_1_skillshierarchy_en""").df()
    l3 = h[h["u3"].notna()].drop_duplicates("u3")
    l3 = pd.DataFrame({"l3_uri": l3["u3"], "esco_code": l3["c3"], "parent": l3["c2"] + " " + l3["t2"]})
    l2 = h[h["u3"].isna() & h["u2"].notna()].drop_duplicates("u2")
    l2 = pd.DataFrame({"l3_uri": l2["u2"], "esco_code": l2["c2"], "parent": l2["c1"] + " " + l2["t1"]})
    active = con.execute("SELECT l3_uri, l3_category FROM silver.esco_l3_active").df()
    out = active.merge(pd.concat([l3, l2]).drop_duplicates("l3_uri"), on="l3_uri", how="left")
    l2_terms = h[h["c2"].notna()].drop_duplicates("c2")
    return out, l2_terms[["c1", "c2", "t2"]]


def add_hierarchy(con, text_type):
    """Write the ESCO code, parent and parallel groups into the groups sheet of every workbook of a text type."""
    paths = sorted(ANN.glob(f"annotation_{text_type}*.xlsx"))
    codes = {}
    for p in paths:
        g = main_groups(p)
        codes.update(dict(zip(g["l3_uri"], g["code"])))
    h, l2_terms = hierarchy(con)
    by_parent = h.groupby("parent")
    for p in paths:
        wb = load_workbook(p)
        ws = wb["groups"]
        for j, name in enumerate(HIER_COLS, start=7):
            c = ws.cell(row=1, column=j, value=name)
            c.font, c.fill = BOLD, HEAD
        for row in range(2, ws.max_row + 1):
            uri = ws.cell(row=row, column=6).value
            if not uri:
                continue
            r = h[h["l3_uri"] == uri].iloc[0]
            sib = by_parent.get_group(r["parent"]) if pd.notna(r["parent"]) else h.iloc[0:0]
            sib = sib[sib["l3_uri"] != uri].sort_values("esco_code")
            text = "; ".join(f"{s.esco_code} {s.l3_category} ({codes.get(s.l3_uri, 'not sampled')})"
                             for s in sib.itertuples())
            code = str(r["esco_code"])
            if code.endswith(".0.0"):            # general group of a Level 1: the other Level 2 groups are parallel
                c1 = code.split(".")[0]
                other = l2_terms[(l2_terms["c1"] == c1) & (l2_terms["c2"] != f"{c1}.0")].sort_values("c2")
                text = "; ".join([t for t in [text] if t] +
                                 [f"{o.c2} {o.t2} (Level 2)" for o in other.itertuples()])
            for j, v in enumerate([r["esco_code"], r["parent"], text], start=7):
                ws.cell(row=row, column=j, value=v).alignment = WRAP
        for col, width in zip("GHI", [10, 30, 70]):
            ws.column_dimensions[col].width = width
        wb.save(p)
        print(f"{p.name}: hierarchy columns added")


def main():
    ap = argparse.ArgumentParser(description="Draw gold skill groups and write annotation workbooks.")
    ap.add_argument("--course-only", action="store_true",
                    help="redraw course groups and workbooks only; keep hwkz groups and workbooks untouched")
    ap.add_argument("--second-only", action="store_true",
                    help="rewrite only the second annotator's workbooks (groups of the main workbooks)")
    ap.add_argument("--add-hierarchy", action="store_true",
                    help="add ESCO code, parent and parallel groups to the groups sheets (labels untouched)")
    args = ap.parse_args()
    if args.add_hierarchy:
        with duckdb.connect(str(DB), read_only=True) as con:
            for tt in ("course", "hwkz"):
                add_hierarchy(con, tt)
        return
    if args.second_only:
        seconds = [ANN / f"annotation_{tt}_second.xlsx" for tt in ("course", "hwkz")]
        if any(p.exists() and has_labels(p) for p in seconds):
            raise SystemExit("A second workbook already holds labels: not overwritten.")
        texts = pd.read_parquet(GOLD / "gold_texts_text.parquet")
        with duckdb.connect(str(DB), read_only=True) as con:
            write_second(con, texts)
            for tt in ("course", "hwkz"):
                add_hierarchy(con, tt)
        return
    if args.course_only:
        if ANN.exists() and any(ANN.glob("annotation_course*.xlsx")):
            raise SystemExit("Course workbooks exist: archive or move annotation_course*.xlsx first.")
    elif ANN.exists() and any(ANN.glob("*.xlsx")):
        raise SystemExit("The annotation workbooks exist (annotation may have started): not redrawn or overwritten.")

    texts = pd.read_parquet(GOLD / "gold_texts_text.parquet")
    text_types = ("course",) if args.course_only else ("course", "hwkz")
    active_texts = texts[texts["text_type"].isin(text_types)].copy()
    with duckdb.connect(str(DB), read_only=True) as con:
        groups = con.execute("SELECT l3_uri, l3_category, level_1 FROM silver.esco_l3_active").df()
        preds = load_predictions(GOLD, CONFIGS, active_texts)
        sample = group_sample(active_texts, groups, preds)
        groups_csv = GOLD / "gold_groups.csv"
        if args.course_only and groups_csv.exists():
            kept = pd.read_csv(groups_csv)
            kept = kept[kept["text_type"] != "course"]
            pd.concat([sample, kept], ignore_index=True).to_csv(groups_csv, index=False)
        else:
            sample.to_csv(groups_csv, index=False)
        write_workbooks(con, sample, active_texts, text_types=text_types)
        write_second(con, active_texts, text_types=text_types)
        for tt in text_types:
            add_hierarchy(con, tt)


if __name__ == "__main__":
    main()
