"""
Step 11: evaluate the six configurations against the gold standard.

Run: python pipeline/gold/11_evaluate.py   (after annotating; only texts marked done are used)

1. Cell weight = text weight (N / n of the domain) x group weight (N / n of the group stratum).
2. Micro precision, recall and F1: weighted sums over all cells. Macro: per group, then the weighted mean over groups
   (Marconi et al. 2025, Eq. 5-7).
3. 95% intervals: two-way bootstrap over texts and groups within strata; S1 is kept fixed (Marconi et al. 2025,
   Sec. 4.3). Pairs of configurations are compared on the same rounds.
4. Error analysis: dot0_fp_share = share of false positives on ".0" groups; l2_recall = recall if a group with the
   same Level 2 parent also counts; candidate_recall = share of true groups among the RAG candidates.
5. Agreement with the second annotator: percent agreement and Cohen's kappa, on the labels given before review where
   annotation_<type>_independent.csv has them.

Output (outputs/gold/): evaluation.csv, comparison.csv, error_analysis.csv, agreement.csv
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from openpyxl import load_workbook

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from pipeline.models.config import SEED  # noqa: E402
from pipeline.models.texts import group_levels  # noqa: E402

DB = PROJECT / "data" / "warehouse.duckdb"
GOLD = PROJECT / "data" / "gold"
ANN = GOLD / "annotation"
OUT = PROJECT / "outputs" / "gold"
CONFIGS = ["tfidf", "embedding", "zeroshot_qwen3", "rag_qwen3", "zeroshot_gemini", "rag_gemini"]
B = 500                                  # bootstrap rounds, as Marconi et al.


def parse_cell(v, where):
    """Annotation cell: 1 -> 1, blank or 0 -> 0; raise on any other entry so typos are not silently 0."""
    if v is None:
        return 0
    if isinstance(v, bool):
        raise ValueError(f"unexpected annotation value {v!r} at {where}; expected 1 or blank")
    s = str(v).strip()
    if s in {"", "0", "0.0"}:
        return 0
    if s in {"1", "1.0"}:
        return 1
    raise ValueError(f"unexpected annotation value {v!r} at {where}; expected 1 or blank")


def read_course(path):
    """Labels of the programme workbook: (text_id, l3_uri, y) for texts marked done."""
    wb = load_workbook(path, read_only=True)
    try:
        codes = {r[0]: r[5] for r in wb["groups"].iter_rows(min_row=2, values_only=True) if r[0]}
        sheets = {r[0]: r[1] for r in wb["index"].iter_rows(min_row=2, values_only=True) if r[0]}
        rows = []
        for sheet, text_id in sheets.items():
            cells = list(wb[sheet].iter_rows(min_row=2, max_row=len(codes) + 3, max_col=3, values_only=True))
            if len(cells) < len(codes) + 2:
                continue
            done_row = cells[len(codes) + 1]
            done_val = done_row[2] if len(done_row) >= 3 else None
            if str(done_val or "").strip().lower() != "x":      # done cell, below the groups
                continue
            for c in cells[:len(codes)]:
                code = c[0] if len(c) >= 1 else None
                if code not in codes:
                    raise ValueError(f"unexpected group code {code!r} in {path.name}:{sheet}")
                val = c[2] if len(c) >= 3 else None
                rows.append((text_id, codes[code], parse_cell(val, f"{path.name}:{sheet}:{code}")))
    finally:
        wb.close()
    return pd.DataFrame(rows, columns=["text_id", "l3_uri", "y"])


def read_hwkz(path):
    """Labels of the graduate workbook: (text_id, l3_uri, y) for texts marked done."""
    wb = load_workbook(path, read_only=True)
    try:
        codes = {r[0]: r[5] for r in wb["groups"].iter_rows(min_row=2, values_only=True) if r[0]}
        ws = wb["annotate"]
        header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
        cols = [(j, str(h).split()[0], codes[str(h).split()[0]])
                for j, h in enumerate(header) if h and str(h).split()[0] in codes]
        done_col = header.index("done (x)")
        rows = []
        for r in ws.iter_rows(min_row=2, max_col=len(header), values_only=True):
            if not r or not r[0]:
                continue
            done_val = r[done_col] if len(r) > done_col else None
            if str(done_val or "").strip().lower() != "x":
                continue
            for j, code, uri in cols:
                val = r[j] if len(r) > j else None
                rows.append((r[0], uri, parse_cell(val, f"{path.name}:{r[0]}:{code}")))
    finally:
        wb.close()
    return pd.DataFrame(rows, columns=["text_id", "l3_uri", "y"])


READ = {"course": read_course, "hwkz": read_hwkz}


def matrices(labels, texts, groups, preds):
    """Label matrix Y, prediction matrices per configuration, text and group weights, strata."""
    t_ids = sorted(labels["text_id"].unique())
    g_ids = sorted(labels["l3_uri"].unique())
    Y = labels.pivot(index="text_id", columns="l3_uri", values="y").loc[t_ids, g_ids].to_numpy(float)
    P = {}
    for c in CONFIGS:
        p = preds[preds["method"] == c]
        m = pd.DataFrame(0.0, index=t_ids, columns=g_ids)
        hit = p[p["text_id"].isin(t_ids) & p["l3_uri"].isin(g_ids)]
        for t, g in zip(hit["text_id"], hit["l3_uri"]):
            m.loc[t, g] = 1.0
        P[c] = m.to_numpy()
    tx = texts.set_index("text_id").loc[t_ids]
    gr = groups.set_index("l3_uri").loc[g_ids]
    n_done = tx.groupby("stratum")["N_h"].transform("size")      # equals n_h once all texts are marked done
    missing_strata = sorted(set(texts["stratum"]) - set(tx["stratum"]))
    if missing_strata:
        print(f"  warning: partial annotation; strata with 0 done texts: {missing_strata}")
    return Y, P, (tx["N_h"] / n_done).to_numpy(), tx["stratum"].to_numpy(), gr["weight"].to_numpy(), gr["stratum"].to_numpy()


def f1(p, r):
    if np.isnan(p) or np.isnan(r):
        return np.nan
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def metrics(Y, Yh, a, w):
    """Micro and macro precision, recall, F1 with text weights a and group weights w."""
    cw = np.outer(a, w)
    tp, pp, ap = (cw * Y * Yh).sum(), (cw * Yh).sum(), (cw * Y).sum()
    mp, mr = tp / pp if pp else np.nan, tp / ap if ap else np.nan
    g_tp, g_pp, g_ap = a @ (Y * Yh), a @ Yh, a @ Y              # per group, weighted over texts
    okp, okr = g_pp > 0, g_ap > 0
    Mp = (w[okp] * g_tp[okp] / g_pp[okp]).sum() / w[okp].sum() if okp.any() else np.nan
    Mr = (w[okr] * g_tp[okr] / g_ap[okr]).sum() / w[okr].sum() if okr.any() else np.nan
    return {"micro_precision": mp, "micro_recall": mr, "micro_f1": f1(mp, mr),
            "macro_precision": Mp, "macro_recall": Mr, "macro_f1": f1(Mp, Mr)}


def resample(strata, rng, fixed=()):
    """Indices resampled with replacement within each stratum; strata in `fixed` are kept as they are."""
    idx = []
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        idx.append(members if s in fixed else rng.choice(members, size=len(members), replace=True))
    return np.concatenate(idx)


def evaluate(Y, P, a, t_strata, w, g_strata, rng):
    rows, ests, boots = [], {}, {}
    boot_idx = [(resample(t_strata, rng), resample(g_strata, rng, fixed=("S1",))) for _ in range(B)]
    for c in CONFIGS:
        est = metrics(Y, P[c], a, w)
        unweighted = metrics(Y, P[c], np.ones_like(a), np.ones_like(w))
        boot = pd.DataFrame([metrics(Y[np.ix_(ti, gi)], P[c][np.ix_(ti, gi)], a[ti], w[gi]) for ti, gi in boot_idx])
        ests[c], boots[c] = est, boot
        row = {"config": c}
        for k, v in est.items():
            row[k] = v
            vals = boot[k].dropna()
            row[k + "_lo"], row[k + "_hi"] = np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan)
        row.update({f"unweighted_{k}": v for k, v in unweighted.items()})
        rows.append(row)
    return rows, compare(ests, boots)


def compare(ests, boots):
    """Paired differences (first minus second) in micro and macro F1 over the same bootstrap rounds."""
    rows = []
    for i, c1 in enumerate(CONFIGS):
        for c2 in CONFIGS[i + 1:]:
            row = {"config_1": c1, "config_2": c2}
            for k in ["micro_f1", "macro_f1"]:
                d = (boots[c1][k] - boots[c2][k]).dropna()
                row[k + "_diff"] = ests[c1][k] - ests[c2][k]
                row[k + "_diff_lo"], row[k + "_diff_hi"] = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
                row[k + "_share_1_higher"] = (d > 0).mean() if len(d) else np.nan
            rows.append(row)
    return rows


def share(part, whole, a, w):
    """Weighted share of the cells in `whole` that are also in `part`."""
    cw = np.outer(a, w) * whole
    return (cw * part).sum() / cw.sum() if cw.sum() else np.nan


def error_analysis(labels, Y, P, a, t_strata, w, g_strata, preds, cands, levels, rng):
    """Step 7: one row per configuration, estimates with bootstrap intervals."""
    t_ids, g_ids = sorted(labels["text_id"].unique()), sorted(labels["l3_uri"].unique())
    dot0 = np.tile(levels["dot0"].loc[g_ids].to_numpy(float), (len(t_ids), 1))
    l2 = levels["level_2"]

    def cells(df, key):
        """1 where the text's rows in df contain the group (key = identity) or its Level 2 parent (key = l2)."""
        found = set(zip(df["text_id"], df["l3_uri"].map(key)))
        return np.array([[float((t, key(g)) in found) for g in g_ids] for t in t_ids])

    boot_idx = [(resample(t_strata, rng), resample(g_strata, rng, fixed=("S1",))) for _ in range(B)]
    candidates = cells(cands, lambda g: g)
    rows = []
    for c in CONFIGS:
        same_l2 = cells(preds[preds["method"] == c], lambda g: l2[g])
        parts = {"dot0_fp_share": (dot0, P[c] * (1 - Y)), "l2_recall": (same_l2, Y)}
        if c.startswith("rag"):
            parts["candidate_recall"] = (candidates, Y)
        row = {"config": c, "dot0_cell_share": share(dot0, np.ones_like(Y), a, w), "recall": share(P[c], Y, a, w)}
        for name, (part, whole) in parts.items():
            boot = [share(part[np.ix_(ti, gi)], whole[np.ix_(ti, gi)], a[ti], w[gi]) for ti, gi in boot_idx]
            row[name] = share(part, whole, a, w)
            row[name + "_lo"], row[name + "_hi"] = np.nanpercentile(boot, [2.5, 97.5])
        rows.append(row)
    return rows


def kappa(a, b):
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def main():
    texts = pd.read_parquet(GOLD / "gold_texts.parquet")
    groups = pd.read_csv(GOLD / "gold_groups.csv")
    preds = pd.concat([pd.read_parquet(GOLD / f"preds_{c}.parquet").assign(method=c) for c in CONFIGS])
    cands = pd.read_parquet(GOLD / "rag_candidates.parquet")
    with duckdb.connect(str(DB), read_only=True) as con:
        levels = group_levels(con).set_index("l3_uri")
    rng, rng_errors = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    results, pairs, errors, agree = [], [], [], []
    for text_type in ["course", "hwkz"]:
        labels = READ[text_type](ANN / f"annotation_{text_type}.xlsx")
        n_all = int((texts["text_type"] == text_type).sum())
        print(f"{text_type}: {labels['text_id'].nunique()} of {n_all} texts marked done")
        if labels.empty:
            continue
        g = groups[groups["text_type"] == text_type]
        Y, P, a, ts, w, gs = matrices(labels, texts[texts["text_type"] == text_type], g, preds)
        rows, comp = evaluate(Y, P, a, ts, w, gs, rng)
        results += [{"text_type": text_type, "texts": Y.shape[0], "groups": Y.shape[1], **r} for r in rows]
        pairs += [{"text_type": text_type, **r} for r in comp]
        errors += [{"text_type": text_type, **r} for r in
                   error_analysis(labels, Y, P, a, ts, w, gs, preds, cands, levels, rng_errors)]

        second = ANN / f"annotation_{text_type}_second.xlsx"
        if second.exists():
            first = labels
            indep = ANN / f"annotation_{text_type}_independent.csv"
            if indep.exists():
                pre = pd.read_csv(indep)[["text_id", "l3_uri", "y"]]
                first = pd.concat([labels[~labels["text_id"].isin(pre["text_id"])], pre], ignore_index=True)
            both = first.merge(READ[text_type](second), on=["text_id", "l3_uri"], suffixes=("", "_2"))
            if not both.empty:
                po, k = kappa(both["y"].to_numpy(), both["y_2"].to_numpy())
                agree.append({"text_type": text_type, "texts": both["text_id"].nunique(), "cells": len(both),
                              "percent_agreement": round(po, 3), "cohen_kappa": round(k, 3)})

    if results:
        res = pd.DataFrame(results).round(3)
        res.to_csv(OUT / "evaluation.csv", index=False)
        cols = ["text_type", "config", "texts", "micro_precision", "micro_recall", "micro_f1",
                "macro_precision", "macro_recall", "macro_f1"]
        print(res[cols].to_string(index=False))
        pd.DataFrame(pairs).round(3).to_csv(OUT / "comparison.csv", index=False)
        err = pd.DataFrame(errors).round(3)
        err.to_csv(OUT / "error_analysis.csv", index=False)
        print(err[["text_type", "config", "dot0_fp_share", "dot0_cell_share", "recall", "l2_recall",
                   "candidate_recall"]].to_string(index=False))
    if agree:
        pd.DataFrame(agree).to_csv(OUT / "agreement.csv", index=False)
        print(pd.DataFrame(agree).to_string(index=False))


if __name__ == "__main__":
    main()
