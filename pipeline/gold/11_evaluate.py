"""
Gold step 11: evaluate the six configurations against the annotations.

Run (after annotating the workbooks of 10_annotation_sheets.py; only texts marked done are used):
    python pipeline/gold/11_evaluate.py

Steps (per text type):
1. Read the workbooks: a cell is 1 if typed 1, otherwise 0, for texts marked done (x).
2. Weights: text weight a_t = N/n of its domain stratum; group weight w_g = N/n of its group stratum (S1: 1);
   cell weight a_t * w_g.
3. Micro precision / recall / F1: weighted sums over all annotated cells.
   Macro precision / recall (Marconi et al. 2025, Eq. 5-7): per group over the texts (text weights), then the
   weighted mean over groups (group weights); groups without a predicted / true cell are left out. Macro F1 is
   the harmonic mean of macro precision and recall.
4. 95% intervals: two-way bootstrap (Marconi et al. 2025, Sec. 4.3), B rounds; texts resampled within their
   domain stratum, groups within S2a, S2b and S3 (S1 is taken completely and kept fixed).
5. Agreement with the second annotator on the texts both marked done: percent agreement and Cohen's kappa.

Output: outputs/gold/evaluation.csv (one row per text type x configuration), outputs/gold/agreement.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from pipeline.models.config import SEED  # noqa: E402

GOLD = PROJECT / "data" / "gold"
ANN = GOLD / "annotation"
OUT = PROJECT / "outputs" / "gold"
CONFIGS = ["tfidf", "embedding", "zeroshot_qwen3", "rag_qwen3", "zeroshot_gemini", "rag_gemini"]
B = 500                                  # bootstrap rounds, as Marconi et al.


def is_one(v):
    return str(v).strip() in {"1", "1.0"}


def read_course(path):
    """Labels of the programme workbook: (text_id, l3_uri, y) for texts marked done."""
    wb = load_workbook(path, read_only=True)
    codes = {r[0]: r[5] for r in wb["groups"].iter_rows(min_row=2, values_only=True) if r[0]}
    sheets = {r[0]: r[1] for r in wb["index"].iter_rows(min_row=2, values_only=True) if r[0]}
    rows = []
    for sheet, text_id in sheets.items():
        cells = list(wb[sheet].iter_rows(min_row=2, max_row=len(codes) + 3, max_col=3, values_only=True))
        if str(cells[len(codes) + 1][2] or "").strip().lower() != "x":      # done cell, below the groups
            continue
        rows += [(text_id, codes[c[0]], int(is_one(c[2]))) for c in cells[:len(codes)]]
    return pd.DataFrame(rows, columns=["text_id", "l3_uri", "y"])


def read_hwkz(path):
    """Labels of the graduate workbook: (text_id, l3_uri, y) for texts marked done."""
    wb = load_workbook(path, read_only=True)
    codes = {r[0]: r[5] for r in wb["groups"].iter_rows(min_row=2, values_only=True) if r[0]}
    rows_iter = wb["annotate"].iter_rows(values_only=True)
    header = next(rows_iter)
    cols = [(j, codes[str(h).split()[0]]) for j, h in enumerate(header) if h and str(h).split()[0] in codes]
    done_col = header.index("done (x)")
    rows = []
    for r in rows_iter:
        if r[0] and str(r[done_col] or "").strip().lower() == "x":
            rows += [(r[0], uri, int(is_one(r[j]))) for j, uri in cols]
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
    return Y, P, (tx["N_h"] / tx["n_h"]).to_numpy(), tx["stratum"].to_numpy(), gr["weight"].to_numpy(), gr["stratum"].to_numpy()


def f1(p, r):
    return 2 * p * r / (p + r) if p + r > 0 else np.nan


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
    rows = []
    boot_idx = [(resample(t_strata, rng), resample(g_strata, rng, fixed=("S1",))) for _ in range(B)]
    for c in CONFIGS:
        est = metrics(Y, P[c], a, w)
        unweighted = metrics(Y, P[c], np.ones_like(a), np.ones_like(w))
        boot = pd.DataFrame([metrics(Y[np.ix_(ti, gi)], P[c][np.ix_(ti, gi)], a[ti], w[gi]) for ti, gi in boot_idx])
        row = {"config": c}
        for k, v in est.items():
            row[k] = v
            row[k + "_lo"], row[k + "_hi"] = np.nanpercentile(boot[k], [2.5, 97.5])
        row.update({f"unweighted_{k}": v for k, v in unweighted.items()})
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
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    results, agree = [], []
    for text_type in ["course", "hwkz"]:
        labels = READ[text_type](ANN / f"annotation_{text_type}.xlsx")
        n_all = int((texts["text_type"] == text_type).sum())
        print(f"{text_type}: {labels['text_id'].nunique()} of {n_all} texts marked done")
        if labels.empty:
            continue
        g = groups[groups["text_type"] == text_type]
        Y, P, a, ts, w, gs = matrices(labels, texts[texts["text_type"] == text_type], g, preds)
        for r in evaluate(Y, P, a, ts, w, gs, rng):
            results.append({"text_type": text_type, "texts": Y.shape[0], "groups": Y.shape[1], **r})

        second = ANN / f"annotation_{text_type}_second.xlsx"
        if second.exists():
            both = labels.merge(READ[text_type](second), on=["text_id", "l3_uri"], suffixes=("", "_2"))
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
    if agree:
        pd.DataFrame(agree).to_csv(OUT / "agreement.csv", index=False)
        print(pd.DataFrame(agree).to_string(index=False))


if __name__ == "__main__":
    main()
