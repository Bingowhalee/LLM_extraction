"""
Step 13: compare the skill groups in graduates' jobs (demand) with those taught in the programmes (supply), per
domain, with the three metrics of Varpina et al. (2026, Sec. 3.6).

Run: python pipeline/alignment/13_alignment.py   (after step 12)

1. Demand = weighted share (wf) of graduates with the group; supply = share of programmes that teach it. Only
   specialist groups named by at least MIN_NAMED graduates. The gap and Spearman use both divided by their maximum.
2. Weighted mean gap = demand-weighted mean of demand - supply; positive = less emphasis in the programmes.
   Coverage = share of demand on groups a programme teaches, averaged over programmes.
   Spearman = rank correlation over the demanded groups that are taught.
3. Per programme with at least MIN_GRADUATES graduates: coverage only.
4. 95% intervals: bootstrap over graduates; programmes and demanded groups are fixed.
5. Versions: main; level2 (Level 2 groups); no_dot0 (without ".0" groups); zeroshot_supply (programmes predicted by
   zero-shot).

Output (outputs/alignment/): alignment_domain.csv, alignment_programme.csv, alignment_groups.csv (in_candidates =
share of programmes with the group among the RAG candidates)
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from pipeline.models.config import SEED  # noqa: E402
from pipeline.models.texts import group_levels  # noqa: E402

DB = PROJECT / "data" / "warehouse.duckdb"
DATA = PROJECT / "data" / "alignment"
OUT = PROJECT / "outputs" / "alignment"
DOMAINS = {0: "No domain module", 1: "Applied Science", 2: "Built Environment", 3: "Engineering", 4: "ICT"}
MIN_NAMED = {"domain": 5, "programme": 2}   # graduates naming a group before it counts as demanded
MIN_GRADUATES = 10                          # per programme
B = 500                                     # bootstrap rounds, as Varpina et al.
METRICS = ["weighted_mean_gap", "coverage", "spearman"]


def matrix(texts, preds, unit):
    """Texts x units (0/1); unit maps a group to itself, to its Level 2 group, or to nothing (left out)."""
    p = preds.assign(unit=preds["l3_uri"].map(unit)).dropna(subset=["unit"])
    m = pd.crosstab(p["text_id"], p["unit"]).clip(upper=1)
    return m.reindex(index=texts["text_id"], columns=sorted(set(unit.values())), fill_value=0).astype(float)


def spearman(d, s):
    if len(d) < 3 or np.ptp(d) == 0 or np.ptp(s) == 0:
        return np.nan
    return np.corrcoef(rankdata(d), rankdata(s))[0, 1]


def metrics(demand, supply):
    """The three metrics from demand and supply shares of the demanded groups."""
    d = demand / demand.max()
    s = supply / supply.max() if supply.max() > 0 else supply
    taught = supply > 0
    return {"weighted_mean_gap": (d * (d - s)).sum() / d.sum(), "coverage": (d * supply).sum() / d.sum(),
            "spearman": spearman(d[taught], s[taught])}


def align(jobs, wf, supply, min_named, rng):
    """Metrics with bootstrap intervals for one domain or programme; also the demanded groups and their demand."""
    demanded = jobs.sum(axis=0) >= min_named
    if not demanded.any():
        return None, demanded, None
    X, s = jobs[:, demanded], supply[demanded]
    demand = wf @ X / wf.sum()
    row = {"graduates": len(X), "groups_demanded": int(demanded.sum()), "groups_overlap": int((s > 0).sum())}
    boot = []
    for _ in range(B):
        i = rng.integers(len(X), size=len(X))
        d = wf[i] @ X[i] / wf[i].sum()
        if d.max() > 0:
            boot.append(metrics(d, s))
    boot = pd.DataFrame(boot)
    for k, v in metrics(demand, s).items():
        row[k] = v
        vals = boot[k].dropna()
        row[k + "_lo"], row[k + "_hi"] = np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan)
    return row, demanded, demand


def load():
    texts = pd.read_parquet(DATA / "texts.parquet")
    preds = pd.read_parquet(DATA / "preds_rag_gemini.parquet")
    preds_zs = pd.read_parquet(DATA / "preds_zeroshot_gemini.parquet")
    cands = pd.read_parquet(DATA / "rag_candidates.parquet")
    log = pd.read_csv(OUT / "llm_log_gemini.csv")
    programmes = texts.loc[texts["text_type"] == "course", "text_id"]
    left = (len(set(texts["text_id"]) - set(log.loc[log["method"] == "rag_gemini", "text_id"]))
            + len(set(programmes) - set(log.loc[log["method"] == "zeroshot_gemini", "text_id"])))
    if left:
        raise SystemExit(f"{left} texts have no prediction yet: run 12_predict_all.py again.")
    with duckdb.connect(str(DB), read_only=True) as con:
        levels = group_levels(con)
        wf = con.execute("""SELECT 'hwkz.' || CAST(CAST(casenum AS BIGINT) AS VARCHAR) AS text_id, wf
                            FROM gold.hbo_monitor_linked""").df()
    texts = texts.merge(wf, on="text_id", how="left")
    jobs, progs = texts[texts["text_type"] == "hwkz"], texts[texts["text_type"] == "course"]
    assert jobs["wf"].notna().all(), "graduates without a survey weight"
    return jobs.reset_index(drop=True), progs.reset_index(drop=True), preds, preds_zs, cands, levels


def main():
    jobs, progs, preds, preds_zs, cands, levels = load()
    spec = levels[levels["specialist"]]
    groups = dict(zip(spec["l3_uri"], spec["l3_uri"]))
    versions = {"main": (groups, preds), "level2": (dict(zip(spec["l3_uri"], spec["level_2"])), preds),
                "no_dot0": ({u: u for u in spec.loc[~spec["dot0"], "l3_uri"]}, preds),
                "zeroshot_supply": (groups, preds_zs)}      # which groups, and the predictions for the programmes
    S_zs, offered = matrix(progs, preds_zs, groups), matrix(progs, cands, groups)
    name = dict(zip(levels["l3_uri"], levels["l3_category"]))
    code = dict(zip(levels["l3_uri"], levels["code"]))
    by_domain, by_group, by_programme = [], [], []
    for version, (unit, preds_supply) in versions.items():
        rng = np.random.default_rng(SEED)
        J, S = matrix(jobs, preds, unit), matrix(progs, preds_supply, unit)
        for d, label in DOMAINS.items():
            j, p = (jobs["domain"] == d).to_numpy(), (progs["domain"] == d).to_numpy()
            supply = S.to_numpy()[p].mean(axis=0)
            row, demanded, demand = align(J.to_numpy()[j], jobs["wf"].to_numpy()[j], supply, MIN_NAMED["domain"], rng)
            if row is None:
                continue
            by_domain.append({"version": version, "domain": label, "programmes": int(p.sum()), **row})
            if version == "main":
                g, s = J.columns[demanded], supply[demanded]
                gaps = pd.DataFrame({"domain": label, "code": [code[u] for u in g], "group": [name[u] for u in g],
                                     "demand": demand, "supply": s, "supply_zeroshot": S_zs.loc[p, g].mean(),
                                     "in_candidates": offered.loc[p, g].mean()}).reset_index(drop=True)
                for col, sup in [("gap", "supply"), ("gap_zeroshot", "supply_zeroshot")]:
                    top = gaps[sup].max()
                    gaps[col] = gaps["demand"] / gaps["demand"].max() - (gaps[sup] / top if top > 0 else 0)
                by_group.append(gaps.sort_values("gap", ascending=False))
        for i, prog in progs.iterrows():
            j = (jobs["programme_id"] == prog["programme_id"]).to_numpy()
            if j.sum() < MIN_GRADUATES:
                continue
            row, _, _ = align(J.to_numpy()[j], jobs["wf"].to_numpy()[j], S.to_numpy()[i], MIN_NAMED["programme"], rng)
            if row is not None:
                by_programme.append({"version": version, "programme_id": prog["programme_id"],
                                     "domain": DOMAINS[prog["domain"]],
                                     **{k: v for k, v in row.items() if not k.startswith(("weighted", "spearman"))}})

    dom, grp, prg = pd.DataFrame(by_domain), pd.concat(by_group), pd.DataFrame(by_programme)
    dom.round(3).to_csv(OUT / "alignment_domain.csv", index=False)
    grp.round(3).to_csv(OUT / "alignment_groups.csv", index=False)
    prg.round(3).to_csv(OUT / "alignment_programme.csv", index=False)
    print(dom[["version", "domain", "programmes", "graduates", "groups_demanded", "groups_overlap", *METRICS]]
          .round(3).to_string(index=False))
    print(f"\nprogrammes with at least {MIN_GRADUATES} graduates, coverage:")
    print(prg.groupby(["version", "domain"])["coverage"].describe()[["count", "25%", "50%", "75%"]].round(3))


if __name__ == "__main__":
    main()
