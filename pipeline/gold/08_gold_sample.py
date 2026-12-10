"""
Gold step 8: draw the gold-standard texts (rows of the annotation matrix).

Run (after 06_link_programmes_hbo.py and 07_curricula_programmes.py):
    python pipeline/gold/08_gold_sample.py

Steps:
1. Frames: graduates with a main-tasks answer (hwkz) and programmes with a taught text.
2. Graduates: 64 texts, proportional stratified random sample by domain, at most 2 graduates per programme.
3. Programmes: 36, proportional stratified random sample by domain.
4. Allocation proportional to stratum size (largest remainder); fixed seed (809).

Output (confidential, stays in data/): data/gold/gold_texts.parquet (sampled texts), data/gold/gold_programmes.csv
(programmes with a gold text), data/gold/gold_strata.csv (population size N and sample size n per stratum).
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DB = PROJECT / "data" / "warehouse.duckdb"
GOLD = PROJECT / "data" / "gold"

SEED = 809
N_HWKZ = 64
N_COURSE = 36
MAX_HWKZ_PER_PROGRAMME = 2


def allocate(sizes, n):
    """Proportional allocation with largest-remainder rounding."""
    exact = sizes / sizes.sum() * n
    alloc = np.floor(exact).astype(int)
    rest = n - alloc.sum()
    alloc[(exact - alloc).sort_values(ascending=False).index[:rest]] += 1
    return alloc


def hwkz_frame(con):
    df = con.execute("""
        SELECT casenum, programme_id, CAST(comphbo AS INTEGER) AS domain, hwkz_en
        FROM gold.hbo_monitor_linked
        WHERE programme_id IS NOT NULL AND n_hbw = 1 AND trim(coalesce(hwkz_en, '')) <> ''
    """).df()
    df = df.copy()
    df["n_words"] = df["hwkz_en"].str.split().str.len()
    df["text_id"] = "hwkz." + df["casenum"].astype(int).astype(str)
    df["stratum"] = "d" + df["domain"].astype(str)
    return df[["text_id", "programme_id", "domain", "stratum", "n_words"]]


def course_frame(con):
    df = con.execute("SELECT programme_id, n_words FROM gold.curricula_programmes_en").df()
    dom = con.execute("""
        SELECT programme_id, any_value(CAST(comphbo AS INTEGER)) AS domain
        FROM gold.hbo_monitor_linked WHERE programme_id IS NOT NULL GROUP BY 1
    """).df()
    df = df.merge(dom, on="programme_id", how="inner")
    df = df[df["domain"].notna()].copy()
    df["domain"] = df["domain"].astype(int)
    df["text_id"] = "prog." + df["programme_id"]
    df["stratum"] = "d" + df["domain"].astype(str)
    return df[["text_id", "programme_id", "domain", "stratum", "n_words"]]


def draw(frame, n_total, cap, rng):
    """Proportional stratified random sample, at most `cap` texts per programme within a stratum."""
    sizes = frame.groupby("stratum").size()
    alloc = allocate(sizes, n_total)
    rows = []
    for stratum in sorted(sizes.index):
        used = {}                     # cap per stratum: earlier strata do not use up a programme's places
        k = int(alloc[stratum])
        pool = frame[frame["stratum"] == stratum]
        pool = pool.sort_values("text_id").reset_index(drop=True)
        order = list(rng.permutation(len(pool)))
        picked = 0
        for i in order:
            if picked == k:
                break
            r = pool.iloc[i]
            if used.get(r["programme_id"], 0) >= cap:
                continue
            used[r["programme_id"]] = used.get(r["programme_id"], 0) + 1
            rows.append(r)
            picked += 1
        if picked < k:
            raise SystemExit(f"stratum {stratum}: only {picked} of {k} texts available under the programme cap")
    sample = pd.DataFrame(rows)
    sample["N_h"] = sample["stratum"].map(sizes)
    sample["n_h"] = sample["stratum"].map(alloc)
    return sample, pd.DataFrame({"N": sizes, "n": alloc})


def main():
    rng = np.random.default_rng(SEED)
    with duckdb.connect(str(DB), read_only=True) as con:
        hw = hwkz_frame(con)
        co = course_frame(con)

    hw_s, hw_strata = draw(hw, N_HWKZ, MAX_HWKZ_PER_PROGRAMME, rng)
    co_s, co_strata = draw(co, N_COURSE, 1, rng)
    hw_s["text_type"], co_s["text_type"] = "hwkz", "course"
    gold = pd.concat([hw_s, co_s], ignore_index=True)
    strata = pd.concat([hw_strata.assign(text_type="hwkz"), co_strata.assign(text_type="course")])

    GOLD.mkdir(parents=True, exist_ok=True)
    gold.to_parquet(GOLD / "gold_texts.parquet", index=False)
    pd.Series(sorted(gold["programme_id"].unique()), name="programme_id").to_csv(GOLD / "gold_programmes.csv", index=False)
    strata.rename_axis("stratum").reset_index().to_csv(GOLD / "gold_strata.csv", index=False)

    print(f"frames: hwkz {len(hw):,} texts, course {len(co):,} programmes")
    print(f"gold: {len(hw_s)} hwkz + {len(co_s)} course programmes from {gold['programme_id'].nunique()} programmes (locked)")
    print(strata.to_string())


if __name__ == "__main__":
    main()
