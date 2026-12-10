"""
Silver step 1b: map each ESCO v1.2.1 skill to one skill group (Level 3, or Level 2 for transversal).

Run (after pipeline/bronze/01_load_raw.py):
    python pipeline/silver/01b_esco_leaf_to_l3.py

- Target groups: Level 3 groups (skills, knowledge) + Level 2 transversal groups; language branch left out.
- Language skills (languageSkillsCollection_en) and duplicate conceptUri rows are dropped.
- Each skill gets its direct SkillGroup parent only (skill -> skill edges are not followed).
- Skills whose parent is a Level 2 group with Level 3 children get a fixed fallback:
  the only child, else the child with the same name, else the ISCED-F 'not further defined' child.

Output: silver.esco_leaves (one row per skill, with its group), silver.esco_l3_active
        (parquet in data/silver/, CSV in outputs/), docs/esco_l3_active_v1_2_1.xlsx
"""

from collections import defaultdict
from pathlib import Path

import duckdb
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & settings
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[2]
SILVER = PROJECT / "data" / "silver"
OUTPUTS = PROJECT / "outputs"
DOCS = PROJECT / "docs"
DB_PATH = PROJECT / "data" / "warehouse.duckdb"

ESCO = "esco_v1_2_1"
LANG_BRANCH = "language skills and knowledge"
SAMPLE_LEAVES_N = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clean_str(val):
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def build_hierarchy_index(hier_df):
    """Extract target groups (L3 for skills/knowledge, L2 for transversal) and L2->L3 map."""
    l2_with_l3 = {
        clean_str(u)
        for u in hier_df.loc[hier_df["Level 3 URI"].notna(), "Level 2 URI"]
        if clean_str(u)
    }

    targets = {}
    l2_terms = {}
    l2_children = defaultdict(list)

    for _, r in hier_df.iterrows():
        branch = clean_str(r["Level 0 preferred term"])
        if branch == LANG_BRANCH:
            continue

        u2 = clean_str(r["Level 2 URI"])
        t2 = clean_str(r["Level 2 preferred term"])
        u3 = clean_str(r["Level 3 URI"])
        t3 = clean_str(r["Level 3 preferred term"])

        if u2:
            l2_terms[u2] = t2
        if u2 and u3:
            l2_children[u2].append((u3, t3))

        if u3:
            lvl, uri = "Level 3", u3
        elif u2 and u2 not in l2_with_l3:
            lvl, uri = "Level 2", u2
        else:
            continue

        if uri not in targets:
            targets[uri] = {
                "l3_uri": uri,
                "l3_category": clean_str(r[f"{lvl} preferred term"]),
                "target_level": lvl,
                "branch": branch,
                "level_1": clean_str(r["Level 1 preferred term"]),
                "description": clean_str(r["Description"]),
            }

    # Deterministic 1-to-1 resolution for the 35 skills directly attached to a Level 2 parent
    l2_to_l3 = {}
    for u2, ch_list in l2_children.items():
        unique_ch = sorted(set(ch_list))
        t2 = l2_terms.get(u2, "").lower()
        if len(unique_ch) == 1:
            l2_to_l3[u2] = unique_ch[0][0]
            continue
        same_name = [u3 for u3, t3 in unique_ch if t3.lower() == t2]
        if len(same_name) == 1:
            l2_to_l3[u2] = same_name[0]
            continue
        if "/isced-f/" in u2:
            nfd = [u3 for u3, t3 in unique_ch if "not further defined" in t3.lower()]
            if len(nfd) == 1:
                l2_to_l3[u2] = nfd[0]

    return targets, l2_to_l3


def build_direct_membership(broader_df, lang_collection_uris):
    """Return strict 1-to-1 dict: non-language skill conceptUri -> direct SkillGroup broaderUri."""
    direct = broader_df[
        (broader_df["conceptType"] == "KnowledgeSkillCompetence")
        & (broader_df["broaderType"] == "SkillGroup")
    ][["conceptUri", "broaderUri"]].copy()
    direct["conceptUri"] = direct["conceptUri"].map(clean_str)
    direct["broaderUri"] = direct["broaderUri"].map(clean_str)
    # Exclude language skills (the 70 languages belong to both 'languages' and 'mastering languages')
    direct = direct[~direct["conceptUri"].isin(lang_collection_uris)].drop_duplicates()

    dups = direct["conceptUri"][direct["conceptUri"].duplicated()]
    assert dups.empty, f"Expected 1-to-1 direct SkillGroup membership, found duplicates: {dups.tolist()[:5]}"
    return dict(zip(direct["conceptUri"], direct["broaderUri"]))


def map_leaves_direct(skills_df, direct_group, lang_collection_uris, targets, l2_to_l3):
    """Map every non-language leaf skill strictly 1-to-1 to its target L3/transversal-L2 group."""
    leaf_rows = []
    n_excluded_lang = 0
    unmapped = []

    for _, r in skills_df.iterrows():
        s_uri = clean_str(r["conceptUri"])
        label = clean_str(r["preferredLabel"])
        stype = clean_str(r["skillType"])
        desc = clean_str(r["description"])
        alts = clean_str(r["altLabels"]).replace("\n", "; ")

        if s_uri in lang_collection_uris:
            n_excluded_lang += 1
            continue

        direct_uri = direct_group.get(s_uri)
        if direct_uri in targets:
            group_uri = direct_uri
            method = "direct"
        elif direct_uri in l2_to_l3:
            group_uri = l2_to_l3[direct_uri]
            method = "l2_to_l3"
        else:
            unmapped.append((s_uri, label, direct_uri))
            continue

        meta = targets[group_uri]
        embed_text = f"{label}: {desc}" if desc else label

        leaf_rows.append({
            "skill_uri": s_uri,
            "preferred_label": label,
            "skill_type": stype,
            "description": desc,
            "alt_labels": alts,
            "text_for_embedding": embed_text,
            "l3_uri": group_uri,
            "l3_category": meta["l3_category"],
            "branch": meta["branch"],
            "level_1": meta["level_1"],
            "mapping_method": method,
        })

    assert not unmapped, f"{len(unmapped)} non-language leaf skills could not be mapped: {unmapped[:5]}"
    leaves_df = pd.DataFrame(leaf_rows).sort_values("skill_uri").reset_index(drop=True)
    return leaves_df, n_excluded_lang


def build_active_l3_summary(leaves_df, targets):
    """Build one row per active L3/transversal-L2 group with >= 1 member leaf skill."""
    grouped = leaves_df.groupby("l3_uri")["preferred_label"].agg(
        n_leaves="nunique",
        sample_leaves=lambda s: "; ".join(sorted(s.unique())[:SAMPLE_LEAVES_N]),
    )
    rows = []
    for l3_uri, stats in grouped.iterrows():
        meta = targets[l3_uri]
        rows.append({
            "l3_uri": l3_uri,
            "branch": meta["branch"],
            "level_1": meta["level_1"],
            "l3_category": meta["l3_category"],
            "target_level": meta["target_level"],
            "description": meta["description"],
            "n_leaves": int(stats["n_leaves"]),
            "sample_leaves": stats["sample_leaves"],
        })
    active_df = pd.DataFrame(rows).sort_values(["branch", "level_1", "l3_category"]).reset_index(drop=True)
    assert (active_df["n_leaves"] >= 1).all()
    return active_df


def save_silver(con, df, table):
    SILVER.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = SILVER / f"{table}.parquet"
    csv_path = OUTPUTS / f"{table}.csv"
    df.to_parquet(path, index=False)
    df.to_csv(csv_path, index=False)
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    con.register("tmp", df)
    con.execute(f"CREATE OR REPLACE TABLE silver.{table} AS SELECT * FROM tmp")
    con.unregister("tmp")
    print(f"  silver.{table:20s} {len(df):>8,} rows -> {path.relative_to(PROJECT)} & {csv_path.relative_to(PROJECT)}")


def main():
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        skills_df = con.execute(f"SELECT * FROM bronze.{ESCO}_skills_en").df()
        hier_df = con.execute(f"SELECT * FROM bronze.{ESCO}_skillshierarchy_en").df()
        broader_df = con.execute(f"SELECT * FROM bronze.{ESCO}_broaderrelationsskillpillar_en").df()
        lang_df = con.execute(f"SELECT conceptUri FROM bronze.{ESCO}_languageskillscollection_en").df()

    # ESCO v1.2.1 skills_en.csv contains 21 duplicate conceptUri rows; deduplicate first
    n_raw = len(skills_df)
    skills_df = skills_df.drop_duplicates("conceptUri").reset_index(drop=True)
    n_dups = n_raw - len(skills_df)

    lang_collection_uris = {clean_str(u) for u in lang_df["conceptUri"] if clean_str(u)}
    targets, l2_to_l3 = build_hierarchy_index(hier_df)
    direct_group = build_direct_membership(broader_df, lang_collection_uris)
    leaves_df, n_excluded_lang = map_leaves_direct(
        skills_df, direct_group, lang_collection_uris, targets, l2_to_l3
    )
    active_df = build_active_l3_summary(leaves_df, targets)

    # 1-to-1: one row (one group) per skill
    assert leaves_df["skill_uri"].is_unique

    with duckdb.connect(str(DB_PATH)) as con:
        save_silver(con, leaves_df, "esco_leaves")
        con.execute("DROP TABLE IF EXISTS silver.esco_leaf_to_l3")   # older output, now part of esco_leaves
        save_silver(con, active_df, "esco_l3_active")

    DOCS.mkdir(parents=True, exist_ok=True)
    xlsx_path = DOCS / f"esco_l3_active_{ESCO.replace('esco_', '')}.xlsx"
    active_df.to_excel(xlsx_path, index=False)
    print(f"  summary excel          {len(active_df):>8,} rows -> {xlsx_path.relative_to(PROJECT)}")

    print(
        f"\nESCO {ESCO}: {n_raw:,} raw rows ({n_dups} duplicate URIs dropped -> {len(skills_df):,} unique), "
        f"{n_excluded_lang:,} language excluded -> {len(leaves_df):,} non-language leaves mapped "
        f"(100.0%, strictly 1-to-1) to {len(active_df):,} active groups."
    )
    print("\nMapping method breakdown (leaf skills):")
    print(leaves_df["mapping_method"].value_counts().to_string())
    print("\nActive L3 / transversal-L2 groups by branch:")
    print(active_df.groupby("branch").agg(
        n_groups=("l3_uri", "size"),
        empty_desc=("description", lambda s: int((s == "").sum())),
        median_leaves=("n_leaves", "median"),
        max_leaves=("n_leaves", "max"),
    ).to_string())


if __name__ == "__main__":
    main()
