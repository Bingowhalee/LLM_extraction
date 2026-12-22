"""
Texts of the graduates, programmes and 420 ESCO groups (name + description), and the ESCO level of each group.
"""
import re

import pandas as pd


def with_text(con, texts):
    """Add the text of each text_id: graduate answer with field labels, or the programme text (description + taught)."""
    hw_text = con.execute("""
        SELECT 'hwkz.' || CAST(CAST(casenum AS BIGINT) AS VARCHAR) AS text_id,
               concat_ws(chr(10),
                         CASE WHEN trim(coalesce(i_hber_en, '')) <> '' THEN 'Occupation: ' || trim(i_hber_en) END,
                         CASE WHEN trim(coalesce(hprod_en, '')) <> '' THEN 'Product/service of employer: ' || trim(hprod_en) END,
                         'Main tasks: ' || trim(hwkz_en)) AS text
        FROM gold.hbo_monitor_linked""").df()
    co_text = con.execute("""
        SELECT 'prog.' || programme_id AS text_id, text_en AS text
        FROM gold.curricula_programmes_en""").df()
    return texts.merge(pd.concat([hw_text, co_text]), on="text_id", how="left")


def group_texts(con):
    """Group text = name + ESCO description (without the ISCED Exclusions); no member skills."""
    groups = con.execute("SELECT l3_uri, l3_category, description FROM silver.esco_l3_active").df()
    desc = groups["description"].fillna("").map(lambda d: re.split(r"===\s*Exclusions", d)[0])
    groups["text"] = (groups["l3_category"] + ". " + desc).str.replace(r"\s+", " ", regex=True).str.strip()  # one line
    return groups[["l3_uri", "text"]]


LABELS = re.compile(r"^(Occupation|Product/service of employer|Main tasks):\s*", flags=re.M)


def vector_text(text):
    """Text for TF-IDF and SBERT: the graduate field labels removed (they are kept for the LLM)."""
    return LABELS.sub("", str(text))


def zero_shot_groups(con):
    """The 420 groups with their group text, in the fixed order of the zero-shot list (Level 1, then name)."""
    order = con.execute("SELECT l3_uri, l3_category, level_1 FROM silver.esco_l3_active "
                        "ORDER BY level_1, l3_category").df()
    return order.merge(group_texts(con), on="l3_uri", how="left", validate="1:1")


RESIDUAL = "not further defined|not elsewhere classified|inter-disciplinary"


def group_levels(con):
    """ESCO code and Level 2 group of the 420 groups (a transversal group is itself Level 2), with two flags:
    dot0 = the code ends in ".0" (same name as its parent group); specialist = not transversal, not generic
    (ISCED 00) and not an ISCED residual group."""
    h = con.execute("""SELECT "Level 2 URI" u2, "Level 2 code" c2, "Level 2 preferred term" t2,
                              "Level 3 URI" u3, "Level 3 code" c3
                       FROM bronze.esco_v1_2_1_skillshierarchy_en WHERE "Level 2 URI" IS NOT NULL""").df()
    l3 = h[h["u3"].notna()].drop_duplicates("u3").assign(uri=lambda d: d["u3"], code=lambda d: d["c3"])
    l2 = h[h["u3"].isna()].drop_duplicates("u2").assign(uri=lambda d: d["u2"], code=lambda d: d["c2"])
    codes = pd.concat([l3, l2]).drop_duplicates("uri")
    codes["level_2"] = codes["c2"] + " " + codes["t2"]
    g = con.execute("SELECT l3_uri, l3_category FROM silver.esco_l3_active").df()
    g = g.merge(codes[["uri", "code", "level_2"]], left_on="l3_uri", right_on="uri", how="left",
                validate="1:1").drop(columns="uri")
    assert g["code"].notna().all(), "groups without an ESCO code"
    g["dot0"] = g["code"].str.endswith(".0")
    g["specialist"] = ~g["code"].str.startswith(("T", "00")) & ~g["l3_category"].str.contains(RESIDUAL, case=False)
    return g
