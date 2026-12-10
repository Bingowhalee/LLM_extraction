"""
Texts for the methods: the text of each gold text, the 420 ESCO group texts (name + description, the same for
all four methods), the version without field labels for the vector methods, and the ordered group list for
zero-shot.
"""
import re

import pandas as pd


def with_text(con, texts):
    """Add the text of each text_id: graduate answer with field labels, or the taught text of the programme."""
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
