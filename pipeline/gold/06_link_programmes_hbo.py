"""
Gold step 6: link the curricula to CROHO codes and to the HBO Monitor
(following Laurence Nickel's notebook Clustering_Study_Programmes.ipynb, cells 102, 111-115).

Run (after 02_curricula_fields.py and 05_hbo_monitor_translate.py):
    python pipeline/gold/06_link_programmes_hbo.py

Steps:
1. Programme -> CROHO code: match on programme name ("b " + name), school name (SCHOOL_NAMES_CROHO) and
   study mode; the last matching row's code is used. A programme without a match stops the script.
2. HBO Monitor -> programme: school from 'vschoo' (SCHOOL_NAMES_HBO), study mode from 'vtdt'
   (1 = voltijd, 2 = deeltijd, 3 = duaal), then a left merge on (crohosteek, hogeschool, study_mode).

Output: silver.programme_croho, gold.hbo_monitor_linked (parquet in data/, CSV in outputs/)
"""
import importlib.util
from pathlib import Path

import duckdb
import pandas as pd


def _load(path):
    """Import a pipeline step by file path (file names start with a step number)."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# same programme_id as the sentence tables
load_programmes = _load(Path(__file__).resolve().parents[1] / "silver" / "02_curricula_fields.py").load_programmes

PROJECT = Path(__file__).resolve().parents[2]
DB = PROJECT / "data" / "warehouse.duckdb"
SILVER = PROJECT / "data" / "silver"
GOLD = PROJECT / "data" / "gold"
OUTPUTS = PROJECT / "outputs"

# Laurence, cell 102: names under which each hogeschool appears in CROHO
SCHOOL_NAMES_CROHO = {
    "Avans Hogeschool": ["Avans Hogeschool Breda-Tilburg", "Avans Hogeschool"],
    "Breda University of Applied Sciences": ["Nationale Hogeschool voor Toerisme en Verkeer", "NHTV internationale hogeschool Breda", "Breda University of Applied Sciences"],
    "Christelijke Hogeschool Ede": ["Christelijke Hogeschool 'De Vijverberg-Felua'", "Christelijke Hogeschool Ede"],
    "De Haagse Hogeschool": ["Haagse Hogeschool / TH Rijswijk", "De Haagse Hogeschool"],
    "Fontys": ["Fontys Hogescholen", "Fontys Hogeschool"],
    "HAN University of Applied Sciences": ["Hogeschool van Arnhem en Nijmegen"],
    "HZ University of Applied Sciences": ["Hogeschool Zeeland", "HZ University of Applied Sciences"],
    "Hanzehogeschool Groningen": ["Hanzehogeschool,Hogeschool van Groningen", "Hanzehogeschool Groningen"],
    "Hogeschool Inholland": ["Hogeschool INHOLLAND", "Hogeschool Inholland"],
    "Hogeschool Leiden": ["Hogeschool Leiden", "Stichting Hogeschool Leiden", "Hogeschool Leiden"],
    "Hogeschool Rotterdam": ["Hogeschool Rotterdam"],
    "Hogeschool Utrecht": ["Hogeschool van Utrecht", "Hogeschool Utrecht"],
    "Hogeschool van Amsterdam": ["Hogeschool van Amsterdam"],
    "Hogeschool voor de Kunsten Utrecht": ["Hogeschool voor de Kunsten Utrecht"],
    "NHL Stenden Hogeschool": ["NHL Stenden Hogeschool"],
    "Saxion": ["Hogeschool Enschede", "Saxion Hogeschool Enschede", "Saxion Hogeschool"],
    "Van Hall Larenstein University of Applied Sciences": ["Hogeschool Van Hall Larenstein"],
    "Windesheim": ["Christelijke Hogeschool Windesheim"],
    "Zuyd Hogeschool": ["Hogeschool Limburg", "Hogeschool Zuyd", "Zuyd Hogeschool"],
}

# Laurence, cell 111: HBO Monitor school label (vschoo) -> name in the curricula data
SCHOOL_NAMES_HBO = {
    "Avans Hogeschool": "Avans Hogeschool",
    "Breda University of Applied Sciences": "Breda University of Applied Sciences",
    "Christelijke Hogeschool Ede": "Christelijke Hogeschool Ede",
    "De Haagse Hogeschool": "De Haagse Hogeschool",
    "Fontys Hogescholen": "Fontys",
    "Hanzehogeschool Groningen": "Hanzehogeschool Groningen",
    "Hogeschool Inholland": "Hogeschool Inholland",
    "Hogeschool Leiden": "Hogeschool Leiden",
    "Hogeschool Rotterdam": "Hogeschool Rotterdam",
    "Hogeschool Saxion": "Saxion",
    "Hogeschool Utrecht": "Hogeschool Utrecht",
    "Hogeschool van Amsterdam": "Hogeschool van Amsterdam",
    "Hogeschool van Arnhem en Nijmegen": "HAN University of Applied Sciences",
    "Hogeschool voor de Kunsten Utrecht": "Hogeschool voor de Kunsten Utrecht",
    "Hogeschool Windesheim": "Windesheim",
    "HZ University of Applied Sciences": "HZ University of Applied Sciences",
    "Stenden Hogeschool": "NHL Stenden Hogeschool",
    "Van Hall Larenstein University of Applied Sciences": "Van Hall Larenstein University of Applied Sciences",
    "Zuyd Hogeschool": "Zuyd Hogeschool",
}

VTDT_TO_MODE = {1.0: "voltijd", 2.0: "deeltijd", 3.0: "duaal"}


def match_croho(programmes, croho):
    naam = croho["Naam opleiding voluit"].str.lower()
    inst = croho["Naam onderwijsinstelling"].str.lower()
    vorm = croho["Opleidingsvorm"].str.lower()
    rows, missing = [], []
    for _, p in programmes.iterrows():
        target = f'{p["study_programme_type"].lower().strip()} {p["study_programme_name"].lower().strip()}'
        mode = p["study_programme_length_type"].lower().strip()
        matches = pd.DataFrame()
        for school in SCHOOL_NAMES_CROHO.get(p["hogeschool"], []):
            m = croho[(naam == target) & inst.str.contains(school.lower(), regex=False) & (vorm == mode)]
            if not m.empty:
                matches = m
                break
        if matches.empty:
            missing.append(f'{p["programme_id"]} ({target}, {p["hogeschool"]})')
            continue
        code = int(matches.iloc[-1]["Opleidingscode"])
        start = pd.to_datetime(matches[matches["Opleidingscode"] == matches.iloc[-1]["Opleidingscode"]].iloc[0]["Datum begin opleiding"]).year
        if not 30000 <= code <= 40000:
            print(f"warning: bachelor {target} has CROHO code {code}, outside 30000-40000")
        rows.append({"programme_id": p["programme_id"], "hogeschool": p["hogeschool"],
                     "name": p["study_programme_name"], "study_mode": mode,
                     "croho_code": code, "datum_begin_opleiding": start})
    if missing:
        raise SystemExit("no CROHO match for:\n  " + "\n  ".join(missing))
    return pd.DataFrame(rows)


def main():
    con = duckdb.connect(str(DB))
    programmes = load_programmes(con)
    croho = con.execute("SELECT * FROM bronze.croho").df()
    hbo = con.execute("SELECT * FROM silver.hbo_monitor_en").df()
    vl = con.execute("SELECT code, label FROM bronze.hbo_value_labels WHERE variable = 'vschoo'").df()

    prog = match_croho(programmes, croho)

    school = dict(zip(vl["code"].astype(float), vl["label"]))
    hbo["hogeschool"] = hbo["vschoo"].astype(float).map(school).replace(SCHOOL_NAMES_HBO)
    hbo["crohosteek"] = pd.to_numeric(hbo["crohosteek"], errors="coerce").astype("Int64")
    hbo["vtdt_mode"] = hbo["vtdt"].astype(float).map(VTDT_TO_MODE)
    assert hbo["vtdt_mode"].notna().all(), "unexpected vtdt codes outside {1, 2, 3}"

    linked = hbo.merge(
        prog.rename(columns={"hogeschool": "hogeschool_prog"}),
        how="left",
        left_on=["crohosteek", "hogeschool", "vtdt_mode"],
        right_on=["croho_code", "hogeschool_prog", "study_mode"],
    ).drop(columns="hogeschool_prog")
    n_dup = len(linked) - len(hbo)
    assert n_dup == 0, f"expected 0 duplicate rows after merge, got {n_dup}"

    counts = linked.dropna(subset=["programme_id"]).groupby("programme_id").size()
    prog["n_hbo_respondents"] = prog["programme_id"].map(counts).fillna(0).astype(int)

    SILVER.mkdir(parents=True, exist_ok=True)
    GOLD.mkdir(parents=True, exist_ok=True)
    prog.to_parquet(SILVER / "programme_croho.parquet", index=False)
    linked.to_parquet(GOLD / "hbo_monitor_linked.parquet", index=False)
    prog.to_csv(OUTPUTS / "programme_croho.csv", index=False)
    linked.to_csv(OUTPUTS / "hbo_monitor_linked.csv", index=False)
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")
    con.execute("CREATE OR REPLACE TABLE silver.programme_croho AS SELECT * FROM prog")
    con.execute("CREATE OR REPLACE TABLE gold.hbo_monitor_linked AS SELECT * FROM linked")
    con.close()

    n_linked = int(linked["programme_id"].notna().sum())
    n_unlinked = len(linked) - n_linked
    print(f"silver.programme_croho: {len(prog)} programmes, {prog['croho_code'].nunique()} CROHO codes")
    print(f"gold.hbo_monitor_linked: {len(linked):,} rows x {linked.shape[1]} cols "
          f"(silver.hbo_monitor_en {len(hbo):,}; extra rows from double matches: {n_dup})")
    print(f"respondents linked on (croho, hogeschool, study_mode): {n_linked:,} / {len(linked):,} "
          f"({100 * n_linked / len(linked):.1f}%; {n_unlinked:,} unlinked due to study_mode not in curricula)")
    if n_unlinked:
        print("unlinked respondents by vtdt_mode:",
              linked.loc[linked["programme_id"].isna(), "vtdt_mode"].value_counts().to_dict())
    print(f"linked respondents with non-empty hwkz_en: "
          f"{linked.loc[linked['programme_id'].notna(), 'hwkz_en'].notna().sum():,}")
    print(f"programmes with >= 1 respondent: {(prog['n_hbo_respondents'] > 0).sum()} of {len(prog)}")
    print(prog.groupby("hogeschool")["n_hbo_respondents"].agg(["size", "sum"])
              .rename(columns={"size": "programmes", "sum": "respondents"}).to_string())


if __name__ == "__main__":
    main()
