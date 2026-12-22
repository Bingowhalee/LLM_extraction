"""
Step 14: relate the coverage of a graduate's job by the programme to the job-programme match the graduate reports.

Run: python pipeline/alignment/14_match_regression.py   (after step 12)

1. Outcome: n_haso, 1 = good or sufficient, 0 = moderate or poor.
2. Coverage = share of the specialist groups in the job text that the programme teaches, split into the programme mean
   (between) and the deviation from it (within).
3. Logistic regression with a random intercept per programme, controlling for domain and the number of groups in both
   texts; maximum likelihood, Gauss-Hermite quadrature.
4. Versions: those of step 13, institution fixed effects, and survey weights.

Output (outputs/alignment/): match_regression.csv (odds ratios per 10 percentage points), match_by_coverage.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
alignment = import_module("pipeline.alignment.13_alignment")
DB, OUT = alignment.DB, alignment.OUT
Q = 25                                      # quadrature points


def fit(y, X, cluster, weights=None):
    """Random-intercept logistic regression; returns coefficients, standard errors and the random-intercept SD."""
    w = np.ones(len(y)) if weights is None else weights
    ids = np.unique(cluster, return_inverse=True)[1]
    nodes, node_w = np.polynomial.hermite_e.hermegauss(Q)
    log_nw = np.log(node_w / node_w.sum())
    sign = 2 * y - 1

    def nll_grad(par):
        beta, sd = par[:-1], np.exp(par[-1])
        eta = (X @ beta)[:, None] + sd * nodes                        # graduates x nodes
        ll = np.zeros((ids.max() + 1, Q))
        np.add.at(ll, ids, -np.logaddexp(0, -sign[:, None] * eta) * w[:, None])
        joint = ll + log_nw
        total = logsumexp(joint, axis=1)
        post = np.exp(joint - total[:, None])                         # weight of each node per programme
        resid = (y[:, None] - expit(eta)) * w[:, None] * post[ids]
        return -total.sum(), -np.append(X.T @ resid.sum(axis=1), sd * (resid @ nodes).sum())

    res = minimize(nll_grad, np.append(np.zeros(X.shape[1]), np.log(0.5)), jac=True, method="BFGS",
                   options={"gtol": 1e-4, "maxiter": 1000})
    h, k = 1e-4, len(res.x)
    hess = np.array([(nll_grad(res.x + h * e)[1] - nll_grad(res.x - h * e)[1]) / (2 * h) for e in np.eye(k)])
    se = np.sqrt(np.diag(np.linalg.inv((hess + hess.T) / 2)))
    return res.x[:-1], se[:-1], np.exp(res.x[-1]), -res.fun


def coverage(jobs, progs, preds, preds_supply, unit):
    """Per graduate: number of groups in the job text and in the programme text, and the share taught."""
    J, S = alignment.matrix(jobs, preds, unit), alignment.matrix(progs, preds_supply, unit)
    S.index = progs["programme_id"]
    own = S.loc[jobs["programme_id"]].to_numpy()
    J = J.to_numpy()
    n = J.sum(axis=1)
    return pd.DataFrame({"n_job": n, "n_programme": own.sum(axis=1),
                         "coverage": np.divide((J * own).sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0)})


def model(d, extra=(), weights=None):
    """Fit the model on the rows of d; terms per 10 percentage points of coverage."""
    d = d.dropna(subset=["match", "coverage"]).copy()
    d["between"] = d.groupby("programme_id")["coverage"].transform("mean")
    d["within"] = d["coverage"] - d["between"]
    parts = [d[["within", "between"]] * 10, d[["n_job", "n_programme"]]]
    parts += [pd.get_dummies(d[c].astype(str), prefix=c, drop_first=True) for c in ("domain", *extra)]
    X = pd.concat(parts, axis=1).astype(float)
    X = X.loc[:, X.std() > 0]
    centred = (X - X.mean()).assign(intercept=1.0)
    w = None if weights is None else (d[weights] / d[weights].mean()).to_numpy()
    b, se, sd, ll = fit(d["match"].to_numpy(float), centred.to_numpy(), d["programme_id"].to_numpy(), w)
    out = pd.DataFrame({"term": centred.columns, "b": b, "se": se}).set_index("term")
    return d, centred, out, sd, ll


def main():
    jobs, progs, preds, preds_zs, _, levels = alignment.load()
    progs = progs[progs["programme_id"].isin(jobs["programme_id"])]
    jobs = jobs[jobs["programme_id"].isin(progs["programme_id"])].reset_index(drop=True)
    with duckdb.connect(str(DB), read_only=True) as con:
        info = con.execute("""SELECT 'hwkz.' || CAST(CAST(casenum AS BIGINT) AS VARCHAR) AS text_id, hogeschool,
                                     CASE n_haso WHEN 1 THEN 1 WHEN 2 THEN 0 END AS match
                              FROM gold.hbo_monitor_linked""").df()
    jobs = jobs.merge(info, on="text_id", how="left", validate="1:1")
    spec = levels[levels["specialist"]]
    groups = dict(zip(spec["l3_uri"], spec["l3_uri"]))
    level2 = dict(zip(spec["l3_uri"], spec["level_2"]))
    no_dot0 = {u: u for u in spec.loc[~spec["dot0"], "l3_uri"]}
    versions = {"main": (groups, preds, {}), "zeroshot_supply": (groups, preds_zs, {}), "level2": (level2, preds, {}),
                "no_dot0": (no_dot0, preds, {}), "institution_effects": (groups, preds, {"extra": ("hogeschool",)}),
                "survey_weights": (groups, preds, {"weights": "wf"})}
    rows = []
    for version, (unit, supply, kwargs) in versions.items():
        data = pd.concat([jobs, coverage(jobs, progs, preds, supply, unit)], axis=1)
        d, X, est, sd, ll = model(data, **kwargs)
        for term in ("within", "between"):
            b, se = est.loc[term, "b"], est.loc[term, "se"]
            rows.append({"version": version, "term": term, "graduates": len(d), "programmes": d["programme_id"].nunique(),
                         "odds_ratio_10pp": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se),
                         "p": 2 * norm.sf(abs(b / se)), "sd_programme": sd,
                         "icc": sd ** 2 / (sd ** 2 + np.pi ** 2 / 3)})
        if version == "main":
            bins = pd.cut(d["coverage"], [-0.01, 0, 0.5, 0.999, 1], labels=["0", "0-0.5", "0.5-1", "1"])
            by = d.groupby(bins, observed=True)["match"].agg(graduates="size", share_good_match="mean")
            print(f"{len(d)} graduates in {d['programme_id'].nunique()} programmes; good match {d['match'].mean():.1%}; "
                  f"mean coverage {d['coverage'].mean():.2f}\n\n{by.round(3)}\n")
            by.round(3).reset_index().to_csv(OUT / "match_by_coverage.csv", index=False)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "match_regression.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
