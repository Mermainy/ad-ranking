"""Evaluate language corrections using time-separated R8 predictions."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from audit10 import CACHE, DEST, script
from compare import paired
from compare4 import Metric
from improve import action_weights
from lang10 import COLS


def data(fold):
    df = pd.read_pickle(CACHE / f"{fold}.pkl")
    z = pd.DataFrame(np.load(CACHE / f"{fold}.npy"), columns=COLS)
    assert len(z) == len(df)
    g = pd.factorize(df.search_id, sort=False)[0]
    by = df.base.groupby(g)
    base = df.base.to_numpy()
    control = pd.DataFrame(
        {
            "score": df.base - by.transform("mean"),
            "rank": by.rank(ascending=False, method="first"),
            "qlen": df.q.str.len(),
            "tlen": df.t.str.len(),
            "raw": z.raw,
        }
    )
    q = script(df.q)
    t = script(df.t)
    z["cross"] = ((q == "ru") & (t == "lat")) | ((q == "lat") & (t == "ru"))
    z["mixed"] = (q == "mix") | (t == "mix")
    z["latin"] = t == "lat"
    extra = z[["canonical", "phonetic", "numbers", "fuzzy_brand", "links"]]
    rel = extra - extra.groupby(g).transform("mean")
    feat = pd.concat([control, z.drop(columns="raw"), rel.add_suffix("_gap")], axis=1)
    return df, g, base, control, feat


def fit(train, test, mode, n):
    df, g, _b, c, x = train
    vx = test[4]
    if mode == "control":
        x = c
        vx = test[3]
    if mode == "dictionary":
        x = x.drop(columns=["links", "support", "links_gap"])
        vx = vx[x.columns]
    y = df.target.to_numpy(float)
    ds = lgb.Dataset(
        x,
        label=(y > 0).astype(int),
        weight=action_weights(y, g),
        init_score=c.score.to_numpy() - 3,
    )
    pred = []
    for seed in [42, 123, 777]:
        model = lgb.train(
            {
                "objective": "binary",
                "num_leaves": 10,
                "min_data_in_leaf": 100,
                "lambda_l2": 12,
                "learning_rate": 0.05,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "num_threads": 4,
                "seed": seed,
                "verbosity": -1,
            },
            ds,
            num_boost_round=max(n),
        )
        pred.append(
            [
                model.predict(vx, num_iteration=k, raw_score=True, num_threads=4)
                for k in n
            ]
        )
    return np.mean(pred, axis=0)


def evaluate(train, test, fold):
    df, g, b, _, x = test
    metric = Metric(df)
    base = metric(b)
    expected = 0.3160069001248824 if fold == "repeat" else 0.30903131283689805
    np.testing.assert_allclose(base.mean(), expected, atol=1e-12, rtol=0)
    active = (x.cross | x.mixed).groupby(g).transform("max").to_numpy()
    stats = []
    deltas = {}
    for mode in ["control", "dictionary", "full"]:
        for n, raw in zip([20, 60, 120], fit(train, test, mode, [20, 60, 120])):
            for gate in ["all", "mixed"]:
                for w in [0.15, 0.35, 0.7, 1.0]:
                    obs = metric(b + w * raw * (active if gate == "mixed" else 1))
                    d = obs - base
                    deltas[mode, n, gate, w] = d
                    stats.append(
                        {
                            "fold": fold,
                            "mode": mode,
                            "trees": n,
                            "gate": gate,
                            "weight": w,
                            "r8": base.mean(),
                            "ndcg": obs.mean(),
                            "delta": d.mean(),
                            "vs_control": (d - deltas["control", n, gate, w]).mean(),
                            "rescued": ((obs > 0) & (base == 0)).sum(),
                            "lost": ((obs == 0) & (base > 0)).sum(),
                        }
                    )
        print(fold, mode, flush=True)
    return pd.DataFrame(stats), deltas


def main():
    train = data("early")
    results = []
    scores = {}
    for f in ["repeat", "main"]:
        test = data(f)
        table, scores[f] = evaluate(train, test, f)
        results.append(table)
        train = test
    grid = pd.concat(results, ignore_index=True)
    grid.to_csv(DEST / "grid.csv", index=False)
    keys = ["mode", "trees", "gate", "weight"]
    summary = (
        grid.groupby(keys)[["delta", "vs_control"]]
        .min()
        .sort_values("delta", ascending=False)
    )
    print(summary.head())
    choices = summary.loc[(summary.vs_control > 0) & (summary.delta > 0)]
    best = (
        choices
        if len(choices)
        else summary[summary.index.get_level_values("mode") != "control"]
    ).index[0]
    rows = []
    for f, values in scores.items():
        row = (
            grid[(grid.fold == f) & (grid[keys] == list(best)).all(axis=1)]
            .iloc[0]
            .to_dict()
        )
        row["low"], row["high"] = paired(values[best])[1:]
        rows.append(row)
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv(DEST / "best.csv", index=False)


if __name__ == "__main__":
    main()
