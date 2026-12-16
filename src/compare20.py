"""Evaluate the graph against exposure and popularity controls."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from compare import paired
from compare4 import Metric
from features import KEY, ROOT
from graph20 import OUT, WORK
from improve import action_weights
from trials14 import common, load


def data(f):
    a = load(f)
    x = pd.read_pickle(WORK / f"{f}.pkl")
    for col in KEY:
        np.testing.assert_array_equal(a[col], x[col])
    return a, pd.concat([common(a), x.drop(columns=KEY)], axis=1)


def fit(a, x, cols):
    y = a.target.to_numpy(float)
    g = pd.factorize(a.search_id, sort=False)[0]
    train = lgb.Dataset(
        x[cols],
        label=y > 0,
        weight=action_weights(y, g),
        init_score=a.score.to_numpy() - 3,
    )
    model = lgb.train(
        {
            "objective": "binary",
            "num_threads": 4,
            "num_leaves": 10,
            "learning_rate": 0.05,
            "min_data_in_leaf": 60,
            "lambda_l2": 10,
            "verbosity": -1,
        },
        train,
        num_boost_round=90,
    )
    return model


def run(prev, f, gap=False):
    a, x = data(prev)
    b, z = data(f)
    if gap:
        from cache13 import paths
        from features import connection
        from graph20 import graph

        assert f == "main"
        b = b[b.day == 4].reset_index(drop=True)
        with connection() as db:
            past = db.execute(
                f"select search_id,item_id,t,target from read_parquet({paths([0])})"
            ).df()
        z = pd.concat(
            [common(b)]
            + [graph(past, b, k).add_prefix(k + "_") for k in ["item_id", "t"]],
            axis=1,
        )
    assert a.day.max() < b.day.min()
    metric = Metric(b)
    rows = []
    diffs = {}
    bases = {
        "R8": b.base.to_numpy(),
        "R14": np.load(ROOT / "loss18" / f"leader_{f}.npy"),
    }
    if gap:
        bases["R14"] = bases["R14"][load(f).day.to_numpy() == 4]
    refs = {tag: metric(base) for tag, base in bases.items()}
    plain = [c for c in x if "_seen_" not in c and "_all_" not in c]
    item = [c for c in x if c.startswith("item_id_all_")]
    title = [c for c in x if c.startswith("t_all_")]
    seen = [c for c in x if "_seen_" in c]
    active = (z[seen].max(axis=1) > 0).groupby(b.search_id).transform("max").to_numpy()
    print(f, "personal coverage", active[~b.search_id.duplicated()].mean(), flush=True)
    controls = {}
    for mode, extra in [
        ("control", []),
        ("item", item),
        ("title", title),
        ("both", item + title),
        ("personal", seen),
        ("full", item + title + seen),
    ]:
        if gap and mode not in ["control", "both"]:
            continue
        cols = plain + extra
        model = fit(a, x, cols)
        print(
            f,
            mode,
            "graph splits",
            model.feature_importance()[len(plain) :].sum(),
            flush=True,
        )
        for n in [25, 90]:
            raw = model.predict(z[cols], num_iteration=n, raw_score=True, num_threads=4)
            if mode == "control":
                controls[n] = raw
            options = {"whole": raw}
            if extra:
                options["difference"] = raw - controls[n]
            if mode in ["personal", "full"]:
                options["viewed_only"] = (raw - controls[n]) * active
            for kind, p in options.items():
                for w in [0.1, 0.3, 0.7]:
                    for tag, base in bases.items():
                        key = (tag, mode, n, kind, w)
                        d = metric(base + w * p) - refs[tag]
                        diffs[key] = d
                        ctrl = (
                            diffs[tag, "control", n, "whole", w]
                            if kind == "whole"
                            else np.zeros_like(d)
                        )
                        rows.append(
                            [
                                *key,
                                refs[tag].mean() + d.mean(),
                                d.mean(),
                                (d - ctrl).mean(),
                                (d > 0).sum(),
                                (d < 0).sum(),
                            ]
                        )
    groups = b.drop_duplicates("search_id")
    delta = diffs["R14", "both", 90, "difference", 0.1]
    by_day = pd.DataFrame({"day": groups.day.to_numpy(), "delta": delta})
    by_day.groupby("day").delta.agg(["size", "mean"]).to_csv(
        OUT / ("gap.csv" if gap else f"{f}.csv")
    )
    return pd.DataFrame(
        rows,
        columns=[
            "base",
            "model",
            "trees",
            "kind",
            "weight",
            "ndcg",
            "delta",
            "vs_control",
            "wins",
            "losses",
        ],
    ), diffs


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    early, _ = run("early", "repeat")
    main, deltas = run("repeat", "main")
    keys = ["base", "model", "trees", "kind", "weight"]
    table = early.merge(
        main, on=keys, suffixes=("_repeat", "_main"), validate="one_to_one"
    )
    table.to_csv(OUT / "grid.csv", index=False)
    table["criterion"] = table[["delta_repeat", "vs_control_repeat"]].min(axis=1)
    pick = table.loc[table.groupby(["base", "model"]).criterion.idxmax()].copy()
    pick[["low", "high"]] = [paired(deltas[tuple(r)])[1:] for r in pick[keys].values]
    pick.to_csv(OUT / "transfer.csv", index=False)
    print(
        pick[
            keys + ["delta_repeat", "delta_main", "vs_control_main", "low", "high"]
        ].to_string(index=False)
    )
