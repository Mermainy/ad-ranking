"""Directly rank candidates sharing exact or compact titles."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from trials14 import OUT, WORK, Metric, duplicate, load, reorder


def lists(a, compact):
    if compact:
        title = a.t.str.replace("ё", "е").str.replace(r"[^a-zа-я0-9]", "", regex=True)
        a = a.assign(tid=pd.factorize(title)[0], t=title)
    x, mask = duplicate(a)
    g = pd.factorize(pd.MultiIndex.from_frame(a[["search_id", "tid"]]))[0]
    return x, mask, g


def fit_pairs(a, compact):
    x, mask, g = lists(a, compact)
    groups = a.target.groupby(g)
    use = mask & (groups.transform("max") > groups.transform("min")).to_numpy()
    idx = np.flatnonzero(use)
    idx = idx[np.argsort(g[idx], kind="stable")]
    lens = np.unique(g[idx], return_counts=True)[1]
    ds = lgb.Dataset(
        x.iloc[idx],
        label=a.target.to_numpy()[idx],
        group=lens,
        init_score=a.base.to_numpy()[idx],
    )
    model = lgb.train(
        {
            "objective": "lambdarank",
            "label_gain": [0, 1, 2, 3],
            "num_leaves": 7,
            "learning_rate": 0.05,
            "verbosity": -1,
            "num_threads": 4,
            "min_data_in_leaf": 40,
            "lambda_l2": 10,
        },
        ds,
        num_boost_round=80,
    )
    return model, lens


def main():
    rows = []
    for prev, f in [("early", "repeat"), ("repeat", "main")]:
        a = load(prev)
        v = load(f)
        m = Metric(v)
        b = v.base.to_numpy()
        base = m(b)
        for compact in [False, True]:
            model, lens = fit_pairs(a, compact)
            z, valid, vg = lists(v, compact)
            for n in (15, 40, 80):
                p = model.predict(z, raw_score=True, num_iteration=n, num_threads=4)
                for w in (0.15, 0.4, 0.8, 1.0):
                    s = reorder(b, vg, b + w * p * valid)
                    d = m(s) - base
                    np.save(WORK / f"pair_{f}_{compact}_{n}_{w}.npy", s - b)
                    rows.append(
                        [
                            f,
                            compact,
                            n,
                            w,
                            len(lens),
                            base.mean(),
                            base.mean() + d.mean(),
                            d.mean(),
                        ]
                    )
    table = pd.DataFrame(
        rows,
        columns=["fold", "compact", "trees", "alpha", "groups", "r8", "ndcg", "delta"],
    )
    table.to_csv(OUT / "pairs.csv", index=False)
    print(table.groupby(["compact", "trees", "alpha"]).delta.min().nlargest(5))


if __name__ == "__main__":
    main()
