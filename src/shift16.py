"""Cross-fitted domain classification at search level and time weighting."""

import functools
import operator

import lightgbm as lgb
import numpy as np
import pandas as pd

from audit10 import CACHE
from cache13 import FOLDS, ROOT, WORK, connection, paths
from compare4 import Metric
from improve import action_weights
from third import matrix

OUT = ROOT.parent / "round14-17"


def groups():
    db = connection()
    df = db.execute(f"""select search_id,day,any_value(category) cat,count(*) n,
        avg(pctr) p,min(pctr) lo,max(pctr) hi,stddev_pop(pctr) sd,
        avg(log_price) price,stddev_pop(log_price) price_sd,
        max(user_history_present) hist,max(user_views_7d) views,max(user_item_views_7d) seen,
        avg(item_age_days) age,avg(length(t)) title,any_value(length(q)) query_len,
        count(distinct t) titles from read_parquet({paths(functools.reduce(operator.iadd, FOLDS["final"], []))}) group by search_id,day order by day,search_id""").df()
    db.close()
    assert df.search_id.is_unique
    return df


def shift(df, fold):
    tr, va = FOLDS[fold]
    a = df[df.day.isin(tr + va)].reset_index(drop=True)
    y = a.day.isin(va).to_numpy().astype(int)
    x = a.drop(columns=["day", "search_id"])
    parts = np.random.default_rng(42).permutation(len(x)) % 4
    pred = np.zeros(len(y))
    importance = []
    for i in range(4):
        mask = parts != i
        model = lgb.train(
            {
                "objective": "binary",
                "num_threads": 4,
                "num_leaves": 15,
                "learning_rate": 0.07,
                "verbosity": -1,
            },
            lgb.Dataset(x[mask], label=y[mask]),
            num_boost_round=80,
        )
        pred[~mask] = model.predict(x[~mask], num_threads=4)
        importance.append(model.feature_importance("gain"))
    pos = y.sum()
    auc = (pd.Series(pred).rank()[y == 1].sum() - pos * (pos + 1) / 2) / (
        pos * (len(y) - pos)
    )
    gain = np.mean(importance, axis=0)
    print(fold, auc, x.columns[gain.argsort()[-3:]], flush=True)
    weights = np.clip(pred / (1 - pred) * (len(y) - pos) / pos, 0.25, 4)
    return pd.Series(weights, index=a.search_id), pd.DataFrame(
        {"fold": fold, "auc": auc, "feature": x.columns, "gain": gain / gain.sum()}
    )


def run(fold, weights):
    a = matrix(fold, True, ["past", "text"])
    v = matrix(fold, False, ["past", "text"])
    v = v[v.groupby("search_id", sort=False).target.transform("max") > 0].reset_index(
        drop=True
    )
    ref = pd.read_pickle(CACHE / f"{fold}.pkl")
    for k in ["search_id", "item_id", "target"]:
        np.testing.assert_array_equal(v[k], ref[k])
    cols = [
        c for c in a if c not in ("search_id", "item_id", "target", "day", "eligible")
    ]
    m = Metric(v)
    b = ref.base.to_numpy()
    base = m(b)
    y = a.target.to_numpy(float)
    w = action_weights(y, pd.factorize(a.search_id, sort=False)[0])
    age = a.day.max() - a.day.to_numpy()
    out = []
    for kind, adj in [
        ("uniform", np.ones(len(a))),
        ("recency", 0.5**age),
        ("last", 1.0 * (age == 0)),
        ("domain", a.search_id.map(weights).to_numpy()),
    ]:
        assert np.isfinite(adj).all()
        keep = adj > 0
        ds = lgb.Dataset(
            a.loc[keep, cols],
            label=(y[keep] > 0).astype(int),
            weight=(w * adj / adj[keep].mean())[keep],
        )
        model = lgb.train(
            {
                "objective": "binary",
                "num_threads": 5,
                "num_leaves": 20,
                "learning_rate": 0.065,
                "verbosity": -1,
                "min_data_in_leaf": 100,
                "lambda_l2": 8,
            },
            ds,
            num_boost_round=130,
        )
        p = model.predict(v[cols], raw_score=True, num_threads=5)
        for alpha in (0.05, 0.15, 0.3, 1.0):
            d = m(b + alpha * (p - b)) - base
            np.save(WORK / f"shift_{fold}_{kind}_{alpha}.npy", d)
            out.append(
                [fold, kind, alpha, base.mean(), base.mean() + d.mean(), d.mean()]
            )
        print(fold, kind, out[-1][-2], flush=True)
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df = groups()
    shifts = {f: shift(df, f) for f in ["final", "repeat", "main"]}
    pd.concat([s[1] for s in shifts.values()]).to_csv(OUT / "domain.csv", index=False)
    results = []
    for f in ["repeat", "main"]:
        results.extend(run(f, shifts[f][0]))
    pd.DataFrame(
        results, columns=["fold", "kind", "alpha", "r8", "ndcg", "delta"]
    ).to_csv(OUT / "shift.csv", index=False)
