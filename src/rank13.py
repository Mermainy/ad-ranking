"""Out-of-time residual models for R8 and restricted winner selection."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from cache13 import OUT, WORK
from compare import paired
from compare4 import Metric
from improve import action_weights


def features(a):
    g = pd.factorize(a.search_id, sort=False)[0]
    by = a.groupby(g, sort=False)
    b = a.base - by.base.transform("mean")
    x = pd.DataFrame(
        {
            "score": b,
            "rank": by.base.rank(ascending=False, method="first"),
            "cat": a.category,
            "price": a.price_delta,
            "p": a.pctr,
            "sim": a.e5,
            "age": np.log1p(a.item_age_days),
        }
    )
    p = a.pctr
    order = np.lexsort((a.pctr_rank.to_numpy(), g))
    sorted_p = p.iloc[order]
    shifted = sorted_p.groupby(g[order], sort=False)
    q = by.pctr
    med = q.transform("median")
    x1 = pd.DataFrame(
        {
            "rank_delta": x["rank"] - a.pctr_rank,
            "p_rank": a.pctr_rank,
            "above": shifted.shift(1).reindex(a.index) - p,
            "below": p - shifted.shift(-1).reindex(a.index),
            "ties": a.groupby(["search_id", "pctr"]).base.transform("size"),
            "relative": p - med,
            "gap": p - q.transform("max"),
            "median": med,
            "z": (p - q.transform("mean")) / (q.transform("std") + 0.001),
            "price_p": a.price_delta * (p - med),
            "high": (p > 0.18).groupby(g).transform("mean"),
            "divergence": p - q.transform("mean") - 0.1 * b,
        }
    )
    gap = a.price_vs_user_logcat_median_7d
    dist = gap.abs()
    focus = a.user_logcat_view_share_7d.fillna(0)
    count = a.user_logcat_views_7d.fillna(0)
    h = a.user_logcat_hours_since_view.fillna(168)
    scale = by.log_price.transform("std").fillna(0.5).clip(0.15, 2)
    x2 = pd.DataFrame(
        {
            "dist": dist,
            "gap": gap,
            "premium": gap.clip(lower=0),
            "discount": (-gap).clip(lower=0),
            "near": dist.groupby(g).rank(pct=True),
            "width": scale,
            "relative": gap / scale,
            "count": count,
            "focus": focus,
            "hours": h,
            "confidence": focus * np.log1p(count) * np.exp(-h / 48),
            "budget": a.user_logcat_median_view_price_7d,
            "seen": a.user_item_views_7d,
            "typical": gap.groupby(g).transform("median"),
        }
    )
    for k in (0.15, 0.35, 0.7):
        x2[f"band{k}"] = np.exp(-0.5 * (gap / k) ** 2)
        x2[f"mass{k}"] = (dist < k).groupby(g).transform("mean")
    x4 = {}
    for prefix in ("item", "pair", "query", "cat"):
        n = a[prefix + "_n"]
        x4[prefix + "_n"] = n
        x4[prefix + "_lag"] = a[prefix + "_age"]
        x4[prefix + "_recent"] = a[prefix + "_recent"] / (n + 1)
        x4[prefix + "_rate"] = (a[prefix + "_ra"] + 0.1) / (a[prefix + "_recent"] + 5)
        x4[prefix + "_diff"] = p - a[prefix + "_p"]
        for col, prior in [("a", 0.02), ("c", 0.0005)]:
            x4[prefix + "_" + col] = (a[prefix + "_" + col] + 10 * prior) / (n + 10)
    x4["lift"] = x4["item_a"] - x4["cat_a"]
    return (
        g,
        x,
        {
            "control": x,
            "pctr": pd.concat([x, x1], axis=1),
            "budget": pd.concat([x, x2], axis=1),
            "winner": pd.concat([x, x1, x2.add_prefix("u_")], axis=1),
            "history": pd.concat([x, pd.DataFrame(x4)], axis=1),
        },
    )


def pick(base, ranks, score, g):
    # Promote just one item from the old top five, leaving other items in order.
    result = base.copy()
    order = np.lexsort((ranks, -score, g))
    winners = order[np.r_[True, np.diff(g[order]) != 0]]
    assert (ranks[winners] <= 5).all()
    result[winners] = np.max(base) + 1
    return result


def train(a, v, tr, va, kind):
    g, x, blocks = tr
    _, _u, vblocks = va
    y = a.target.to_numpy(float)
    w = action_weights(y, g)
    keep = np.ones(len(a), bool)
    if kind == "winner":
        keep = x["rank"].to_numpy() <= 5
        keep &= np.bincount(g, weights=(y > 0) * keep)[g] > 0
    if kind == "budget":
        keep = a.user_logcat_median_view_price_7d.notna().to_numpy()
    ds = lgb.Dataset(
        blocks[kind].loc[keep],
        label=(y[keep] > 0).astype(int),
        weight=w[keep],
        init_score=x.score.to_numpy()[keep] - (1.6 if kind == "winner" else 3),
    )
    model = lgb.train(
        {
            "objective": "binary",
            "num_leaves": 10,
            "learning_rate": 0.055,
            "min_data_in_leaf": 60 if kind == "winner" else 150,
            "lambda_l2": 12,
            "seed": 42,
            "num_threads": 4,
            "verbosity": -1,
        },
        ds,
        num_boost_round=100,
    )
    for n in (25, 100):
        raw = model.predict(
            vblocks[kind], raw_score=True, num_iteration=n, num_threads=4
        )
        yield n, raw


def evaluate(prev, fold):
    a, v = [pd.read_pickle(WORK / f"{k}.pkl") for k in (prev, fold)]
    assert a.day.max() < v.day.min()
    tr, va = features(a), features(v)
    g, x, _ = va
    base = v.base.to_numpy()
    rank = x["rank"].to_numpy()
    m = Metric(v)
    ref = m(base)
    np.testing.assert_allclose(
        ref.mean(),
        0.3160069001248824 if fold == "repeat" else 0.30903131283689805,
        atol=1e-12,
        rtol=0,
    )
    scores = {}
    for kind in ("control", "pctr", "budget", "winner", "history"):
        for n, raw in train(a, v, tr, va, kind):
            if kind == "budget":
                raw[~v.user_logcat_median_view_price_7d.notna().to_numpy()] = 0
            for w in (0.1, 0.3, 0.6, 1.0):
                s = base + w * raw
                if kind == "winner":
                    s = pick(base, rank, np.where(rank <= 5, s, -np.inf), g)
                scores[kind, n, w] = m(s) - ref
                if kind == "history":
                    centered = (
                        raw - pd.Series(raw).groupby(g).transform("mean").to_numpy()
                    )
                    scores["repeated", n, w] = (
                        m(base + w * centered * (v.item_n.to_numpy() > 0)) - ref
                    )
        print(fold, kind, flush=True)
    return ref, scores


def report(results, prefix):
    rows = []
    for f, (ref, scores) in results.items():
        for (k, n, w), d in scores.items():
            obs = ref + d
            rows.append(
                [
                    f,
                    k,
                    n,
                    w,
                    ref.mean(),
                    obs.mean(),
                    d.mean(),
                    (d > 0).sum(),
                    (d < 0).sum(),
                    ((ref == 0) & (obs > 0)).sum(),
                    ((ref > 0) & (obs == 0)).sum(),
                ]
            )
    keys = ["kind", "steps", "weight"]
    grid = pd.DataFrame(
        rows,
        columns=[
            "fold",
            *keys,
            "r8",
            "ndcg",
            "delta",
            "wins",
            "losses",
            "rescued",
            "lost",
        ],
    )
    grid.to_csv(OUT / f"{prefix}_grid.csv", index=False)
    records = []
    for kind, part in grid.groupby("kind"):
        k = part.groupby(keys).delta.min().idxmax()
        for f, (_, scores) in results.items():
            row = (
                part[(part.fold == f) & (part[keys] == list(k)).all(axis=1)]
                .iloc[0]
                .to_dict()
            )
            row["low"], row["high"] = paired(scores[k])[1:]
            records.append(row)
    summary = pd.DataFrame(records)
    summary.to_csv(OUT / f"{prefix}_best.csv", index=False)
    print(summary[["fold", *keys, "delta", "low", "high"]].to_string(index=False))


if __name__ == "__main__":
    report(
        {f: evaluate(p, f) for p, f in [("early", "repeat"), ("repeat", "main")]},
        "trees",
    )
