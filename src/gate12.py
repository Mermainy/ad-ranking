"""Evaluate per-search expert weights learned on earlier held-out days."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from compare import paired
from experts12 import DEST, NAMES, WORK, Metric, action_weights

EXPERTS = ["base", "global", *NAMES]


def inputs(df, kind):
    g = pd.factorize(df.search_id, sort=False)[0]
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    seg = df.seg.to_numpy()[starts]
    cols = [np.ones(len(starts))]
    if kind != "static":
        cols.extend(np.eye(4)[seg].T)
    if kind == "dynamic":
        h = df.groupby(g, sort=False)
        cols.extend(
            [
                np.log1p(h.user_views_7d.max().fillna(0)) / 5,
                h.user_logcat_view_share_7d.max().fillna(0),
                np.log1p(h.user_item_views_7d.max().fillna(0)),
                np.exp(-h.user_item_hours_since_view.min().fillna(999) / 24),
                np.exp(-h.user_logcat_hours_since_view.min().fillna(999) / 48),
                np.log1p(h.size()) / 4,
                h.base.std().fillna(0),
            ]
        )
    x = np.column_stack(cols)
    z = df[EXPERTS].to_numpy(float)
    return g, starts, seg, x, z


def weights(x, w):
    return softmax(x @ w + np.array([2.0, 0, 0, 0, 0, 0]), axis=1)


def train_gate(data, y, reg):
    g, starts, _, x, z = data
    gain = action_weights(y, g) * (y > 0)
    total = np.add.reduceat(gain, starts)

    def objective(flat):
        mix = weights(x, flat.reshape(x.shape[1], -1))
        s = np.einsum("ij,ij->i", z, mix[g])
        s -= np.maximum.reduceat(s, starts)[g]
        e = np.exp(s)
        a = np.add.reduceat(e, starts)
        cost = (total * np.log(a)).sum() - gain @ s
        grad = total[g] * e / a[g] - gain
        d = np.add.reduceat(z * grad[:, None], starts, axis=0)
        jac = x.T @ (mix * (d - (d * mix).sum(1, keepdims=True)))
        return cost / len(x) + reg * (flat @ flat), jac.ravel() / len(
            x
        ) + 2 * reg * flat

    res = minimize(
        objective,
        np.zeros(x.shape[1] * len(EXPERTS)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 70},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(x.shape[1], -1)


def evaluate(prev, fold):
    train = pd.read_pickle(WORK / f"{prev}.pkl")
    df = pd.read_pickle(WORK / f"{fold}.pkl")
    assert train.day.max() < df.day.min()
    g, _starts, seg, _, z = inputs(df, "static")
    m = Metric(df)
    base = z[:, 0]
    ref = m(base)
    np.testing.assert_allclose(
        ref.mean(),
        0.3160069001248824 if fold == "repeat" else 0.30903131283689805,
        atol=1e-12,
        rtol=0,
    )
    scores = {}

    def add(name, s):
        scores[name] = m(s) - ref

    matched = z[np.arange(len(z)), 2 + seg[g]]
    for weight in (0.05, 0.15, 0.3, 1.0):
        for name, p in [("global", z[:, 1]), ("specialist", matched)]:
            add(f"{name}_{weight}", base + weight * (p - base))
        for i, name in enumerate(NAMES):
            add(
                f"only_{name}_{weight}",
                base + weight * (matched - base) * (seg[g] == i),
            )
    seen = df.user_item_views_7d.fillna(0).to_numpy() > 0
    actions = df.target.to_numpy() > 0
    details = []
    for boost in (-0.5, -0.2, 0.0, 0.2, 0.5, 1.0):
        rank = (
            pd.Series(base + boost * seen)
            .groupby(g)
            .rank(method="first", ascending=False)
            .to_numpy()
        )
        for flag in (True, False):
            mask = (seg[g] == 3) & (seen == flag) & actions
            details.append(
                [
                    boost,
                    flag,
                    mask.sum(),
                    (rank[mask] == 1).sum(),
                    (rank[mask] <= 10).sum(),
                ]
            )
    pd.DataFrame(
        details, columns=["boost", "seen", "actions", "first", "top10"]
    ).to_csv(DEST / f"{fold}_boost.csv", index=False)
    for boost in (-0.5, -0.2, 0.2, 0.5, 1.0):
        add(f"seen_{boost}", base + boost * seen)
    gates = []
    for kind in ("static", "segment", "dynamic"):
        a = inputs(train, kind)
        x = inputs(df, kind)[3]
        for reg in (0.0001, 0.001, 0.01):
            w = train_gate(a, train.target.to_numpy(float), reg)
            mix = weights(x, w)
            tag = f"{kind}_{reg}"
            blended = np.einsum("ij,ij->i", z, mix[g])
            add(tag, blended)
            for share in (0.1, 0.3):
                add(f"{tag}_share{share}", base + share * (blended - base))
            for i, name in enumerate(NAMES):
                gates.append([fold, tag, name, *mix[seg == i].mean(0)])
            print(fold, tag, scores[tag].mean(), flush=True)
    records = []
    for tag, d in scores.items():
        obs = ref + d
        records.append(
            [
                fold,
                tag,
                ref.mean(),
                obs.mean(),
                d.mean(),
                *((d[seg == i]).mean() for i in range(4)),
                ((ref == 0) & (obs > 0)).sum(),
                ((ref > 0) & (obs == 0)).sum(),
            ]
        )
    return records, gates, scores


def main():
    records = []
    gates = []
    scores = {}
    for prev, f in [("early", "repeat"), ("repeat", "main")]:
        r, g, scores[f] = evaluate(prev, f)
        records.extend(r)
        gates.extend(g)
    pd.DataFrame(gates, columns=["fold", "variant", "segment", *EXPERTS]).to_csv(
        DEST / "weights.csv", index=False
    )
    grid = pd.DataFrame(
        records,
        columns=["fold", "variant", "r8", "ndcg", "delta", *NAMES, "rescued", "lost"],
    )
    grid.to_csv(DEST / "grid.csv", index=False)
    table = grid.pivot(index="variant", columns="fold", values="delta")
    table["minimum"] = table.min(axis=1)
    print(table.nlargest(10, "minimum"))
    selected = []
    for pattern in [
        "dynamic_",
        "static_",
        "segment_",
        "specialist_",
        "global_",
        "only_",
        "seen_",
    ]:
        tag = table[table.index.str.startswith(pattern)].minimum.idxmax()
        for f, d in scores.items():
            selected.append([f, tag, *paired(d[tag])])
    pd.DataFrame(selected, columns=["fold", "variant", "delta", "low", "high"]).to_csv(
        DEST / "best.csv", index=False
    )


if __name__ == "__main__":
    main()
