"""Temporal stacking. Train a combiner on day 2 only, score days 3 and 4."""

import catboost as cb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from compare import paired
from compare4 import OUT, context, load_scores, members
from improve import action_weights


def meta(fold):
    x, metric, cat, ref, obs, check = context(fold)
    frame = pd.DataFrame({"cat": cat, "sets": 4 * ref - 3 * cat})
    for key in [
        "attention",
        "transformer",
        "attn_mix",
        "full",
        "text_attn",
        "text_trans",
    ]:
        for epoch in [4, 8]:
            frame[f"{key}_{epoch}"] = load_scores(fold, members(key), epoch)
    g = pd.factorize(x.search_id, sort=False)[0]
    means = frame.groupby(g, sort=False).transform("mean")
    sd = frame.groupby(g, sort=False).transform("std").fillna(0)
    centered = frame - means
    normalized = centered / (sd + 0.03)
    extended = pd.concat(
        [
            frame,
            normalized.add_suffix("_z"),
            sd.add_suffix("_sd"),
            frame.groupby(g, sort=False).rank(pct=True).add_suffix("_rank"),
        ],
        axis=1,
    )
    return centered, normalized, extended, x, g, metric, obs, check


def fit_linear(z, y, g, reg):
    cuts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    gain = action_weights(y, g) * (y > 0)
    total = np.add.reduceat(gain, cuts)
    z = np.ascontiguousarray(z, dtype=float)

    def objective(w):
        s = np.einsum("ij,j->i", z, w)
        s -= np.maximum.reduceat(s, cuts)[g]
        e = np.exp(s)
        a = np.add.reduceat(e, cuts)
        grad = total[g] * e / a[g] - gain
        cost = (total * np.log(a)).sum() - (gain * s).sum()
        return cost / len(cuts) + reg * (w @ w), np.einsum("ij,i->j", z, grad) / len(
            cuts
        ) + 2 * reg * w

    return minimize(
        objective,
        np.zeros(z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * z.shape[1],
        options={"maxiter": 100},
    ).x


def main():
    a, b, c, tr, g, _, _, _ = meta("repeat")
    x, z, d, va, _, metric, obs, check = meta("main")
    assert tr.day.max() < va.day.min()
    y = tr.target.to_numpy()
    results = []

    def record(name, s):
        v = metric(np.asarray(s))
        delta = v - obs
        results.append(
            [
                name,
                v.mean(),
                *paired(delta),
                delta[check.day == 3].mean(),
                delta[check.day == 4].mean(),
            ]
        )
        print(name, v.mean(), flush=True)

    for label, train, test in [("center", a, x), ("scale", b, z)]:
        for reg in (0.0001, 0.001, 0.01, 0.1):
            weights = fit_linear(train, y, g, reg)
            record(f"{label}_{reg}", test.to_numpy() @ weights)
    for depth in (3, 5, 7):
        model = cb.CatBoostClassifier(
            iterations=200,
            depth=depth,
            learning_rate=0.08,
            l2_leaf_reg=6,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
            random_seed=42,
        )
        model.fit(c, (y > 0).astype("int32"), sample_weight=action_weights(y, g))
        for i, p in enumerate(
            model.staged_predict(
                d, prediction_type="RawFormulaVal", eval_period=50, thread_count=4
            ),
            1,
        ):
            record(f"cat_{depth}_{i * 50}", p)
    pd.DataFrame(
        results,
        columns=["model", "ndcg", "delta", "low", "high", "delta_day3", "delta_day4"],
    ).to_csv(OUT / "stacking.csv", index=False)


if __name__ == "__main__":
    main()
