"""Out-of-time hard-negative weighting with a matched uniform control."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from compare import paired
from features import FOLDS
from rerank5 import prepare

DEST = Path("artifacts/round6")
MODES = ("uniform", "top3", "top10", "consensus", "disputed", "soft")


def weights(x, y, g, w, mode):
    if mode == "uniform":
        return w.copy()
    ranks = x[["pos_cat", "pos_attention", "pos_e5_product"]].to_numpy()
    pos = x.pos_r4.to_numpy()
    hard = {
        "top3": pos <= 3,
        "top10": pos <= 10,
        "consensus": ranks.max(axis=1) <= 10,
        "disputed": (ranks.min(axis=1) <= 5) & (ranks.max(axis=1) > 10),
        "soft": 1 / np.sqrt(pos),
    }[mode]
    neg = y == 0
    scaled = w * (1 + 2 * hard)
    target = np.bincount(g, weights=w * neg)
    mass = np.bincount(g, weights=scaled * neg)
    scale = np.divide(target, mass, out=np.ones_like(mass), where=mass > 0)
    return np.where(neg, scaled * scale[g], w)


def evaluate(train, test, info, fold):
    x, y, g, w, b = train
    vx, _, _, _, vb = test
    metric, base, top, _, days, day = info
    assert top.all() and x.columns.equals(vx.columns)
    np.testing.assert_allclose(metric(vb), base, atol=1e-12, rtol=0)
    results = {}
    for mode in MODES:
        wt = weights(x, y, g, w, mode)
        ds = lgb.Dataset(x, label=(y > 0).astype(int), weight=wt, init_score=b - 3)
        outputs = {30: [], 90: []}
        for seed in (42, 123, 777):
            model = lgb.train(
                {
                    "objective": "binary",
                    "num_leaves": 15,
                    "min_data_in_leaf": 150,
                    "lambda_l2": 12,
                    "learning_rate": 0.045,
                    "feature_fraction": 0.8,
                    "bagging_fraction": 0.85,
                    "bagging_freq": 1,
                    "seed": seed,
                    "verbosity": -1,
                    "num_threads": 4,
                },
                ds,
                num_boost_round=90,
            )
            for n, predictions in outputs.items():
                predictions.append(
                    model.predict(vx, raw_score=True, num_iteration=n, num_threads=4)
                )
        for n, preds in outputs.items():
            residual = np.mean(preds, axis=0)
            for alpha in (0.25, 0.5, 1.0):
                obs = metric(vb + alpha * residual)
                results[mode, n, alpha] = obs
        print(fold, mode, flush=True)
    rows = []
    for (mode, n, a), obs in results.items():
        control = results["uniform", n, a]
        rows.append(
            dict(
                fold=fold,
                mode=mode,
                trees=n,
                alpha=a,
                ndcg=obs.mean(),
                r4=base.mean(),
                delta=(obs - base).mean(),
                mining_gain=(obs - control).mean(),
                rescued=((base == 0) & (obs > 0)).sum(),
                lost=((base > 0) & (obs == 0)).sum(),
                **{f"day{d}": (obs - base)[day == d].mean() for d in days},
            )
        )
    return pd.DataFrame(rows), results, base


def main():
    FOLDS["early"] = ([0], [1])
    DEST.mkdir(exist_ok=True, parents=True)
    train, _ = prepare("early", np.inf)
    saved = {}
    frames = []
    for prev, fold in [("early", "repeat"), ("repeat", "main")]:
        assert max(FOLDS[prev][1]) < min(FOLDS[fold][1])
        test, info = prepare(fold, np.inf)
        df, scores, base = evaluate(train, test, info, fold)
        frames.append(df)
        saved[fold] = (scores, base)
        train = test
    table = pd.concat(frames, ignore_index=True)
    grid = (
        table[table["mode"] != "uniform"]
        .groupby(["mode", "trees", "alpha"])
        .delta.min()
    )
    best = grid.idxmax()
    for fold, (scores, base) in saved.items():
        obs = scores[best]
        for name, ref in [("r4", base), ("control", scores["uniform", *best[1:]])]:
            mask = (
                (table.fold == fold)
                & (table["mode"] == best[0])
                & (table.trees == best[1])
                & (table.alpha == best[2])
            )
            table.loc[mask, [name + "_low", name + "_high"]] = paired(obs - ref)[1:]
    table.to_csv(DEST / "mining.csv", index=False)
    print(table.dropna(subset=["r4_low"]).to_string(index=False))


if __name__ == "__main__":
    main()
