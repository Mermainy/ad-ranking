"""Evaluate a second-stage CatBoost reranker restricted to R4's first 20 items."""

from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

from compare import paired
from compare4 import OLD, OUT, SEEDS, Metric, load_scores, members
from features import FOLDS, KEY
from improve import action_weights
from third import matrix

DEST = Path("artifacts/round5")


def prepare(fold, limit=20):
    df = matrix(fold, False, ["past", "text"])
    keep = (df.groupby("search_id", sort=False).target.transform("max") > 0).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    s = pd.DataFrame(
        {
            "cat": np.mean(
                [
                    np.load(OLD / fold / "all" / f"{seed}.npy")[keep].astype(float)
                    for seed in SEEDS
                ],
                axis=0,
            )
        }
    )
    for k in ("attention", "e5_product"):
        pred = load_scores(fold, members(k), 8)
        s[k] = pred[keep] if fold == "early" else pred
    s["r4"] = 0.375 * s.cat + 0.3125 * (s.attention + s.e5_product)
    g = pd.factorize(df.search_id, sort=False)[0]
    ranks = s.groupby(g).rank(ascending=False, method="first")
    top = (ranks.r4 <= limit).to_numpy()
    metric = Metric(df)
    base = metric(s.r4.to_numpy())
    if fold != "early":
        saved = pd.read_csv(OUT / fold / "best.csv.gz")
        np.testing.assert_array_equal(saved.search_id, df.search_id.drop_duplicates())
        np.testing.assert_allclose(base, saved.candidate, rtol=0, atol=1e-12)
    z = s.loc[top]
    by = z.groupby(g[top])
    centered = z - by.transform("mean")
    feat = pd.concat(
        [
            df.loc[top].drop(
                columns=KEY + ["target", "day", "eligible"], errors="ignore"
            ),
            centered.add_prefix("center_"),
            ranks.loc[top].add_prefix("pos_"),
            (z - by.transform("max")).add_prefix("gap_"),
            by.transform("std").add_prefix("sd_"),
            ranks.loc[top].std(axis=1).rename("disagreement"),
        ],
        axis=1,
    )
    y = df.target.to_numpy(float)
    tr = (feat, y[top], g[top], action_weights(y, g)[top], centered.r4.to_numpy())
    print(fold, len(base), feat.shape, base.mean(), flush=True)
    return tr, (
        metric,
        base,
        top,
        -ranks.r4.to_numpy(),
        df.day.drop_duplicates().astype(int).tolist(),
        df.day.to_numpy()[np.r_[True, np.diff(g) != 0]],
    )


def rerank(original, top, values):
    # Tail ranks are <= -21. Preserve original R4 order on tied second-stage scores.
    result = original.copy()
    idx = np.flatnonzero(top)
    order = np.lexsort((-original[idx], -values))
    result[idx[order]] = 1 - np.arange(len(idx)) / len(idx)
    return result


def experiment(train, test, info, fold):
    x, y, g, w, b = train
    vx, _, _, _, vb = test
    metric, base, top, original, days, day = info
    assert x.columns.equals(vx.columns)
    rows = []
    for kind in ("residual", "standalone"):
        residual = kind == "residual"
        pool = cb.Pool(
            x,
            label=(y > 0).astype(int),
            weight=w,
            group_id=g,
            baseline=b - 3 if residual else None,
        )
        model = cb.CatBoostClassifier(
            iterations=160,
            depth=5,
            learning_rate=0.055,
            l2_leaf_reg=12,
            random_seed=42,
            thread_count=5,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(pool)
        for trees in (40, 80, 160):
            raw = model.predict(
                vx, prediction_type="RawFormulaVal", ntree_end=trees, thread_count=5
            )
            for weight in (0.25, 0.5, 1.0):
                value = (
                    vb + weight * raw if residual else (1 - weight) * vb + weight * raw
                )
                obs = metric(rerank(original, top, value))
                delta = obs - base
                rows.append(
                    dict(
                        fold=fold,
                        kind=kind,
                        trees=trees,
                        weight=weight,
                        r4=base.mean(),
                        ndcg=obs.mean(),
                        delta=delta.mean(),
                        rescued=((base == 0) & (obs > 0)).sum(),
                        lost=((base > 0) & (obs == 0)).sum(),
                        misses=(obs == 0).sum(),
                        **{f"day{d}": delta[day == d].mean() for d in days},
                    )
                )
                if residual and trees in (40, 80) and weight == 0.5:
                    rows[-1]["low"], rows[-1]["high"] = paired(delta)[1:]
    return pd.DataFrame(rows)


def main():
    FOLDS["early"] = ([0], [1])
    DEST.mkdir(exist_ok=True, parents=True)
    train, _ = prepare("early")
    results = []
    for prev, fold in [("early", "repeat"), ("repeat", "main")]:
        assert max(FOLDS[prev][1]) < min(FOLDS[fold][1])
        test, info = prepare(fold)
        result = experiment(train, test, info, fold)
        print(result.nlargest(2, "delta").to_string(index=False), flush=True)
        results.append(result)
        train = test
    pd.concat(results).to_csv(DEST / "rerank.csv", index=False)


if __name__ == "__main__":
    main()
