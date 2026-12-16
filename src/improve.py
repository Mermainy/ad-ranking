"""Round 2. Compare independent objectives using exactly the same validation rows."""

import argparse
import json
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

from features import FOLDS, KEY, ROOT, connection
from rank import PARAMS, evaluate, load

OUT = Path("artifacts/round2")


def data(fold, train, variant="plus", keep_item_id=False):
    frames = []
    db = connection()
    for day in FOLDS[fold][0 if train else 1]:
        df = load(fold, [day], "E" if variant == "base" else "F", False)
        if variant != "base":
            x = db.execute(
                f"select * from '{ROOT.as_posix()}/extra{day}.parquet' order by search_id,item_id"
            ).df()
            assert x[KEY].equals(df[KEY])
            df = pd.concat([df, x.drop(columns=KEY).astype("float32")], axis=1)
            del x
            g = df.groupby("search_id", sort=False)
            for c in ["tfidf", "word_share", "e5", "stem_share", "rarity"]:
                df[c + "_gap"] = df[c] - g[c].transform("max")
                df[c + "_rank"] = g[c].rank(pct=True).astype("float32")
        if train:
            target = df.groupby("search_id", sort=False).target
            df = df[target.transform("max") != target.transform("min")]
            if not keep_item_id:
                df = df.drop(columns="item_id")
        frames.append(df)
    db.close()
    return pd.concat(frames, ignore_index=True)


def action_weights(y, groups):
    """Triple contact weights and normalize each training group by IDCG@10."""
    idx = np.lexsort((-y, groups))
    start = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    pos = np.arange(len(y)) - start[groups] + 1
    ideal = np.add.reduceat(y[idx] * (pos <= 10) / np.log2(1 + pos), start)
    if (ideal <= 0).any():
        raise ValueError("Training groups must contain an action")
    return np.maximum(y, 1) / ideal[groups]


def train_one(fold, kind, variant, seed, n, depth, more=()):
    df = data(fold, True, variant)
    cols = [c for c in df if c not in KEY + ["target", "day"]]
    groups = pd.factorize(df.search_id, sort=False)[0]
    assert (np.diff(groups) >= 0).all()
    y = df.target.to_numpy()
    params = dict(PARAMS, random_seed=seed, iterations=n, depth=depth, thread_count=6)
    cat = ["category", "location_id"]
    kwargs = {"group_id": groups, "cat_features": cat, "thread_count": 4}
    if kind == "soft":
        params.update(
            loss_function="QuerySoftMax",
            learning_rate=0.13,
            task_type="GPU",
            border_count=64,
        )
        y = y / np.bincount(groups, weights=y)[groups]
    elif kind == "point":
        params.update(
            loss_function="Logloss",
            learning_rate=0.08,
            task_type="GPU",
            border_count=64,
            verbose=50,
        )
        kwargs.pop("group_id")
        kwargs["weight"] = action_weights(y, groups)
        y = (y > 0).astype("int32")
    elif kind != "yeti":
        raise ValueError(kind)
    p = cb.Pool(df[cols], label=y, **kwargs)
    print(fold, kind, variant, p.shape, flush=True)
    del df
    models = []
    for current in [seed, *more]:
        params.update(random_seed=current)
        name = f"{kind}_{variant}_{current}_{depth}"
        dst = OUT / fold / name
        dst.mkdir(parents=True, exist_ok=True)
        model = (cb.CatBoostClassifier if kind == "point" else cb.CatBoostRanker)(
            **params
        )
        model.fit(p)
        model.save_model(str(dst / "model.cbm"))
        (dst / "spec.json").write_text(
            json.dumps({"params": params, "cols": cols}, indent=2)
        )
        models.append((model, name, dst))
    del p
    test = data(fold, False, variant)
    for model, name, dst in models:
        predict(fold, variant, name, n, model, dst, test, bool(more))


def predict(fold, variant, name, n, model, dst, df, last_only=False):
    cols = model.feature_names_
    cat = ["category", "location_id"]
    kw = (
        {"prediction_type": "RawFormulaVal"}
        if isinstance(model, cb.CatBoostClassifier)
        else {}
    )
    pred = df[KEY + ["day", "target"]].copy()
    p = cb.Pool(df[cols], cat_features=cat, thread_count=4)
    del df
    if fold == "final" or last_only:
        stream = [model.predict(p, thread_count=5, **kw)]
    else:
        stream = model.staged_predict(p, eval_period=50, thread_count=5, **kw)
    results = []
    for i, score in enumerate(stream, 1):
        tree = n if fold == "final" or last_only else min(i * 50, n)
        pred["score"] = score
        assert np.isfinite(score).all()
        np.save(dst / f"{tree}.npy", score)
        if fold != "final":
            obs = evaluate(pred)
            value = obs.ndcg_at_10.mean()
            print(name, tree, value, flush=True)
            results.append([tree, value])
    pd.DataFrame(results, columns=["trees", "ndcg"]).to_csv(
        dst / "curve.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold")
    parser.add_argument("kind")
    parser.add_argument("variant", choices=["plus", "base"])
    parser.add_argument("n", type=int)
    parser.add_argument("depth", type=int)
    parser.add_argument("seed", type=int, nargs="*", default=[42])
    a = parser.parse_args()
    train_one(a.fold, a.kind, a.variant, a.seed[0], a.n, a.depth, a.seed[1:])
