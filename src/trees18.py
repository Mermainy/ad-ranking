"""Direct ranking objectives with the 107 R3 features."""

import json

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd

from audit10 import CACHE
from compare4 import OLD, Metric
from features import FOLDS, KEY, ROOT
from improve import action_weights
from rank import PARAMS
from third import CATS, matrix

WORK = ROOT / "loss18"
OUT = ROOT.parent / "round18"
FOLDS18 = ("repeat", "main")


def frames(f):
    train, valid = FOLDS[f]
    assert max(train) < min(valid)
    tr = matrix(f, True, ["past", "text"])
    v = matrix(f, False, ["past", "text"])
    v = v[v.groupby("search_id", sort=False).target.transform("max") > 0].reset_index(
        drop=True
    )
    ref = pd.read_pickle(CACHE / f"{f}.pkl")
    for k in KEY + ["target"]:
        np.testing.assert_array_equal(ref[k], v[k])
    assert not tr.search_id.isin(v.search_id).any()
    return tr, v


def save(f, name, step, p, metric):
    assert np.isfinite(p).all()
    np.save(WORK / f"{f}_{name}_{step}.npy", p)
    print(f, name, step, round(metric(p).mean(), 7), flush=True)


def run(f):
    tr, v = frames(f)
    cols = json.loads((OLD / f / "all/features.json").read_text())
    assert len(cols) == 107
    g = pd.factorize(tr.search_id, sort=False)[0]
    lens = np.bincount(g)
    y = tr.target.to_numpy(float)
    metric = Metric(v)
    x, vx = tr[cols], v[cols]
    for name in ["lambda", "binary"]:
        weight = None if name == "lambda" else action_weights(y, g)
        ds = lgb.Dataset(
            x,
            label=y if weight is None else y > 0,
            weight=weight,
            group=lens,
            categorical_feature=CATS,
        )
        model = lgb.train(
            {
                "objective": "lambdarank" if name == "lambda" else "binary",
                "label_gain": [0, 1, 2, 3],
                "lambdarank_truncation_level": 10,
                "learning_rate": 0.055,
                "num_leaves": 25,
                "min_data_in_leaf": 100,
                "lambda_l2": 8,
                "num_threads": 5,
                "seed": 42,
                "verbosity": -1,
            },
            ds,
            num_boost_round=200,
        )
        for step in (60, 120, 200):
            save(
                f,
                name,
                step,
                model.predict(vx, num_iteration=step, raw_score=True, num_threads=5),
                metric,
            )
    for name, objective in [
        ("yeti", PARAMS["loss_function"] + ";permutations=3"),
    ]:
        model = cb.CatBoostRanker(
            **{
                **PARAMS,
                "iterations": 150,
                "loss_function": objective,
                "verbose": 50,
                "border_count": 64,
                "thread_count": 5,
            }
        )
        model.fit(x, y, group_id=g, cat_features=CATS)
        for step in (50, 100, 150):
            save(
                f, name, step, model.predict(vx, ntree_end=step, thread_count=5), metric
            )


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    for f in FOLDS18:
        run(f)
