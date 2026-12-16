"""Experiments for the third submission. Inputs are ordered by day and pair key."""

import json
import sys
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

from features import FOLDS, KEY, ROOT, connection
from improve import action_weights, data
from rank import evaluate

OUT = Path("artifacts/round3")
CATS = ["category", "location_id"]
# kind, depth, learning rate, trees, l2, feature sets
CONFIG = {
    "deep": ("action", 9, 0.07, 320, 8, ()),
    "shallow": ("action", 5, 0.10, 450, 3, ()),
    "split": ("split", 7, 0.08, 300, 3, ()),
    "lgb": ("lgb", 6, 0.055, 220, 15, ()),
    "past": ("action", 7, 0.08, 300, 3, ("past",)),
    "text": ("action", 7, 0.08, 300, 3, ("text",)),
    "all": ("action", 7, 0.08, 300, 3, ("past", "text")),
}


def matrix(fold, train, blocks):
    df = data(fold, train, keep_item_id=True)
    if blocks:
        db = connection()
        days = FOLDS[fold][0 if train else 1]
        for block in blocks:
            paths = [(ROOT / f"r3_{block}_{d}.parquet").as_posix() for d in days]
            where = "where eligible" if train else ""
            f = db.execute(
                f"select * exclude(eligible,day) from read_parquet({paths}) {where} order by day,search_id,item_id"
            ).df()
            assert np.array_equal(f.search_id.values, df.search_id.values)
            assert np.array_equal(f.item_id.values, df.item_id.values)
            cols = f.columns.difference(KEY)
            df[cols] = f[cols].astype("float32")
            del f
        db.close()
    return df


def train(fold, experiments, seeds):
    blocks = sorted({b for exp in experiments for b in CONFIG[exp][-1]})
    d = matrix(fold, True, blocks)
    g = pd.factorize(d.search_id, sort=False)[0]
    y = d.target.to_numpy()
    weights = action_weights(y, g)
    extra = {
        b: connection()
        .execute(
            f"select * exclude(eligible,day,search_id,item_id) from '{ROOT.as_posix()}/r3_{b}_0.parquet' limit 0"
        )
        .df()
        .columns.tolist()
        for b in blocks
    }
    excluded = set(KEY + ["target", "day", "eligible"])
    excluded.update(c for columns in extra.values() for c in columns)
    base = [k for k in d if k not in excluded]
    print("training", fold, d.shape, flush=True)
    for exp in experiments:
        kind, depth, lr, n, l2, use = CONFIG[exp]
        selected = {c for block in use for c in extra[block]}
        cols = base + [c for c in d if c in selected]
        folder = OUT / fold / exp
        folder.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            for task in ["any", "contact"] if kind == "split" else ["weighted"]:
                name = f"{seed}_{task}"
                label = (y == 3 if task == "contact" else y > 0).astype("int32")
                w = weights if task == "weighted" else np.ones(len(y))
                if kind == "lgb":
                    import lightgbm as lgb

                    ds = lgb.Dataset(
                        d[cols], label=label, weight=w, categorical_feature=CATS
                    )
                    model = lgb.train(
                        {
                            "objective": "binary",
                            "learning_rate": lr,
                            "num_leaves": 31,
                            "min_data_in_leaf": 250,
                            "lambda_l2": l2,
                            "bagging_fraction": 0.85,
                            "bagging_freq": 1,
                            "feature_fraction": 0.85,
                            "num_threads": 5,
                            "seed": seed,
                            "verbosity": -1,
                        },
                        ds,
                        num_boost_round=n,
                    )
                    model.save_model(str(folder / f"{name}.txt"))
                else:
                    model = cb.CatBoostClassifier(
                        task_type="GPU",
                        iterations=n,
                        learning_rate=lr,
                        depth=depth,
                        l2_leaf_reg=l2,
                        one_hot_max_size=50,
                        border_count=64,
                        random_seed=seed,
                        thread_count=5,
                        allow_writing_files=False,
                        verbose=100,
                    )
                    model.fit(d[cols], label, cat_features=CATS, sample_weight=w)
                    model.save_model(str(folder / f"{name}.cbm"))
                print("fit", exp, name, len(cols), flush=True)
        (folder / "features.json").write_text(json.dumps(cols, indent=2))


def raw_score(folder, seed, task, frame):
    model = cb.CatBoostClassifier().load_model(str(folder / f"{seed}_{task}.cbm"))
    return model.predict(frame, prediction_type="RawFormulaVal", thread_count=5)


def predict(fold, experiments, seeds):
    blocks = sorted({b for exp in experiments for b in CONFIG[exp][-1]})
    d = matrix(fold, False, blocks)
    for exp in experiments:
        folder = OUT / fold / exp
        kind = CONFIG[exp][0]
        cols = json.loads((folder / "features.json").read_text())
        x = d[cols]
        for seed in seeds:
            if kind == "lgb":
                import lightgbm as lgb

                s = lgb.Booster(
                    model_file=str(folder / f"{seed}_weighted.txt")
                ).predict(x, raw_score=True, num_threads=5)
            elif kind == "split":
                from scipy.special import expit

                s = np.log(
                    expit(raw_score(folder, seed, "any", x))
                    + 2 * expit(raw_score(folder, seed, "contact", x))
                )
            else:
                s = raw_score(folder, seed, "weighted", x)
            assert np.isfinite(s).all()
            np.save(folder / f"{seed}.npy", s)
            if fold != "final":
                sub = d[KEY + ["target", "day"]].copy()
                sub["score"] = s
                print(fold, exp, seed, evaluate(sub).ndcg_at_10.mean(), flush=True)
        del x


if __name__ == "__main__":
    fold, exps, *seeds = sys.argv[1:]
    names = exps.split(",")
    seeds = list(map(int, seeds)) or [42]
    train(fold, names, seeds)
    predict(fold, names, seeds)
