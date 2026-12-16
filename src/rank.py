"""Train a single experiment or a sequence of ablations."""

import argparse
import json
import time
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

from features import FOLDS, KEY, ROOT, B, D, E, connection

PARAMS = {
    "loss_function": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
    "iterations": 100,
    "learning_rate": 0.1,
    "depth": 6,
    "random_seed": 42,
    "thread_count": 6,
    "allow_writing_files": False,
    "verbose": 25,
    "one_hot_max_size": 50,
}


def load(fold, days, variant, train):
    db = connection()
    frames = []
    for day in days:
        extra = (
            ", COLUMNS('^user_'),price_vs_user_logcat_median_7d"
            if variant >= "C"
            else ""
        )
        cols = B + (D if variant >= "D" else [])
        df = db.execute(f"""select search_id,item_id,target,day,{",".join(cols)}{extra}
           from '{ROOT.as_posix()}/day{day}.parquet' order by search_id,item_id""").df()
        if variant >= "E":
            df[E] = np.load(ROOT / f"{fold}_lex{day}.npy")
        if variant >= "F":
            df["e5"] = np.load(ROOT / f"e5_{day}.npy")
        if train:
            # Constant-label groups have no pairwise preference.
            g = df.groupby("search_id", sort=False).target
            df = df[g.transform("max") != g.transform("min")].copy()
            df = df.drop(columns="item_id")
        for c in df.columns:
            if c not in KEY and not (variant == "A" and c == "pctr"):
                df[c] = df[c].astype(
                    "int32" if c in ("category", "location_id") else "float32"
                )
        frames.append(df)
    db.close()
    return pd.concat(frames, ignore_index=True)


def pool(df, train):
    cols = [c for c in df if c not in KEY + ["target", "day"]]
    groups = pd.factorize(df.search_id, sort=False)[0]
    assert (np.diff(groups) >= 0).all()
    return cb.Pool(
        df[cols],
        label=df.target if train else None,
        group_id=groups,
        cat_features=["category", "location_id"],
        thread_count=6,
    )


def evaluate(pred):
    # Input sorted by search_id and lexical item_id within each day.
    group = pd.factorize(pred.search_id, sort=False)[0]
    starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    assert len(starts) == group.max() + 1
    pos = np.arange(len(group)) - starts[group] + 1
    y = pred.target.to_numpy(dtype=float)
    discount = (pos <= 10) / np.log2(1 + pos)

    def dcg(score):
        order = np.lexsort((np.arange(len(group)), -score, group))
        return np.add.reduceat(y[order] * discount, starts)

    ideal = dcg(y)
    valid = ideal > 0
    out = pred.iloc[starts[valid]][["search_id", "day"]].copy()
    out["ndcg_at_10"] = dcg(pred.score.to_numpy())[valid] / ideal[valid]
    return out


def run(fold, variant):
    train, valid = FOLDS[fold]
    dst = Path("artifacts") / fold / variant
    dst.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    if variant != "A":
        p = pool(load(fold, train, variant, True), True)
        print(fold, variant, p.shape, flush=True)
        model = cb.CatBoostRanker(**PARAMS)
        model.fit(p)
        del p
        model.save_model(str(dst / "rank.cbm"))
    fitted = time.perf_counter()
    df = load(fold, valid, variant, False)
    pred = df[KEY + ["day", "target"]].copy()
    pred["score"] = (
        df.pctr if variant == "A" else model.predict(pool(df, False), thread_count=6)
    )
    assert np.isfinite(pred.score).all()
    elapsed = time.perf_counter()
    pred.to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    log = {
        "train": train,
        "valid": valid,
        "train_seconds": fitted - start,
        "predict_seconds": elapsed - fitted,
        "catboost": cb.__version__,
        "params": PARAMS if variant != "A" else {},
        "features": model.feature_names_ if variant != "A" else ["pctr"],
    }
    if fold != "final":
        result = evaluate(pred)
        result.to_csv(dst / "ndcg.csv.gz", index=False)
        log.update(ndcg=result.ndcg_at_10.mean(), queries=len(result))
        print(fold, variant, log["ndcg"], len(result), flush=True)
    (dst / "metrics.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", choices=list(FOLDS))
    parser.add_argument("variants")
    args = parser.parse_args()
    for variant in args.variants:
        run(args.fold, variant)
