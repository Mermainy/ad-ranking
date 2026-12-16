"""Compare a pre-defined mean of three raw classifier scores against the submitted E."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare import paired
from features import FOLDS, KEY, ROOT, connection
from improve import OUT
from rank import evaluate
from submit import submit

SEEDS = [42, 123, 777]


def candidates(fold):
    db = connection()
    paths = [(ROOT / f"day{d}.parquet").as_posix() for d in FOLDS[fold][1]]
    rows = db.execute(f"""select search_id,item_id,day,target,category from read_parquet({paths})
    order by day,search_id,item_id""").df()
    assert not rows.duplicated(KEY).any()
    db.close()
    return rows


def ensemble(fold, rows):
    values = []
    for seed in SEEDS:
        values.append(np.load(OUT / fold / f"point_plus_{seed}_7/300.npy"))
    assert all(len(s) == len(rows) and np.isfinite(s).all() for s in values)
    return dict(
        zip([str(s) for s in SEEDS] + ["mean"], values + [np.mean(values, axis=0)])
    )


def report():
    results = []
    for fold in ["main", "repeat"]:
        rows = candidates(fold)
        old = (
            pd.read_csv(Path("artifacts") / fold / "E" / "ndcg.csv.gz")
            .set_index("search_id")
            .ndcg_at_10
        )
        scores = ensemble(fold, rows)
        for k, score in scores.items():
            rows["score"] = score
            obs = evaluate(rows).set_index("search_id")
            assert obs.index.is_unique and set(obs.index) == set(old.index)
            obs["E"] = old
            obs["delta"] = obs.ndcg_at_10 - obs.E
            if k == "mean":
                obs.to_csv(OUT / fold / "ndcg.csv.gz")
                obs["category"] = (
                    rows.drop_duplicates("search_id").set_index("search_id").category
                )
                print(obs.groupby("day")[["ndcg_at_10", "E", "delta"]].mean())
                print("category 27", obs[obs.category == 27].delta.mean())
                print(
                    "misses", int((obs.E == 0).sum()), int((obs.ndcg_at_10 == 0).sum())
                )
                rows.to_csv(
                    OUT / fold / "scores.csv.gz",
                    index=False,
                    compression={"method": "gzip", "compresslevel": 1},
                )
            results.append(
                [
                    fold,
                    k,
                    len(obs),
                    obs.E.mean(),
                    obs.ndcg_at_10.mean(),
                    *paired(obs.delta.to_numpy()),
                ]
            )
    table = pd.DataFrame(
        results, columns=["split", "seed", "n", "E", "score", "delta", "low", "high"]
    )
    table.to_csv(OUT / "validation.csv", index=False)
    print(table.to_string(index=False))


def package():
    report_df = pd.read_csv(OUT / "validation.csv")
    chosen = report_df[report_df.seed == "mean"]
    assert (
        set(chosen.split) == {"main", "repeat"}
        and (chosen.delta > 0.003).all()
        and (chosen.low > 0).all()
    )
    rows = candidates("final")[KEY].copy()
    rows["score"] = ensemble("final", rows)["mean"]
    dst = OUT / "final" / "mean"
    dst.mkdir(parents=True, exist_ok=True)
    rows.to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    submit("mean", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if args.package:
        package()
    else:
        report()
