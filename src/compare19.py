"""Evaluate the extra score and the effect of replacing one R8 seed."""

import numpy as np
import pandas as pd

from audit10 import CACHE
from compare import paired
from compare4 import Metric
from data19 import WORK
from features import ROOT
from heads8 import CACHE as OLD

OUT = ROOT.parent / "round19"


def evaluate(f):
    df = pd.read_pickle(CACHE / f"{f}.pkl")
    metric = Metric(df)
    orig = np.load(OLD / f"{f}_42_4.npy").astype(float)
    records = []
    deltas = {}
    for tag, b in [
        ("R8", df.base.to_numpy()),
        ("R14", np.load(ROOT / "loss18" / f"leader_{f}.npy")),
    ]:
        ref = metric(b)
        for name in ["original", "frozen", "random", "hard"]:
            p = np.load(WORK / f"{f}_{name}.npy").astype(float)
            standalone = metric(p).mean()
            for mode in ["add", "update"]:
                for w in [0.05 / 3, 0.05, 0.1, 0.2]:
                    pred = b + w * (p if mode == "add" else p - orig)
                    d = metric(pred) - ref
                    deltas[tag, name, mode, w] = d
                    records.append(
                        [
                            tag,
                            name,
                            mode,
                            w,
                            f,
                            standalone,
                            ref.mean(),
                            ref.mean() + d.mean(),
                            d.mean(),
                            (d > 0).sum(),
                            (d < 0).sum(),
                        ]
                    )
    return pd.DataFrame(
        records,
        columns=[
            "base",
            "model",
            "mode",
            "weight",
            "fold",
            "alone",
            "reference",
            "ndcg",
            "delta",
            "wins",
            "losses",
        ],
    ), deltas


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    early, _ = evaluate("repeat")
    main, deltas = evaluate("main")
    keys = ["base", "model", "mode", "weight"]
    grid = early.merge(
        main, on=keys, suffixes=("_repeat", "_main"), validate="one_to_one"
    )
    grid.to_csv(OUT / "grid.csv", index=False)
    grid = grid[grid.model != "original"]
    best = grid.loc[grid.groupby(["base", "model"]).delta_repeat.idxmax()].copy()
    intervals = [paired(deltas[tuple(row)])[1:] for row in best[keys].values]
    best[["low_main", "high_main"]] = intervals
    best.to_csv(OUT / "transfer.csv", index=False)
    print(
        best[keys + ["delta_repeat", "delta_main", "low_main", "high_main"]].to_string(
            index=False
        )
    )
    print(
        grid.groupby(["base", "model"]).apply(
            lambda x: x[["delta_repeat", "delta_main"]].min(axis=1).max(),
            include_groups=False,
        )
    )
