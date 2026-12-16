"""Restrict a centered language correction to individual cross-script pairs."""

import pandas as pd

from audit10 import script
from compare import paired
from rank10 import DEST, Metric, data, fit


def masks(x):
    return {"opposite": x.cross.to_numpy(), "bilingual": (x.cross | x.mixed).to_numpy()}


def adjust(raw, g, mask):
    return (raw - pd.Series(raw).groupby(g).transform("mean").to_numpy()) * mask


def main():
    train = data("early")
    results = []
    scores = {}
    for f in ["repeat", "main"]:
        test = data(f)
        df, g, b, _, x = test
        metric = Metric(df)
        base = metric(b)
        for mode in ["control", "dictionary", "full"]:
            for n, pred in zip([20, 60, 120], fit(train, test, mode, [20, 60, 120])):
                for gate, mask in masks(x).items():
                    correction = adjust(pred, g, mask)
                    for w in [0.15, 0.35, 0.7, 1.0]:
                        d = metric(b + w * correction) - base
                        scores[f, mode, n, gate, w] = d
                        results.append(
                            [
                                f,
                                mode,
                                n,
                                gate,
                                w,
                                base.mean(),
                                base.mean() + d.mean(),
                                d.mean(),
                                (d - scores[f, "control", n, gate, w]).mean(),
                            ]
                        )
        train = test
        print(f, flush=True)
    table = pd.DataFrame(
        results,
        columns=[
            "fold",
            "mode",
            "trees",
            "gate",
            "weight",
            "r8",
            "ndcg",
            "delta",
            "vs_control",
        ],
    )
    table.to_csv(DEST / "targeted.csv", index=False)
    grid = (
        table[table["mode"] != "control"]
        .groupby(["mode", "trees", "gate", "weight"])[["delta", "vs_control"]]
        .min()
        .sort_values("delta", ascending=False)
    )
    print(grid.head())
    eligible = grid[(grid.delta > 0) & (grid.vs_control > 0)]
    selection = eligible if len(eligible) else grid
    key = selection.index[0]
    segments = []
    for f in ["repeat", "main"]:
        print(f, key, paired(scores[f, *key]))
        df = pd.read_pickle(DEST.parent / "work" / "lang10" / f"{f}.pkl")
        df["hit"] = (
            df.groupby("search_id", sort=False).base.rank(
                ascending=False, method="first"
            )
            <= 10
        )
        a = df[df.target > 0]
        segments.append(
            a.groupby([script(a.q), script(a.t)])
            .hit.agg(["size", "sum", "mean"])
            .assign(fold=f)
        )
    pd.concat(segments).rename_axis(["query", "title"]).to_csv(DEST / "hits.csv")


if __name__ == "__main__":
    main()
