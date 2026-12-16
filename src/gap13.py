"""Hold R8 fixed and restrict R13 popularity statistics to day zero."""

import pandas as pd

from cache13 import OUT, WORK, build
from compare import paired
from rank13 import Metric, features, train


def main():
    build("main", gap_check=True)
    a = pd.read_pickle(WORK / "repeat.pkl")
    tr = features(a)
    results = []
    for f in ["main", "gap4"]:
        v = pd.read_pickle(WORK / f"{f}.pkl")
        v = v[v.day == 4].reset_index(drop=True)
        va = features(v)
        m = Metric(v)
        b = v.base.to_numpy()
        obs = m(b)
        for k in ["control", "history"]:
            n, raw = next(train(a, v, tr, va, k))
            assert n == 25
            d = m(b + 0.3 * raw) - obs
            results.append(
                [
                    f,
                    k,
                    len(d),
                    (v.item_n > 0).mean(),
                    (v.pair_n > 0).mean(),
                    obs.mean(),
                    *paired(d),
                ]
            )
    table = pd.DataFrame(
        results,
        columns=[
            "source",
            "model",
            "groups",
            "item",
            "pair",
            "base",
            "delta",
            "low",
            "high",
        ],
    )
    table.to_csv(OUT / "gap.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
