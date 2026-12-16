"""Evaluate winner promotion after historical scoring, with fixed R8 inputs."""

import numpy as np
import pandas as pd

from final10 import correction
from rank10 import data
from rank13 import OUT, WORK, Metric, features, paired, pick, train


def main():
    rows = []
    for prev, f in [("early", "repeat"), ("repeat", "main")]:
        a, v = [pd.read_pickle(WORK / f"{k}.pkl") for k in (prev, f)]
        tr, va = features(a), features(v)
        g = va[0]
        m = Metric(v)
        hist = 0.3 * next(train(a, v, tr, va, "history"))[1]
        winner = 0.3 * next(train(a, v, tr, va, "winner"))[1]
        lang = correction(data(prev), data(f))
        for tag, b in [("R8", v.base.to_numpy()), ("R10", v.base.to_numpy() + lang)]:
            s = b + hist
            r = pd.Series(s).groupby(g).rank(ascending=False, method="first").to_numpy()
            p = pick(s, r, np.where(r <= 5, s + winner, -np.inf), g)
            before = m(b)
            for name, obs in [("history", m(s)), ("both", m(p))]:
                rows.append(
                    [tag, f, name, before.mean(), obs.mean(), *paired(obs - before)]
                )
    table = pd.DataFrame(
        rows, columns=["base", "fold", "mode", "before", "ndcg", "delta", "low", "high"]
    )
    table.to_csv(OUT / "combined.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
