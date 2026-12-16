"""Audit selected R10 on the original R8 lists."""

import numpy as np
import pandas as pd

from audit10 import DEST, script
from compare import paired
from compare4 import Metric
from final10 import correction
from rank10 import data


def main():
    train = data("early")
    parts = []
    results = []
    for f in ["repeat", "main"]:
        test = data(f)
        df, g, b, _, _ = test
        s = b + correction(train, test)
        m = Metric(df)
        old = m(b)
        obs = m(s)
        results.append([f, len(obs), old.mean(), obs.mean(), *paired(obs - old)])
        df["r8"] = pd.Series(b).groupby(g).rank(ascending=False, method="first") <= 10
        df["r10"] = pd.Series(s).groupby(g).rank(ascending=False, method="first") <= 10
        a = df[df.target > 0]
        parts.append(
            a.groupby([script(a.q), script(a.t)])
            .agg(actions=("target", "size"), r8=("r8", "sum"), r10=("r10", "sum"))
            .assign(fold=f)
        )
        train = test
    seg = pd.concat(parts).rename_axis(["query", "title"]).reset_index()
    seg.to_csv(DEST / "coverage.csv", index=False)
    print(seg.groupby(["query", "title"])[["actions", "r8", "r10"]].sum())
    report = pd.DataFrame(
        results, columns=["fold", "groups", "r8", "r10", "delta", "low", "high"]
    )
    expected = pd.read_csv(DEST / "targeted.csv").query(
        "mode=='dictionary' and trees==120 and gate=='bilingual' and weight==0.15"
    )
    np.testing.assert_allclose(report.r10, expected.ndcg, rtol=0, atol=1e-12)
    report.to_csv(DEST / "selected.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
