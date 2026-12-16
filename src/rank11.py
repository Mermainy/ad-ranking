"""Intent rules versus learned residuals on two time splits."""

import numpy as np
import pandas as pd

from audit10 import CACHE
from compare import paired
from compare4 import Metric
from intent11 import COLS
from rank10 import data, fit
from target10 import adjust

DEST = CACHE.parent.parent / "round11"


def load(fold):
    df, g, b, c, _ = data(fold)
    z = pd.DataFrame(np.load(CACHE / f"intent_{fold}.npy"), columns=COLS)
    assert len(z) == len(df)
    return df, g, b, c, pd.concat([c, z], axis=1)


def variants(train, test):
    _, g, _, _, x = test
    protected = (x.seeks_special > 0) | (x.wants_broken > 0) | (x.wants_copy > 0)
    conflict = (x.conflict > 0) & ~protected
    role = (x.wrong_role + x.broken + x.replica > 0) & ~protected
    yield ("rule_role", 0, "role"), -role.to_numpy(dtype=float)
    yield ("rule_conflict", 0, "conflict"), -conflict.to_numpy(dtype=float)
    yield (
        ("rule_exact", 0, "all"),
        x.clean_exact.to_numpy() * 0.3 - conflict.to_numpy(dtype=float),
    )
    for mode in ["control", "intent"]:
        for n, raw in zip([20, 60, 120], fit(train, test, mode, [20, 60, 120])):
            for gate, mask in [
                ("all", True),
                ("conflict", conflict),
                ("role", role),
                ("product", (x["product"] > 1) & ~protected),
            ]:
                yield (mode, n, gate), adjust(raw, g, mask)


def main():
    DEST.mkdir(exist_ok=True)
    records = []
    saved = {}
    train = load("early")
    for f in ["repeat", "main"]:
        test = load(f)
        df, g, b, _c, x = test
        m = Metric(df)
        base = m(b)
        np.testing.assert_allclose(
            base.mean(),
            0.3160069001248824 if f == "repeat" else 0.30903131283689805,
            atol=1e-12,
            rtol=0,
        )
        saved[f] = (base, x, g, {})
        for (mode, n, gate), raw in variants(train, test):
            for w in [0.1, 0.25, 0.5, 1.0]:
                pred = m(b + w * np.asarray(raw))
                d = pred - base
                saved[f][3][mode, n, gate, w] = d
                ctrl = saved[f][3].get(("control", n, gate, w), 0)
                records.append(
                    [
                        f,
                        mode,
                        n,
                        gate,
                        w,
                        base.mean(),
                        pred.mean(),
                        d.mean(),
                        (d - ctrl).mean(),
                        ((base == 0) & (pred > 0)).sum(),
                        ((base > 0) & (pred == 0)).sum(),
                    ]
                )
        train = test
        print(f, flush=True)
    keys = ["mode", "trees", "gate", "weight"]
    grid = pd.DataFrame(
        records,
        columns=["fold", *keys, "r8", "ndcg", "delta", "vs_control", "rescued", "lost"],
    )
    grid.to_csv(DEST / "grid.csv", index=False)
    agg = (
        grid.groupby(keys)[["delta", "vs_control"]]
        .min()
        .sort_values("delta", ascending=False)
    )
    print(agg.groupby(level=0).head(2).to_string())
    eligible = agg[(agg.vs_control > 0) & (agg.delta > 0)]
    k = (
        eligible if len(eligible) else agg[agg.index.get_level_values(0) != "control"]
    ).index[0]
    segments = []
    results = []
    for f, (base, x, g, scores) in saved.items():
        d = scores[k]
        row = (
            grid[(grid.fold == f) & (grid[keys] == list(k)).all(axis=1)]
            .iloc[0]
            .to_dict()
        )
        row["low"], row["high"] = paired(d)[1:]
        results.append(row)
        for label, flag in {
            "seeks_special": x.seeks_special,
            "seeks_broken": x.wants_broken,
            "wrong_role": x.wrong_role,
            "generation": x.model == 2,
            "conflict": x.conflict,
            "replica": x.replica,
            "broken": x.broken,
            "same_role": x.same_role,
        }.items():
            mask = flag.groupby(g).max().to_numpy().astype(bool)
            segments.append(
                [
                    f,
                    label,
                    int(mask.sum()),
                    base[mask].mean(),
                    d[mask].mean(),
                    int((d[mask] != 0).sum()),
                ]
            )
    report = pd.DataFrame(results)
    report.to_csv(DEST / "best.csv", index=False)
    print(report.to_string(index=False))
    pd.DataFrame(
        segments, columns=["fold", "segment", "groups", "r8", "delta", "changed"]
    ).to_csv(DEST / "segments.csv", index=False)


if __name__ == "__main__":
    main()
