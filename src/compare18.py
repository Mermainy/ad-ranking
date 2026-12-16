"""Recreate R8 and R10+R14 and test additions on matching queries."""

import sys

import numpy as np
import pandas as pd

from compare import paired
from compare4 import Metric, load_scores, members
from final10 import correction
from rank10 import data
from trees18 import CACHE, FOLDS18, OUT, WORK
from trials14 import OUT as D14
from trials14 import WORK as W14
from trials14 import load

STEPS = {
    "lambda": [60, 120, 200],
    "binary": [60, 120, 200],
    "yeti": [50, 100, 150],
    "nnlambda": [2, 4],
    "nnapprox": [2, 4],
    "nnlist": [2, 4],
}


def prepare():
    WORK.mkdir(exist_ok=True)
    table = pd.read_csv(D14 / "transfer.csv")
    for prev, f in [("early", "repeat"), ("repeat", "main")]:
        v = load(f)
        b = v.base.to_numpy()
        original = np.load(W14 / f"pair_{f}_True_40_0.8.npy") + b
        r10 = b + correction(data(prev), data(f))
        keys = pd.factorize(
            pd.MultiIndex.from_arrays(
                [
                    v.search_id,
                    v.t.str.replace("ё", "е").str.replace(
                        r"[^a-zа-я0-9]", "", regex=True
                    ),
                ]
            )
        )[0]
        source = np.lexsort((b, keys))
        dest = np.lexsort((original, keys))
        s = r10.copy()
        s[dest] = r10[source]
        m = Metric(v)
        np.testing.assert_allclose(
            [m(b).mean(), m(s).mean()],
            [
                table[(table.fold == f) & (table.base == "R8")].old.iloc[0],
                table[(table.fold == f) & (table.base == "R10")].new.iloc[0],
            ],
            atol=1e-12,
            rtol=0,
        )
        np.save(WORK / f"leader_{f}.npy", s)
        print(f, m(s).mean(), flush=True)


def evaluate(f, models):
    v = pd.read_pickle(CACHE / f"{f}.pkl")
    metric = Metric(v)
    g = pd.factorize(v.search_id, sort=False)[0]
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    sizes = np.diff(np.r_[starts, len(v)])
    old = load_scores(f, members("attention"), 8)
    rows = []
    deltas = {}
    for tag, b in [
        ("R8", v.base.to_numpy()),
        ("R14", np.load(WORK / f"leader_{f}.npy")),
    ]:
        ref = metric(b)

        def std(a):
            center = a - (np.add.reduceat(a, starts) / sizes)[g]
            return np.sqrt(np.add.reduceat(center * center, starts) / sizes + 0.001)

        scale = std(b)
        for name in models:
            for n in STEPS[name]:
                p = np.load(WORK / f"{f}_{name}_{n}.npy").astype(float)
                assert p.shape == b.shape and np.isfinite(p).all()
                stand = metric(p).mean()
                z = p * (scale / std(p))[g]
                options = [(w, b + w * (z - b)) for w in (0.025, 0.05, 0.1, 0.2)]
                if name.startswith("nn") and tag == "R8":
                    options.append((-1.0, b + 0.3125 * (p - old)))
                for weight, s in options:
                    obs = metric(s)
                    d = obs - ref
                    deltas[tag, name, n, weight] = d
                    rows.append(
                        [
                            tag,
                            f,
                            name,
                            n,
                            weight,
                            stand,
                            ref.mean(),
                            obs.mean(),
                            d.mean(),
                            int((d > 0).sum()),
                            int((d < 0).sum()),
                        ]
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "base",
            "fold",
            "model",
            "steps",
            "weight",
            "alone",
            "reference",
            "ndcg",
            "delta",
            "wins",
            "losses",
        ],
    ), deltas


def compare(models):
    OUT.mkdir(exist_ok=True)
    pieces = {f: evaluate(f, models) for f in FOLDS18}
    table = pd.concat([d[0] for d in pieces.values()], ignore_index=True)
    prefix = "" if len(models) == len(STEPS) else "partial_"
    table.to_csv(OUT / f"{prefix}grid.csv", index=False)
    # Select on day 2 alone, including the option to leave the base unchanged.
    transfer = []
    for (tag, model), frame in table.groupby(["base", "model"]):
        early = frame[frame.fold == "repeat"]
        pick = early.loc[early.delta.idxmax()]
        later = frame[
            (frame.fold == "main")
            & (frame.steps == pick.steps)
            & (frame.weight == pick.weight)
        ].iloc[0]
        transfer.append(
            {
                "base": tag,
                "model": model,
                "steps": pick.steps,
                "weight": pick.weight,
                "repeat": pick.delta,
                "main": later.delta,
                "gated_main": later.delta if pick.delta > 0 else 0,
            }
        )
    pd.DataFrame(transfer).to_csv(OUT / f"{prefix}transfer.csv", index=False)
    records = []
    for (tag, model), frame in table.groupby(["base", "model"]):
        n, w = frame.groupby(["steps", "weight"]).delta.min().idxmax()
        for f, (_, values) in pieces.items():
            row = (
                frame[(frame.steps == n) & (frame.weight == w) & (frame.fold == f)]
                .iloc[0]
                .to_dict()
            )
            obs = values[tag, model, n, w]
            row["low"], row["high"] = paired(obs)[1:]
            records.append(row)
    best = pd.DataFrame(records)
    best.to_csv(OUT / f"{prefix}best.csv", index=False)
    print(
        best.pivot(
            index=["base", "model", "steps", "weight"], columns="fold", values="delta"
        ).to_string()
    )


if __name__ == "__main__":
    if "prepare" in sys.argv:
        prepare()
    else:
        compare(sys.argv[1:] or list(STEPS))
