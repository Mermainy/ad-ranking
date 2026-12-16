"""Compare point estimates and paired uncertainty with the second submission."""

import sys

import numpy as np
import pandas as pd

from compare import paired
from rank import evaluate
from round2 import candidates, ensemble
from third import OUT


def scores(fold, exp, seeds):
    return np.mean([np.load(OUT / fold / exp / f"{s}.npy") for s in seeds], axis=0)


def assess(fold, names, seeds=(42,)):
    x = candidates(fold)
    orig = ensemble(fold, x)["mean"]
    x["score"] = orig
    base = evaluate(x).set_index("search_id")
    ref = pd.read_csv(OUT.parent / "round2" / fold / "ndcg.csv.gz").set_index(
        "search_id"
    )
    np.testing.assert_allclose(
        base.ndcg_at_10, ref.loc[base.index, "ndcg_at_10"], atol=1e-12, rtol=0
    )

    def metric(name, p):
        assert np.isfinite(p).all()
        x["score"] = p
        o = evaluate(x).set_index("search_id")
        assert o.index.equals(base.index)
        delta = o.ndcg_at_10 - base.ndcg_at_10
        result = [
            fold,
            name,
            o.ndcg_at_10.mean(),
            *paired(delta.values),
            (o.ndcg_at_10 == 0).sum(),
        ]
        print(name, *[round(float(r), 6) for r in result[2:]], flush=True)
        return result

    print(fold, base.ndcg_at_10.mean(), flush=True)
    stats = []
    predictions = []
    for name in names:
        s = scores(fold, name, seeds)
        predictions.append(s)
        stats.append(metric(name, s))
        stats.append(metric(f"blend_{name}", 0.5 * (orig + s)))
    if len(predictions) > 1:
        stats.append(metric("equal_blend", np.mean([orig, *predictions], axis=0)))
    tag = "_".join(names) + "_" + str(len(seeds))
    pd.DataFrame(
        stats, columns=["split", "model", "ndcg", "delta", "low", "high", "misses"]
    ).to_csv(OUT / fold / f"{tag}.csv", index=False)


if __name__ == "__main__":
    assess(sys.argv[1], sys.argv[2].split(","), list(map(int, sys.argv[3:])) or [42])
