"""Compare fine-tuned E5 with epoch zero, and incremental corrections to R4."""

from pathlib import Path

import numpy as np
import pandas as pd

from compare import paired
from compare4 import OUT, context, load_scores, members
from features import ROOT

DEST = Path("artifacts/round7")


def evaluate(fold):
    x, metric, cat, _, _, check = context(fold)
    r4 = 0.375 * cat + 0.625 * load_scores(fold, members("attention_e5_product"), 8)
    base = metric(r4)
    saved = pd.read_csv(OUT / fold / "best.csv.gz")
    np.testing.assert_array_equal(saved.search_id, check.search_id)
    np.testing.assert_allclose(base, saved.candidate, rtol=0, atol=1e-12)
    rows = []
    scores = {}
    for lr in (2e-5, 1e-4):
        prefix = ROOT / "tune7" / f"{fold}_{lr}"
        frozen = np.load(f"{prefix}_0.npy").astype(float)
        assert len(frozen) == len(x)
        for epoch in range(1, 5):
            tuned = np.load(f"{prefix}_{epoch}.npy").astype(float)
            for weight in (0, 1, 3, 6, 12, 24):
                obs = metric(tuned if not weight else r4 + weight * (tuned - frozen))
                ref = metric(frozen) if not weight else base
                scores[lr, epoch, weight] = obs - ref
                rows.append(
                    dict(
                        fold=fold,
                        lr=lr,
                        epoch=epoch,
                        weight=weight,
                        reference=ref.mean(),
                        ndcg=obs.mean(),
                        delta=(obs - ref).mean(),
                        rescued=((ref == 0) & (obs > 0)).sum(),
                        lost=((ref > 0) & (obs == 0)).sum(),
                        **{
                            f"day{int(d)}": (obs - ref)[check.day == d].mean()
                            for d in x.day.unique()
                        },
                    )
                )
    return pd.DataFrame(rows), scores


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data = {f: evaluate(f) for f in ("main", "repeat")}
    table = pd.concat([d[0] for d in data.values()], ignore_index=True)
    for standalone in (True, False):
        subset = table[(table.weight == 0) == standalone]
        best = subset.groupby(["lr", "epoch", "weight"]).delta.min().idxmax()
        for fold, (_, scores) in data.items():
            mask = (
                (table.fold == fold)
                & (table.lr == best[0])
                & (table.epoch == best[1])
                & (table.weight == best[2])
            )
            table.loc[mask, ["low", "high"]] = paired(scores[best])[1:]
    table.to_csv(DEST / "comparison.csv", index=False)
    print(table.dropna(subset=["low"]).to_string(index=False))


if __name__ == "__main__":
    main()
