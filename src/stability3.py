"""Track day-level differences and leave-one-seed-out sensitivity for the fixed 75/25 model."""

import numpy as np
import pandas as pd

from blend3 import predictions
from compare import paired
from rank import evaluate
from round2 import SEEDS, candidates
from third import OUT


def stability():
    stats = []
    days = []
    for fold in ["main", "repeat"]:
        rows = candidates(fold)
        p = predictions(fold, rows, ["cat75_net25"])
        old = pd.read_csv(OUT.parent / "round2" / fold / "ndcg.csv.gz").set_index(
            "search_id"
        )
        for excluded in [None, *SEEDS]:
            active = [s for s in SEEDS if s != excluded]
            rows["score"] = np.mean(
                [0.75 * p[f"all_{s}"] + 0.25 * p[f"net_{s}"] for s in active], axis=0
            )
            obs = evaluate(rows).set_index("search_id")
            obs["old"] = old.ndcg_at_10
            obs["delta"] = obs.ndcg_at_10 - obs.old
            assert np.isfinite(obs.delta).all()
            if excluded is None:
                saved = pd.read_csv(OUT / fold / "cat75_net25_ndcg.csv.gz").set_index(
                    "search_id"
                )
                np.testing.assert_allclose(
                    obs.ndcg_at_10,
                    saved.loc[obs.index, "ndcg_at_10"],
                    atol=1e-12,
                    rtol=0,
                )
                for day, group in obs.groupby("day"):
                    days.append(
                        [
                            fold,
                            int(day),
                            len(group),
                            group.old.mean(),
                            group.ndcg_at_10.mean(),
                            group.delta.mean(),
                        ]
                    )
            record = [
                fold,
                excluded or "none",
                obs.ndcg_at_10.mean(),
                *paired(obs.delta.to_numpy()),
            ]
            print(record, flush=True)
            stats.append(record)
    pd.DataFrame(
        stats, columns=["split", "excluded", "ndcg", "delta", "low", "high"]
    ).to_csv(OUT / "stability.csv", index=False)
    pd.DataFrame(
        days, columns=["split", "day", "queries", "reference", "ndcg", "delta"]
    ).to_csv(OUT / "daily.csv", index=False)


if __name__ == "__main__":
    stability()
