"""Evaluate third-round ensembles. Package locally only after comparing both folds."""

import json
import sys

import numpy as np
import pandas as pd

from audit import audit
from compare import paired
from features import KEY
from rank import evaluate
from round2 import SEEDS, candidates, ensemble
from submit import submit
from third import OUT

WEIGHTS = {
    "reference_net": (0.5, 0, 0.5),
    "new_net": (0, 0.5, 0.5),
    "both_net": (0.25, 0.25, 0.5),
    "cat75_net25": (0, 0.75, 0.25),
}


def predictions(fold, rows, names):
    old = ensemble(fold, rows)
    components = {"reference": old["mean"]}
    for kind, j in [("all", 1), ("net", 2)]:
        if not any(WEIGHTS[name][j] for name in names):
            continue
        a = [np.load(OUT / fold / kind / f"{s}.npy").astype(float) for s in SEEDS]
        assert all(len(s) == len(rows) and np.isfinite(s).all() for s in a)
        components[kind] = np.mean(a, axis=0)
        components.update({f"{kind}_{seed}": s for seed, s in zip(SEEDS, a)})
    for name in names:
        components[name] = sum(
            w * components[k]
            for k, w in zip(["reference", "all", "net"], WEIGHTS[name])
            if w
        )
    return components


def compare_fold(fold):
    rows = candidates(fold)
    values = predictions(fold, rows, WEIGHTS)
    ref = pd.read_csv(OUT.parent / "round2" / fold / "ndcg.csv.gz").set_index(
        "search_id"
    )
    stats = []
    for name, p in values.items():
        rows["score"] = p
        obs = evaluate(rows).set_index("search_id")
        assert obs.index.is_unique and set(obs.index) == set(ref.index)
        obs["base"] = ref.ndcg_at_10
        obs["delta"] = obs.ndcg_at_10 - obs.base
        if name == "reference":
            assert obs.delta.abs().max() < 1e-12
        if name in WEIGHTS:
            obs.to_csv(OUT / fold / f"{name}_ndcg.csv.gz")
        stats.append(
            [
                fold,
                name,
                len(obs),
                obs.ndcg_at_10.mean(),
                *paired(obs.delta.to_numpy()),
                int((obs.ndcg_at_10 == 0).sum()),
            ]
        )
        print(fold, name, *[round(float(x), 6) for x in stats[-1][3:]], flush=True)
    return stats


def verify(name):
    for fold in ["main", "repeat"]:
        rows = candidates(fold)
        rows["score"] = predictions(fold, rows, [name])[name]
        dst = OUT / fold / name
        dst.mkdir(exist_ok=True)
        rows.to_csv(
            dst / "scores.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 1},
        )
        metric = pd.read_csv(OUT / fold / f"{name}_ndcg.csv.gz")
        (dst / "metrics.json").write_text(
            json.dumps({"queries": len(metric), "ndcg": metric.ndcg_at_10.mean()})
        )
        audit(fold, name, dst)


def package(name):
    rows = candidates("final")[KEY].copy()
    rows["score"] = predictions("final", rows, [name])[name]
    dst = OUT / "final" / name
    dst.mkdir(parents=True, exist_ok=True)
    rows.to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    submit(name, OUT)
    (OUT / "candidate.json").write_text(
        json.dumps(
            {
                "name": name,
                "weights": dict(zip(["reference", "all", "net"], WEIGHTS[name])),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        pd.DataFrame(
            compare_fold("main") + compare_fold("repeat"),
            columns=["split", "model", "n", "ndcg", "delta", "low", "high", "misses"],
        ).to_csv(OUT / "validation.csv", index=False)
    elif sys.argv[1] == "verify":
        verify(sys.argv[2])
    elif sys.argv[1] == "package":
        package(sys.argv[2])
