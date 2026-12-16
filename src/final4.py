"""Fit the selected ensemble and check the local package. No remote submission."""

import json

import numpy as np

from compare4 import OLD, OUT, SEEDS, load_scores, members
from features import KEY
from round2 import candidates
from round4 import run
from submit import submit


def package():
    best = json.loads((OUT / "candidate.json").read_text())
    tags = members(best["model"])
    run("final", tags)
    pred = load_scores("final", tags, int(best["epoch"]))

    def average(group):
        return np.mean(
            [np.load(OLD / "final" / group / f"{s}.npy").astype(float) for s in SEEDS],
            axis=0,
        )

    base = average("all")
    if best["anchor"] == "r3":
        base = 0.75 * base + 0.25 * average("net")
    rows = candidates("final")[KEY].copy()
    w = best["net_weight"]
    rows["score"] = w * pred + (1 - w) * base
    assert np.isfinite(rows.score).all()
    dst = OUT / "final" / "candidate"
    dst.mkdir(parents=True, exist_ok=True)
    rows.to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    submit("candidate", OUT)


if __name__ == "__main__":
    package()
