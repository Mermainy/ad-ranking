"""Reproduce the selected R4 + 0.05 * Cross-Encoder submission locally."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from features import FOLDS, KEY
from heads8 import CACHE, fit, head
from round2 import candidates
from submit import submit

OUT = Path("artifacts/round8")


@torch.inference_mode()
def predict():
    models = []
    for seed in (42, 123, 777):
        model = head()
        model.load_state_dict(
            torch.load(
                CACHE / f"final_{seed}_4.pt", map_location="cpu", weights_only=True
            )
        )
        models.append(model.eval().cuda())
    rows = candidates("final")[KEY + ["day"]].copy()
    base = pd.read_csv(
        "artifacts/round4/final/candidate/scores.csv.gz",
        dtype={k: "string" for k in KEY},
        keep_default_na=False,
        float_precision="round_trip",
    )
    for k in KEY:
        np.testing.assert_array_equal(rows[k].to_numpy(), base[k].to_numpy())
    chunks = []
    for day in FOLDS["final"][1]:
        data = np.load(CACHE / f"{day}.npy", mmap_mode="c")
        assert len(data) == (rows.day == day).sum()
        for batch in torch.from_numpy(data).split(4096):
            x = batch.cuda().float()
            scores = torch.stack([model(x).flatten() for model in models])
            chunks.append(scores.double().mean(0).cpu().numpy())
    rows["score"] = base.score.to_numpy() + 0.05 * np.concatenate(chunks)
    assert np.isfinite(rows.score).all()
    dst = OUT / "final" / "cross"
    dst.mkdir(parents=True, exist_ok=True)
    rows[KEY + ["score"]].to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    submit("cross", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-only", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    if not args.package_only:
        import cross8

        cross8.main()
        cross8.main(final=True)
        fit("final")
    predict()
