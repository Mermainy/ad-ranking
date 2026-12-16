"""Compare separate and joint corrections to R4 on the full candidate lists."""

from pathlib import Path

import numpy as np
import pandas as pd

from compare import paired
from compare4 import OUT, context, load_scores, members
from features import ROOT

DEST = Path("artifacts/round9")
PERSON = ROOT / "personal9"
CROSS = ROOT / "cross8"


def evaluate(fold):
    x, metric, cat, _, _, check = context(fold)
    r4 = 0.375 * cat + 0.625 * load_scores(fold, members("attention_e5_product"), 8)
    base = metric(r4)
    saved = pd.read_csv(OUT / fold / "best.csv.gz")
    np.testing.assert_array_equal(saved.search_id, check.search_id)
    np.testing.assert_allclose(base, saved.candidate, rtol=0, atol=1e-12)
    active = np.load(PERSON / f"{fold}_active.npy")[~x.search_id.duplicated()]
    records = []
    deltas = {}

    def record(kind, epoch, cw, mode, trees, pw, pred):
        obs = metric(pred)
        delta = obs - base
        key = (kind, epoch, cw, mode, trees, pw)
        deltas[key] = delta
        records.append(
            dict(
                fold=fold,
                kind=kind,
                epoch=epoch,
                cross_weight=cw,
                mode=mode,
                trees=trees,
                personal_weight=pw,
                ndcg=obs.mean(),
                r4=base.mean(),
                delta=delta.mean(),
                history=delta[active].mean(),
                no_history=delta[~active].mean(),
                active_groups=active.sum(),
                rescued=((obs > 0) & (base == 0)).sum(),
                lost=((obs == 0) & (base > 0)).sum(),
                **{
                    f"day{int(d)}": delta[check.day == d].mean() for d in x.day.unique()
                },
            )
        )

    corrections = {}
    for mode in ("control", "raw", "personal"):
        for n in (30, 90):
            correction = np.load(PERSON / f"{fold}_{mode}_{n}.npy")
            for pw in (0.25, 0.5, 1.0):
                record("history", 0, 0, mode, n, pw, r4 + pw * correction)
                if mode != "control":
                    corrections[mode, n, pw] = pw * correction
    for epoch in (2, 4, 8):
        cross = np.mean(
            [
                np.load(CROSS / f"{fold}_{seed}_{epoch}.npy").astype(float)
                for seed in (42, 123, 777)
            ],
            axis=0,
        )
        record("alone", epoch, 1, "none", 0, 0, cross)
        for cw in (0.05, 0.15, 0.3, 0.5):
            current = r4 + cw * cross
            record("cross", epoch, cw, "none", 0, 0, current)
            for (mode, n, pw), corr in corrections.items():
                record("joint", epoch, cw, mode, n, pw, current + corr)
    return pd.DataFrame(records), deltas


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data = {f: evaluate(f) for f in ("main", "repeat")}
    df = pd.concat([d[0] for d in data.values()], ignore_index=True)
    keys = ["kind", "epoch", "cross_weight", "mode", "trees", "personal_weight"]
    df.to_csv(DEST / "grid.csv", index=False)
    best = []
    for _, part in df.groupby(["kind", "mode"]):
        k = part.groupby(keys).delta.min().idxmax()
        for fold, (_, deltas) in data.items():
            row = (
                part[(part.fold == fold) & (part[keys] == list(k)).all(axis=1)]
                .iloc[0]
                .to_dict()
            )
            delta = deltas[k]
            row["low"], row["high"] = paired(delta)[1:]
            if k[3] in ("personal", "raw"):
                for mode in ("control", "raw"):
                    baseline = deltas["history", 0, 0, mode, k[4], k[5]]
                    if k[0] == "history" and k[3] != mode:
                        row[f"vs_{mode}"] = (delta - baseline).mean()
                if k[0] == "joint":
                    row["vs_cross"] = (
                        delta - deltas["cross", k[1], k[2], "none", 0, 0]
                    ).mean()
                    row["vs_personal"] = (
                        delta - deltas["history", 0, 0, k[3], k[4], k[5]]
                    ).mean()
            best.append(row)
    report = pd.DataFrame(best)
    report.to_csv(DEST / "best.csv", index=False)
    print(
        report[["kind", "mode", "fold", "ndcg", "delta", "low", "high"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
