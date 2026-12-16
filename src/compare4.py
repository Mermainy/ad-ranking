"""Compare all finished trials and equal-seed ensembles against the third submission."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare import paired
from rank import evaluate
from round2 import candidates

OUT = Path("artifacts/round4")
OLD = OUT.parent / "round3"
SEEDS = (42, 123, 777)
BASES = ("full", "attention", "transformer", "attn_mix", "text_attn", "text_trans")
E5 = ("e5_title", "e5_diff", "e5_product", "e5_join")
PAIRS = {f"attention_{b}": ("attention", b) for b in E5}


class Metric:
    """Rows are sorted by day, query ID and item ID, so stable sort resolves ties."""

    def __init__(self, x):
        ids = x.search_id.to_numpy()
        cuts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
        self.groups = []
        y = x.target.to_numpy(float)
        for size in np.unique(np.diff(cuts)):
            start = cuts[:-1][np.diff(cuts) == size]
            idx = start[:, None] + np.arange(size)
            gains = y[idx]
            w = 1 / np.log2(2 + np.arange(min(10, size)))
            ideal = (np.sort(gains, axis=1)[:, ::-1][:, :10] * w).sum(axis=1)
            assert (ideal > 0).all()
            self.groups.append((start, idx, gains, w, ideal))
        self.order = np.argsort(np.concatenate([g[0] for g in self.groups]))

    def __call__(self, p):
        chunks = []
        for _, idx, y, w, ideal in self.groups:
            order = np.argsort(-p[idx], axis=1, kind="stable")[:, :10]
            chunks.append(
                (np.take_along_axis(y, order, axis=1) * w).sum(axis=1) / ideal
            )
        return np.concatenate(chunks)[self.order]


def context(fold):
    x = candidates(fold)
    keep = (x.groupby("search_id", sort=False).target.transform("max") > 0).to_numpy()
    x = x.loc[keep].reset_index(drop=True)
    old = {
        k: np.mean(
            [
                np.load(OLD / fold / k / f"{s}.npy", mmap_mode="r")[keep].astype(float)
                for s in SEEDS
            ],
            axis=0,
        )
        for k in ("all", "net")
    }
    metric = Metric(x)
    cat = old["all"]
    reference = 0.75 * cat + 0.25 * old["net"]
    obs = metric(reference)
    x["score"] = reference
    check = evaluate(x)
    saved = pd.read_csv(OLD / fold / "cat75_net25_ndcg.csv.gz").set_index("search_id")
    np.testing.assert_allclose(
        obs, saved.loc[check.search_id, "ndcg_at_10"], atol=1e-12, rtol=0
    )
    return x, metric, cat, reference, obs, check


def members(group):
    bases = {
        **PAIRS,
        "multi": ("attention", "transformer", "attn_mix"),
        "semantic": E5,
        "union": ("attention", "transformer", "attn_mix", *E5),
    }.get(group, [group])
    return [
        b if seed == 42 and b in BASES else f"{b}_{seed}"
        for b in bases
        for seed in SEEDS
    ]


def load_scores(fold, names, epoch):
    epochs = (4, 8) if epoch == 6 else (epoch,)
    total = 0.0
    for name in names:
        for e in epochs:
            total = total + np.load(
                OUT / fold / f"{name}_{e}.npy", mmap_mode="r"
            ).astype(float)
    return total / (len(epochs) * len(names))


def grid(fold, finished):
    _, metric, cat, ref, obs, _ = context(fold)
    rows = []
    for group in (*BASES, "multi", *E5, "semantic", "union", *PAIRS):
        tags = members(group)
        if not set(tags).issubset(finished):
            continue
        for epoch in [4, 8, 6]:
            pred = load_scores(fold, tags, epoch)
            for weight in (0.15, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0):
                for anchor, base in [("cat", cat), ("r3", ref)]:
                    if weight == 1 and anchor == "r3":
                        continue
                    v = metric(weight * pred + (1 - weight) * base)
                    rows.append(
                        [fold, group, epoch, weight, anchor, v.mean(), (v - obs).mean()]
                    )
        print(fold, group, len(rows), flush=True)
    return pd.DataFrame(
        rows,
        columns=["split", "model", "epoch", "net_weight", "anchor", "ndcg", "delta"],
    )


def merge(df):
    cols = ["model", "epoch", "net_weight", "anchor"]
    out = (
        df[df.split == "main"]
        .drop(columns="split")
        .merge(
            df[df.split == "repeat"].drop(columns="split"),
            on=cols,
            suffixes=("_main", "_repeat"),
            validate="one_to_one",
        )
    )
    out["min_gain"] = out[["delta_main", "delta_repeat"]].min(axis=1)
    return out.sort_values(["min_gain", "delta_main"], ascending=False)


def main():
    finished = set.intersection(
        *[{p.stem for p in (OUT / f).glob("*.csv")} for f in ["main", "repeat"]]
    )
    single = pd.concat(
        pd.read_csv(OUT / f / f"{t}.csv")
        for f in ["main", "repeat"]
        for t in sorted(finished)
    )
    single["anchor"] = "cat"
    single = merge(single)
    single.to_csv(OUT / "trials.csv", index=False)
    grid_df = merge(pd.concat(grid(f, finished) for f in ["main", "repeat"]))
    grid_df.to_csv(OUT / "ensembles.csv", index=False)
    best = grid_df.iloc[0]
    print(len(finished), len(single), len(grid_df), flush=True)
    print(grid_df.head(5).to_string(index=False), flush=True)
    results = []
    for fold in ["main", "repeat"]:
        x, metric, cat, ref, obs, check = context(fold)
        score = load_scores(fold, members(best.model), int(best.epoch))
        w = best.net_weight
        x["score"] = w * score + (1 - w) * (cat if best.anchor == "cat" else ref)
        v = metric(x.score.to_numpy())
        np.testing.assert_allclose(v, evaluate(x).ndcg_at_10, atol=1e-12, rtol=0)
        check["candidate"] = v
        check["delta"] = v - obs
        check.to_csv(OUT / fold / "best.csv.gz", index=False)
        results.append(
            [fold, len(v), obs.mean(), v.mean(), *paired(v - obs), int((v == 0).sum())]
        )
    table = pd.DataFrame(
        results,
        columns=[
            "split",
            "groups",
            "reference",
            "ndcg",
            "delta",
            "low",
            "high",
            "misses",
        ],
    )
    table.to_csv(OUT / "comparison.csv", index=False)
    print(table.to_string(index=False))
    (OUT / "candidate.json").write_text(json.dumps(best.to_dict(), indent=2))


if __name__ == "__main__":
    main()
