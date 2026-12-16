"""Diagnostic oracles for R4. Never use labels to generate submission scores."""

import numpy as np
import pandas as pd

from compare4 import OUT, context, load_scores, members

GOAL = 0.38


def diagnose(fold):
    x, metric, cat, ref, _, check = context(fold)
    att, prod = [load_scores(fold, members(k), 8) for k in ("attention", "e5_product")]
    score = 0.375 * cat + 0.3125 * (att + prod)
    base = metric(score)
    saved = pd.read_csv(OUT / fold / "best.csv.gz")
    np.testing.assert_array_equal(saved.search_id, check.search_id)
    np.testing.assert_allclose(saved.candidate, base, atol=1e-12, rtol=0)
    y = x.target.to_numpy(float)
    rank = (
        pd.Series(score)
        .groupby(x.search_id, sort=False)
        .rank(ascending=False, method="first")
        .to_numpy()
    )
    result = pd.DataFrame({"r4": base})
    result["pick_branch"] = np.maximum.reduce(
        [metric(s) for s in (cat, att, prod, ref, score)]
    )
    for k in (2, 3, 5, 10, 20):
        # All items within the prefix stay above all items outside it.
        oracle = metric(np.where(rank <= k, y, -rank))
        assert np.all(oracle >= base - 1e-12)
        result[f"sort_{k}"] = oracle
    result["recover_misses_only"] = np.where(base == 0, 1, base)
    groups = x.groupby("search_id", sort=False)
    first = (
        pd.Series(np.where(y > 0, rank, np.inf)).groupby(x.search_id, sort=False).min()
    )
    segments = {
        "first": pd.cut(
            first,
            [0, 1, 3, 5, 10, 20, np.inf],
            labels=["1", "2-3", "4-5", "6-10", "11-20", "21+"],
        ),
        "actions": np.where(groups.target.max() == 3, "contact", "opens"),
        "size": pd.cut(
            groups.size(),
            [0, 10, 30, 50, np.inf],
            labels=["1-10", "11-30", "31-50", "51+"],
        ),
        "day": check.day.to_numpy(),
    }
    summary = []
    for key, values in segments.items():
        for label, part in result.groupby(np.asarray(values)):
            summary.append(
                [
                    fold,
                    key,
                    label,
                    len(part),
                    part.r4.mean(),
                    (part.r4 == 0).mean(),
                    (part.sort_10 - part.r4).sum() / len(base),
                ]
            )
    means = result.mean()
    means["groups"] = len(base)
    means["misses"] = (base == 0).sum()
    means["gap"] = GOAL - base.mean()
    means["needed_share_top10"] = means.gap / (means.sort_10 - means.r4)
    return means, summary


if __name__ == "__main__":
    totals, parts = {}, []
    for fold in ("main", "repeat"):
        totals[fold], rows = diagnose(fold)
        parts.extend(rows)
    table = pd.DataFrame(totals)
    segments = pd.DataFrame(
        parts,
        columns=[
            "fold",
            "segment",
            "value",
            "groups",
            "ndcg",
            "miss_rate",
            "top10_gain_contribution",
        ],
    )
    print(table)
    print(segments[segments.fold == "main"].to_string(index=False))
    table.to_csv(OUT / "headroom.csv")
    segments.to_csv(OUT / "segments.csv", index=False)
