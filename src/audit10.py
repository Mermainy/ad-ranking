"""Script mix and action coverage on complete impressions and eligible R8 lists."""

import numpy as np
import pandas as pd

from compare4 import OLD, SEEDS, load_scores, members
from features import FOLDS, ROOT, connection

DEST = ROOT.parent / "round10"
CACHE = ROOT / "lang10"
FOLDS["early"] = ([0], [1])


def rows(day):
    db = connection()
    df = db.execute(
        f"""select search_id,item_id,q,t,target from '{ROOT.as_posix()}/day{day}.parquet' order by search_id,item_id"""
    ).df()
    db.close()
    return df


def script(col):
    return np.array(["other", "ru", "lat", "mix"])[
        col.str.contains("[а-яё]").to_numpy(dtype=int)
        + 2 * col.str.contains("[a-z]").to_numpy(dtype=int)
    ]


def validation(fold):
    df = pd.concat([rows(d) for d in FOLDS[fold][1]], ignore_index=True)
    mask = df.groupby("search_id", sort=False).target.transform("max").to_numpy() > 0
    df = df[mask].reset_index(drop=True)
    cat = np.mean(
        [
            np.load(OLD / fold / "all" / f"{seed}.npy")[mask].astype(float)
            for seed in SEEDS
        ],
        axis=0,
    )
    net = load_scores(fold, members("attention_e5_product"), 8)
    cross = np.mean(
        [
            np.load(ROOT / "cross8" / f"{fold}_{seed}_4.npy").astype(float)
            for seed in SEEDS
        ],
        axis=0,
    )
    df["base"] = (
        0.375 * cat + 0.625 * (net[mask] if fold == "early" else net) + 0.05 * cross
    )
    return df


def main():
    DEST.mkdir(exist_ok=True)
    stats = []
    for day in FOLDS["final"][0] + FOLDS["final"][1]:
        a = rows(day)
        a["action"] = a.target > 0
        stats.append(
            a.groupby([script(a.q), script(a.t)])
            .agg(shows=("q", "size"), actions=("action", "sum"))
            .assign(day=day)
        )
    counts = pd.concat(stats).rename_axis(["query", "title"]).reset_index()
    counts.loc[counts.day >= 8, "actions"] = np.nan
    counts.to_csv(DEST / "scripts.csv", index=False)
    print(
        counts[counts.day <= 4].groupby(["query", "title"])[["shows", "actions"]].sum()
    )
    for fold in ["early", "repeat", "main"]:
        df = validation(fold)
        CACHE.mkdir(exist_ok=True)
        df.to_pickle(CACHE / f"{fold}.pkl")
        df["hit"] = (
            df.groupby("search_id", sort=False).base.rank(
                ascending=False, method="first"
            )
            <= 10
        )
        a = df[df.target > 0]
        print(fold, a.groupby([script(a.q), script(a.t)]).hit.agg(["size", "mean"]))


if __name__ == "__main__":
    main()
