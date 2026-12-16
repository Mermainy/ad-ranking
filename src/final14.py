"""Transfer R14 within-title permutations from R8 to R10, local only."""

import numpy as np
import pandas as pd

from cache13 import paths
from features import FOLDS, KEY, ROOT, connection
from pairs14 import OUT, fit_pairs, lists, load
from submit import submit


def transfer(base, other, score, groups):
    source = np.lexsort((base, groups))
    dest = np.lexsort((base, score, groups))
    result = other.copy()
    result[dest] = other[source]
    return result


def main():
    model, lens = fit_pairs(load("main"), True)
    days = FOLDS["final"][1]
    db = connection()
    df = db.execute(
        f"""select * exclude(q,target) from read_parquet({paths(days)}) order by day,search_id,item_id"""
    ).df()
    db.close()
    df["e5"] = np.concatenate([np.load(ROOT / f"e5_{day}.npy") for day in days])
    for k, path in [
        ("base", "round8/final/cross"),
        ("other", "round10/final/dictionary"),
    ]:
        ref = pd.read_csv(
            OUT.parent / path / "scores.csv.gz",
            dtype={col: "string" for col in KEY},
            keep_default_na=False,
        )
        for col in KEY:
            np.testing.assert_array_equal(df[col], ref[col])
        df[k] = ref.score
    by = df.groupby("search_id", sort=False).base
    df["rank"] = by.rank(method="first", ascending=False)
    df["score"] = df.base - by.transform("mean")
    x, valid, groups = lists(df, True)
    raw = model.predict(x, raw_score=True, num_iteration=40, num_threads=4)
    base = df.base.to_numpy()
    df["score"] = transfer(base, df.other.to_numpy(), base + 0.8 * raw * valid, groups)
    assert np.isfinite(df.score).all()
    print(len(lens), int((df.score != df.other).sum()), flush=True)
    dst = OUT / "final" / "pairs"
    dst.mkdir(parents=True, exist_ok=True)
    df[KEY + ["score"]].to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    del df, x, ref, by
    submit("pairs", OUT)


if __name__ == "__main__":
    main()
