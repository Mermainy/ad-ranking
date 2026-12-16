"""Package the selected dictionary correction. Requires R8 predictions."""

import numpy as np
import pandas as pd

from audit10 import CACHE, DEST, rows
from features import FOLDS, KEY
from lang10 import pair
from rank10 import data, fit
from submit import submit
from target10 import adjust, masks


def correction(train, test):
    raw = fit(train, test, "dictionary", [120])[0]
    return 0.15 * adjust(raw, test[1], masks(test[4])["bilingual"])


def main():
    df = pd.concat([rows(day) for day in FOLDS["final"][1]], ignore_index=True)
    ref = pd.read_csv(
        DEST.parent / "round8/final/cross/scores.csv.gz",
        dtype={k: "string" for k in KEY},
        keep_default_na=False,
    )
    for k in KEY:
        np.testing.assert_array_equal(df[k], ref[k])
    df["base"] = ref.score
    df.to_pickle(CACHE / "final.pkl")
    print("Aligned", len(df), flush=True)
    a = np.asarray([pair(q, t, {}) for q, t in zip(df.q, df.t)], dtype=np.float32)
    np.save(CACHE / "final.npy", a)
    del a, ref, df
    test = data("final")
    delta = correction(data("main"), test)
    df = test[0]
    assert np.isfinite(delta).all()
    df["score"] = df.base + delta
    print("Adjusted", np.count_nonzero(delta), flush=True)
    dst = DEST / "final" / "dictionary"
    dst.mkdir(parents=True, exist_ok=True)
    df[KEY + ["score"]].to_csv(
        dst / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    submit("dictionary", DEST)


if __name__ == "__main__":
    main()
