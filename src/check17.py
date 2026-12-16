"""Check R14 within-title permutation on R8 and R10, keeping R10 score slots."""

import numpy as np
import pandas as pd

from final10 import correction
from rank10 import data
from trials14 import OUT, WORK, Metric, load, paired


def main():
    rows = []
    for prev, f in [("early", "repeat"), ("repeat", "main")]:
        v = load(f)
        m = Metric(v)
        b = v.base.to_numpy()
        original = np.load(WORK / f"pair_{f}_True_40_0.8.npy") + b
        r10 = b + correction(data(prev), data(f))
        keys = pd.factorize(
            pd.MultiIndex.from_arrays(
                [
                    v.search_id,
                    v.t.str.replace("ё", "е").str.replace(
                        r"[^a-zа-я0-9]", "", regex=True
                    ),
                ]
            )
        )[0]
        source = np.lexsort((b, keys))
        dest = np.lexsort((original, keys))
        np.testing.assert_allclose(original[dest], b[source], atol=1e-12, rtol=0)
        for tag, base in [("R8", b), ("R10", r10)]:
            s = base.copy()
            s[dest] = base[source]
            ref = m(base)
            obs = m(s)
            d = obs - ref
            rows.append(
                [f, tag, ref.mean(), obs.mean(), *paired(d), sum(d > 0), sum(d < 0)]
            )
    df = pd.DataFrame(
        rows,
        columns=[
            "fold",
            "base",
            "old",
            "new",
            "delta",
            "low",
            "high",
            "wins",
            "losses",
        ],
    )
    print(df.to_string(index=False))
    df.to_csv(OUT / "transfer.csv", index=False)


if __name__ == "__main__":
    main()
