"""Build a local R20 candidate without overwriting R14."""

import numpy as np
import pandas as pd

from cache13 import paths
from compare20 import data, fit
from features import FOLDS, KEY, ROOT, connection
from graph20 import OUT, graph
from submit import submit
from trials14 import common


def main():
    a, x = data("main")
    plain = [c for c in x if "_seen_" not in c and "_all_" not in c]
    cols = plain + [c for c in x if "_all_" in c]
    models = [fit(a, x, c) for c in [plain, cols]]
    del a, x
    train, valid = FOLDS["final"]
    assert max(train) < min(valid)
    with connection() as db:
        past = db.execute(
            f"select search_id,item_id,t,target from read_parquet({paths(train)})"
        ).df()
        refs = [
            pd.read_csv(
                OUT.parent / folder / "scores.csv.gz",
                dtype={k: str for k in KEY},
                keep_default_na=False,
            )
            for folder in ["round8/final/cross", "round14-17/final/pairs"]
        ]
        offset = 0
        parts = []
        for d in valid:
            b = db.execute(
                f"select * exclude(q,target) from read_parquet({paths([d])}) order by search_id,item_id"
            ).df()
            b["e5"] = np.load(ROOT / f"e5_{d}.npy")
            for name, ref in zip(["base", "leader"], refs):
                block = ref.iloc[offset : offset + len(b)]
                for k in KEY:
                    np.testing.assert_array_equal(b[k], block[k])
                b[name] = block.score.to_numpy()
            offset += len(b)
            g = b.groupby("search_id", sort=False).base
            b["rank"] = g.rank(method="first", ascending=False)
            b["score"] = b.base - g.transform("mean")
            z = pd.concat(
                [common(b)]
                + [graph(past, b, k).add_prefix(k + "_") for k in ["item_id", "t"]],
                axis=1,
            )
            raw = [
                m.predict(z[c], num_threads=4, raw_score=True)
                for m, c in zip(models, [plain, cols])
            ]
            b["score"] = b.leader + 0.1 * (raw[1] - raw[0])
            assert np.isfinite(b.score).all()
            parts.append(b[KEY + ["score"]])
            print(d, offset, flush=True)
        assert all(len(ref) == offset for ref in refs)
    out = OUT / "final" / "graph"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(
        out / "scores.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    del past, refs, parts
    submit("graph", OUT)


if __name__ == "__main__":
    main()
