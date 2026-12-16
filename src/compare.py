"""Compare identical queries and select the simplest robust improvement."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import FOLDS, ROOT, connection

OUT = Path("artifacts")


def paired(delta):
    rng = np.random.default_rng(42)
    means = np.concatenate(
        [rng.choice(delta, (100, len(delta))).mean(1) for _ in range(20)]
    )
    return delta.mean(), *np.quantile(means, [0.025, 0.975])


def collect(fold, variants):
    days = FOLDS[fold][1]
    ref = pd.read_csv(OUT / "baseline/pctr.csv.gz")
    ref = ref[ref.day.isin(days)].set_index("search_id").sort_index()
    assert ref.index.is_unique
    table = pd.DataFrame(index=ref.index)
    for v in variants:
        folder = OUT / fold / v
        metrics = json.loads((folder / "metrics.json").read_text())
        assert (metrics["train"], metrics["valid"]) == FOLDS[fold]
        assert not set(metrics["features"]) & {"day", "target", "search_id", "item_id"}
        df = pd.read_csv(folder / "ndcg.csv.gz").set_index("search_id").sort_index()
        assert df.index.equals(ref.index) and df.day.eq(ref.day).all()
        assert df.ndcg_at_10.between(0, 1 + 1e-10).all()
        table[v] = df.ndcg_at_10
    np.testing.assert_allclose(table.A, ref.ndcg_at_10, atol=1e-12, rtol=0)
    return table


def compare(variants="ABCDEF"):
    rows = []
    for fold in ["main", "repeat"]:
        table = collect(fold, variants)
        print(fold, table.mean().to_dict(), flush=True)
        for i, v in enumerate(variants):
            for base in variants[:i]:
                rows.append(
                    [
                        fold,
                        v,
                        base,
                        len(table),
                        table[v].mean(),
                        *paired((table[v] - table[base]).to_numpy()),
                    ]
                )
    res = pd.DataFrame(
        rows, columns=["split", "model", "base", "n", "ndcg", "delta", "low", "high"]
    )
    res.to_csv(OUT / "comparison.csv", index=False)
    print(res.round(6).to_string(index=False))
    winner = "A"
    for v in variants[1:]:
        sub = res[(res.model == v) & res.base.isin(["A", winner])]
        if (sub[sub.split == "main"].low > 0).all() and (
            sub[sub.split == "repeat"].delta > 0
        ).all():
            winner = v
    print("Selected", winner)
    return winner


def contacts(fold):
    db = connection()
    days = FOLDS[fold][1]
    paths = [(ROOT / f"day{d}.parquet").as_posix() for d in days]
    for v in "EF":
        path = (OUT / fold / v / "scores.csv.gz").as_posix()
        db.execute(f"""CREATE VIEW ranks_{v} AS SELECT * FROM (
            SELECT search_id,item_id,target,row_number() over(
                partition by search_id order by score desc,item_id) as rank_{v}
            from read_csv('{path}',types={{'search_id':'VARCHAR','item_id':'VARCHAR'}}))
            WHERE target=3""")
    df = db.execute(f"""select search_id,item_id,q,t,rank_E,rank_F,rank_E-rank_F as gain
        from ranks_E join ranks_F using(search_id,item_id)
        join read_parquet({paths}) using(search_id,item_id) order by gain desc""").df()
    assert (
        len(df)
        == db.execute(
            f"select count(*) from read_parquet({paths}) where target=3"
        ).fetchone()[0]
    )
    df.to_csv(OUT / fold / "contacts.csv", index=False)
    print(
        fold,
        len(df),
        (df.rank_E <= 10).sum(),
        (df.rank_F <= 10).sum(),
        "up",
        (df.gain > 0).sum(),
        "down",
        (df.gain < 0).sum(),
    )
    db.close()


if __name__ == "__main__":
    selected = compare()
    for name in ("main", "repeat"):
        contacts(name)
    (OUT / "selected.txt").write_text(selected)
