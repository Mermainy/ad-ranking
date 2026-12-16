"""Independently recompute the reported values from the original labels and saved scores."""

import json
from pathlib import Path

import numpy as np

from features import FOLDS, ROOT, connection


def audit(fold, variant, folder=None):
    db = connection()
    paths = [(ROOT / f"day{d}.parquet").as_posix() for d in FOLDS[fold][1]]
    if folder is None:
        folder = Path("artifacts") / fold / variant
    scores = (folder / "scores.csv.gz").as_posix()
    expected = json.loads((folder / "metrics.json").read_text())
    db.execute(
        f"""create view candidates as select search_id,item_id,target from read_parquet({paths})"""
    )
    db.execute(f"""create table scores as select search_id,item_id,score from
       read_csv('{scores}',types={{'search_id':'VARCHAR','item_id':'VARCHAR'}})""")
    assert (
        db.execute("""select count(*) from (select search_id,item_id from scores
                group by all having count(*)<>1)""").fetchone()[0]
        == 0
    )
    assert (
        db.execute("""select count(*) from scores full outer join candidates using(search_id,item_id)
                 where target is null or score is null or not isfinite(score)""").fetchone()[
            0
        ]
        == 0
    )
    n, value, found, total = db.execute("""with ranks as (
       select search_id,target,row_number() over(partition by search_id order by score desc,item_id) r,
       row_number() over(partition by search_id order by target desc,item_id) i
       from scores join candidates using(search_id,item_id)
    ), results as (
       select search_id,sum(if(r<=10,target/log2(r+1),0))/sum(if(i<=10,target/log2(i+1),0)) as ndcg,
        countif(target=3 and r<=10) as found,countif(target=3) as total
       from ranks group by search_id having sum(target)>0)
       select count(*),avg(ndcg),sum(found),sum(total) from results""").fetchone()
    assert n == expected["queries"] and np.isclose(
        value, expected["ndcg"], atol=1e-12, rtol=0
    )
    print(fold, variant, n, round(value, 8), int(found), int(total), flush=True)
    db.close()
    return {
        "split": fold,
        "variant": variant,
        "queries": n,
        "ndcg": value,
        "contacts_top10": int(found),
        "contacts": int(total),
    }


if __name__ == "__main__":
    import pandas as pd

    pd.DataFrame([audit(f, v) for f in ("main", "repeat") for v in "ABCDEF"]).to_csv(
        "artifacts/audit.csv", index=False
    )
