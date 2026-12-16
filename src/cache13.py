"""Join earlier-day history to out-of-time R8 forecasts."""

import numpy as np
import pandas as pd

from audit10 import CACHE
from download import MODEL
from features import FOLDS, KEY, ROOT, connection

WORK = ROOT / "work13"
OUT = ROOT.parent / "round13"


def paths(days):
    return [(ROOT / f"day{d}.parquet").as_posix() for d in days]


def build(fold, gap_check=False):
    tr, va = FOLDS[fold]
    if gap_check:
        assert fold == "main"
        tr, va = [0], [4]
    assert max(tr) < min(va)
    db = connection()
    df = db.execute(f"""select * exclude(q,t),row_number() over(order by day,search_id,item_id)-1 idx,
        max(target) over(partition by search_id) hi from read_parquet({paths(va)})
        order by day,search_id,item_id""").df()
    pairs = np.concatenate([np.load(MODEL / f"pairs{d}.npy") for d in va])
    mask = df.hi > 0
    assert np.array_equal(df.idx, np.arange(len(df)))
    df = df[mask].reset_index(drop=True)
    ref = pd.read_pickle(CACHE / f"{fold}.pkl")
    if gap_check:
        day4 = pd.read_pickle(WORK / "main.pkl").day == 4
        ref = ref.loc[day4].reset_index(drop=True)
        fold = "gap4"
    for key in KEY + ["target"]:
        np.testing.assert_array_equal(df[key], ref[key])
    df["base"] = ref.base
    df["tid"] = pairs[mask, 1]
    df["e5"] = np.concatenate([np.load(ROOT / f"e5_{d}.npy") for d in va])[mask]
    df["q"] = ref.q
    db.register("curr", df)
    db.execute(f"create view past as select * from read_parquet({paths(tr)})")
    for prefix, keys in [
        ("item", "item_id"),
        ("pair", "item_id,q"),
        ("query", "q"),
        ("cat", "category"),
    ]:
        stats = db.execute(f"""with counts as (
        select {keys},count(*) n,countif(target>0) a,countif(target=3) c,
        avg(pctr) p,{min(va)}-max(day) age, countif(day={max(tr)}) recent,
        countif(day={max(tr)} and target>0) ra
        from past group by {keys})
        select n,a,c,p,age,recent,ra from curr left join counts using({keys}) order by idx""").df()
        for col in stats:
            df[prefix + "_" + col] = stats[col].fillna(0).astype(float)
    db.close()
    print(fold, len(df), (df.item_n > 0).mean(), (df.pair_n > 0).mean(), flush=True)
    df.drop(columns=["q", "idx", "hi"]).to_pickle(WORK / f"{fold}.pkl")


def audit():
    db = connection()
    days = FOLDS["final"][0]
    db.execute(f"create view train as from read_parquet({paths(days)})")
    for name, key in [
        ("decile", "ntile(10) over(order by pctr,search_id,item_id)"),
        ("category", "category"),
        ("rank", "least(pctr_rank,11)"),
    ]:
        df = db.execute(f"""select bucket,count(*) shows,avg(pctr) score,avg((target>0)::int) action_rate,
        avg((target=3)::int) contact_rate from (select *,{key} bucket from train) group by bucket order by bucket""").df()
        df.to_csv(OUT / f"pctr_{name}.csv", index=False)
    print(
        db.execute(
            "select avg(pctr),avg((target>0)::int),corr(pctr,(target>0)::int) from train"
        ).fetchone(),
        flush=True,
    )
    print(
        db.execute(f"""select count(*),countif(item_id in (select item_id from train)),
    countif((item_id,q) in (select (item_id,q) from train)) from read_parquet({paths(FOLDS["final"][1])})""").fetchone(),
        flush=True,
    )
    db.close()


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for f in ("early", "repeat", "main"):
        build(f)
    audit()
