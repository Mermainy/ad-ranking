"""Data integrity and feature checks on complete daily files."""

import numpy as np

from features import DAYS, FOLDS, ROOT, connection


def validate():
    db = connection()
    db.execute(f"create view all_days as from '{ROOT.as_posix()}/day*.parquet'")
    assert db.execute("select distinct day from all_days order by day").fetchall() == [
        (d,) for d in DAYS
    ]
    assert (
        db.execute("""select count(*) from (select search_id from all_days
       group by search_id having count(distinct day)<>1 or count(distinct category)<>1
       or count(*)<>count(distinct item_id) or count(search_id)<>count(*))""").fetchone()[
            0
        ]
        == 0
    )
    assert (
        db.execute("""select count(*) from all_days where
       (day<=4 and (target is null or target not in (0,1,3))) or (day>4 and target is not null)
        or pctr is null or not isfinite(log_price)""").fetchone()[0]
        == 0
    )
    for part in ["train", "test"]:
        cond = "day<=4" if part == "train" else "day>4"
        n = db.execute(f"select count(*) from all_days where {cond}").fetchone()[0]
        raw = db.execute(
            f"select count(*) from '{ROOT.as_posix()}/{part}.parquet'"
        ).fetchone()[0]
        assert n == raw
        print(part, n)
    for day in DAYS:
        n, errors = (
            db.execute(f"""select count(*),countif(pctr_rank<>expected or abs(median_delta)>1e-10)
            from (select *,row_number() over(partition by search_id order by pctr desc,item_id) expected,
            median(price_delta) over(partition by search_id) median_delta from all_days where day={day})""").fetchone()
        )
        assert errors == 0
        for fold, (train, valid) in FOLDS.items():
            assert max(train) < min(valid)
            if day in train + valid:
                file = ROOT / f"{fold}_lex{day}.npy"
                if file.exists():
                    a = np.load(file)
                    assert a.shape == (n, 5) and np.isfinite(a).all()
                    assert a.min() >= 0 and a[:, [0, 2, 3, 4]].max() <= 1.00001
        file = ROOT / f"e5_{day}.npy"
        if file.exists():
            a = np.load(file)
            assert a.shape == (n,) and np.isfinite(a).all() and np.abs(a).max() < 1.002
    print("All checks passed for available files")
    db.close()


if __name__ == "__main__":
    validate()
