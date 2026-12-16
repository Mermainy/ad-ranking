"""Build daily feature tables. Run from repository root."""

from pathlib import Path

import duckdb

ROOT = Path("artifacts/work")
DAYS = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]
FOLDS = {
    "main": ([0, 1, 2], [3, 4]),
    "repeat": ([0, 1], [2]),
    "final": (DAYS[:5], DAYS[5:]),
}
B = ["pctr", "log_price", "item_age_days", "category", "location_id"]
D = ["pctr_rank", "price_delta"]
E = ["word_share", "num_state", "empty_query", "empty_title", "tfidf"]
KEY = ["search_id", "item_id"]


def connection():
    ROOT.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "1300MB",
            "preserve_insertion_order": False,
        }
    )


def prepare():
    db = connection()
    for part in ["train", "test"]:
        label = "target" if part == "train" else "NULL::BIGINT as target"
        path = ROOT / f"{part}.parquet"
        db.execute(f"""
        COPY (SELECT search_id,item_id,day,{label}, pctr,ln(1.0+price) as log_price,
            item_age_days, category,location_id, COLUMNS('^user_'),
            price_vs_user_logcat_median_7d,
            lower(trim(coalesce(query,''))) as q,
            lower(trim(coalesce(title,''))) as t
        FROM read_csv('data/{part}.csv.gz', types={{'search_id':'VARCHAR',
          'item_id':'VARCHAR','query':'VARCHAR','title':'VARCHAR'}}))
        TO '{path.as_posix()}' (FORMAT parquet)""")
        db.execute(f"create view {part} as from '{path.as_posix()}'")
        print(
            part,
            db.execute(
                f"select day,count(*),count(target),min(target),max(target) from {part} group by day"
            ).fetchall(),
            flush=True,
        )
        for day in DAYS[:5] if part == "train" else DAYS[5:]:
            db.execute(f"""
            COPY (SELECT *,
              row_number() over(partition by search_id order by pctr desc,item_id)::int as pctr_rank,
              log_price - median(log_price) over(partition by search_id) as price_delta
            FROM {part} where day={day} ORDER BY search_id,item_id)
            TO '{ROOT.as_posix()}/day{day}.parquet' (FORMAT parquet,ROW_GROUP_SIZE 32768)""")
            print("day", day, flush=True)
    db.close()


if __name__ == "__main__":
    prepare()
