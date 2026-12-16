"""Strictly earlier same-day impressions, inferred from age of the same item."""

import sys

from features import DAYS, ROOT, connection


def history(db, day):
    path = (ROOT / f"day{day}.parquet").as_posix()
    dst = (ROOT / f"r3_past_{day}.parquet").as_posix()
    # The eligibility flag only aligns the filtered training rows. It is never a feature.
    db.execute(f"""copy (
      with a as (
        select search_id,item_id,day, item_age_days age,pctr,log_price lp,
            min(target) over s <> max(target) over s eligible,
            count(*) over i prior_impressions,
            count(*) over j prior_query,
            count(*) over h prior_context,
            item_age_days-max(item_age_days) over i elapsed_item,
            item_age_days-max(item_age_days) over j elapsed_query,
            item_age_days-min(item_age_days) over j span_query,
            pctr-avg(pctr) over i p_change,
            pctr-max(pctr) over j p_query_change,
            log_price-avg(log_price) over i price_change,
            pctr_rank-avg(pctr_rank) over j rank_change
        from '{path}'
        window s as (partition by search_id),
        i as (partition by item_id order by item_age_days groups between unbounded preceding and 1 preceding),
        j as (partition by item_id,q order by item_age_days groups between unbounded preceding and 1 preceding),
        h as (partition by item_id,q,user_views_7d order by item_age_days groups between unbounded preceding and 1 preceding)
      )
      select * exclude(age,pctr,lp),
          avg((prior_query>0)::int) over s prior_ratio,
          avg((prior_context>0)::int) over s context_ratio,
          prior_query-avg(prior_query) over s prior_diff,
          elapsed_query-median(elapsed_query) over s gap_diff
      from a window s as (partition by search_id)
      order by search_id,item_id) to '{dst}' (format parquet)""")
    print("history", day, flush=True)


if __name__ == "__main__":
    db = connection()
    for day in list(map(int, sys.argv[1:])) or DAYS:
        history(db, day)
