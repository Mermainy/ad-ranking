"""Candidate features computed strictly within a single search, before label filtering."""

import sys

from features import DAYS, ROOT, connection


# Collapse variants such as c.p. company / cp company and зара / zara.
def norm(col):
    text = f"replace(replace(replace(replace(replace({col},'щ','sh'),'ш','sh'),'ч','ch'),'ю','yu'),'я','ya')"
    text = (
        f"translate({text}, 'абвгдеёзийклмнопрстуфхцэыьъ', 'abvgdeeziiklmnoprstufhcey')"
    )
    return f"trim(regexp_replace(replace({text},'.',''),'[^a-z0-9]+',' ','g'))"


def extra(db, day):
    path = (ROOT / f"day{day}.parquet").as_posix()
    # Row order is fixed by the same composite key used in rank.load.
    db.execute(f"""create or replace temp table x as select search_id,item_id,log_price lp,
        item_age_days age,pctr p,user_logcat_views_7d u,user_logcat_hours_since_view hu,
        price_vs_user_logcat_median_7d pr,user_item_views_7d uv,
        q,t,{norm("q")} as nq,{norm("t")} as nt
        from '{path}'""")
    db.execute("""create or replace temp table bags as
        select search_id,item_id,
        list_distinct(regexp_extract_all(nq,'[a-z]+|[0-9]+')) qw,
        list_distinct(regexp_extract_all(nt,'[a-z]+|[0-9]+')) tw,
        list_distinct(regexp_extract_all(q,'[0-9]+')) qn,
        list_distinct(regexp_extract_all(t,'[0-9]+')) tn
        from x""")
    db.execute("""create or replace temp table overlap as
        select search_id,item_id,len(qw) qlen,len(tw) tlen,len(list_intersect(qw,tw)) common,
        len(qn) qnum,len(tn) tnum,len(list_intersect(qn,tn)) matched,
        list_intersect(list_transform(qw,lambda w: left(w,4)),list_transform(tw,lambda w: left(w,4))) stems,
        list_intersect(qw,tw) shared
        from bags""")
    db.execute("""create or replace temp table rare as
        with words as (select search_id,item_id,unnest(shared) w from overlap),
        freq as (select *,count(*) over(partition by search_id,w) df from words)
        select search_id,item_id,sum(1.0/df) rarity,min(df) rarest
        from freq group by 1,2""")
    # Use one window partition at a time to keep peak memory bounded.
    db.execute("""create or replace temp table rel as select search_id,item_id,
        count(*) over g group_size, count(*) over(partition by search_id,t) title_count,
        count(*) over(partition by search_id,lp) price_count,
        percent_rank() over(partition by search_id order by lp) price_pct,
        percent_rank() over(partition by search_id order by age) age_pct,
        log2(1+age)-avg(log2(1+age)) over g age_gap,
        p-max(p) over g p_gap,(p-avg(p) over g)/nullif(stddev_pop(p) over g,0) p_z,
        p-lag(p) over(partition by search_id order by p desc,item_id) p_prev,
        p-lead(p) over(partition by search_id order by p desc,item_id) p_next,
        stddev_pop(p) over g p_sd,stddev_pop(lp) over g price_sd,
        u-max(u) over g view_gap,hu-min(hu) over g time_gap,
        abs(pr) abs_pref,abs(pr)-min(abs(pr)) over g pref_gap,
        count(*) over(partition by search_id,u) history_count,
        uv/nullif(max(uv) over g,0) as repeat_share
        from x window g as (partition by search_id)""")
    db.execute(f"""copy (select search_id,item_id,rel.* exclude(search_id,item_id),
        length(q) query_chars,length(t) title_chars,
        contains(nt,nq)::int phrase,contains(replace(nt,' ',''),replace(nq,' ',''))::int compact,
        qlen,tlen,common,qlen-common missing_words,common/greatest(qlen+tlen-common,1) jac,
        common/greatest(tlen,1) precision_words,
        len(stems)/greatest(qlen,1) stem_share, qnum,tnum,matched, qnum-matched missing_num,
        coalesce(rarity,0) rarity,rarest,
        (left(nt,4)=left(nq,4))::int first_match
        from x join rel using(search_id,item_id) join overlap using(search_id,item_id)
        left join rare using(search_id,item_id) order by search_id,item_id)
        to '{ROOT.as_posix()}/extra{day}.parquet' (format parquet)""")
    for name in ["rare", "bags", "overlap", "rel", "x"]:
        db.execute(f"drop table {name}")
    print("extra", day, flush=True)


if __name__ == "__main__":
    db = connection()
    for day in list(map(int, sys.argv[1:])) or DAYS:
        extra(db, day)
