"""Time-separated R14 duplicate, R15 apparel and R17 query specialists."""

import re
from functools import lru_cache

import lightgbm as lgb
import numpy as np
import pandas as pd

from audit10 import CACHE
from cache13 import FOLDS, WORK, connection, paths
from compare import paired
from compare4 import Metric
from improve import action_weights
from intent11 import COLS as INTENT
from lang10 import COLS as LANG
from shift16 import OUT


def load(f):
    a = pd.read_pickle(WORK / f"{f}.pkl")
    ref = pd.read_pickle(CACHE / f"{f}.pkl")
    for col in ["search_id", "item_id"]:
        np.testing.assert_array_equal(a[col], ref[col])
    a["q"] = ref.q
    a["t"] = ref.t
    a["rank"] = a.groupby("search_id", sort=False).base.rank(
        ascending=False, method="first"
    )
    a["score"] = a.base - a.groupby("search_id").base.transform("mean")
    return a


def duplicate(a):
    g = a.groupby(["search_id", "tid"], sort=False)
    size = g.base.transform("size")
    cols = [
        "log_price",
        "item_age_days",
        "pctr",
        "price_vs_user_logcat_median_7d",
        "user_item_views_7d",
        "score",
    ]
    z = a[cols]
    delta = z - g[cols].transform("mean")
    rank = g[cols].rank(pct=True)
    dist = z.price_vs_user_logcat_median_7d.abs()
    x = pd.concat(
        [common(a), delta.add_prefix("diff_"), rank.add_prefix("within_")], axis=1
    )
    x["nearest_price"] = dist - dist.groupby([a.search_id, a.tid]).transform("min")
    x["size"] = size
    x["span"] = g.log_price.transform("max") - g.log_price.transform("min")
    return x, ((size > 1) & a.t.ne("")).to_numpy()


def reorder(base, groups, s):
    # Reuse exactly the original score slots within each title group.
    old = np.lexsort((-base, groups))
    new = np.lexsort((-base, -s, groups))
    out = base.copy()
    out[new] = base[old]
    return out


def common(a):
    return a[
        [
            "score",
            "rank",
            "pctr",
            "pctr_rank",
            "log_price",
            "price_delta",
            "item_age_days",
            "category",
            "e5",
            "user_item_views_7d",
            "price_vs_user_logcat_median_7d",
        ]
    ].copy()


SIZES = {
    "xxs": 40,
    "xs": 42,
    "s": 44,
    "m": 46,
    "l": 48,
    "xl": 50,
    "xxl": 52,
    "xxxl": 54,
}


@lru_cache(120000)
def clothes(t):
    t = t.replace("ё", "е")
    n = {int(v) for v in re.findall(r"(?<!\d)(3[2-9]|[45]\d|6[0-4])(?!\d)", t)}
    shoe = bool(re.search("сапог|туфл|ботин|кроссов|обув|кед", t))
    sizes = set(re.findall(r"\bx{0,3}[ls]\b|\bm\b", t))
    attrs = [
        set(re.findall(p, t))
        for p in (
            r"зим|демисез|осен|весен|летн",
            r"мех|норк|замш|кож|шерст|кашемир|пух|хлоп|трикотаж|овчин|джинс",
            r"оверсайз|удлин|коротк|длинн|притал|прям|капюш|пояс|воротник|авиатор|широк",
            r"черн|бел|серый|серое|серая|коричнев|красн|беж|зелен|розов|син[ия]|голуб",
        )
    ]
    return n, sizes, shoe, attrs


def attributes(q, t):
    n, s, shoe, a = clothes(q)
    m, u, foot, b = clothes(t)
    gap = min((abs(i - j) for i in n for j in m), default=-1)
    approx = min(
        (
            abs(i - SIZES[j])
            for nums, letters in [(n, u), (m, s)]
            for i in nums
            for j in letters
            if j in SIZES
        ),
        default=-1,
    )
    return [
        len(n),
        len(m),
        gap,
        bool(n & m),
        bool(s & u),
        approx if not (shoe or foot) else -1,
        shoe,
        foot,
    ] + [0 if not v else 1 if not w else 2 if not v & w else 3 for v, w in zip(a, b)]


def apparel(a, f):
    mask = a.category.to_numpy() == 27
    idx = np.flatnonzero(mask)
    z = pd.DataFrame(
        [attributes(q, t) for q, t in zip(a.q.iloc[idx], a.t.iloc[idx])],
        index=idx,
        dtype=float,
    ).add_prefix("fashion_")
    lang = pd.DataFrame(np.load(CACHE / f"{f}.npy"), columns=LANG).add_prefix("lang_")
    intent = pd.DataFrame(np.load(CACHE / f"intent_{f}.npy"), columns=INTENT)
    return pd.concat([common(a), z, lang, intent], axis=1), mask


def profile(a, f):
    days, valid = FOLDS[f]
    assert max(days) < min(valid)
    db = connection()
    past = db.execute(
        f"""select q,t,log_price,item_age_days,pctr,target from read_parquet({paths(days)}) where target>0"""
    ).df()
    db.close()
    by = past.groupby("q")
    x = common(a)
    for k in ["log_price", "item_age_days", "pctr"]:
        d = a[k] - a.q.map(by[k].median())
        x[k + "_offset"] = d
        x[k + "_abs"] = d.abs()
        x[k + "_scaled"] = d / (a.q.map(by[k].std()) + 0.1)
    count = a.q.map(by.size())
    x["support"] = count
    x["contact_fraction"] = a.q.map(by.target.mean())
    x["title_repeat"] = (
        pd.MultiIndex.from_frame(a[["q", "t"]])
        .map(past.groupby(["q", "t"]).size())
        .fillna(0)
        .to_numpy()
    )
    from collections import Counter, defaultdict

    counts = defaultdict(Counter)
    for q, t in zip(past.q, past.t):
        counts[q].update(set(t.split()) - set(q.split()))
    x["extra_words"] = [
        sum(counts[q][w] for w in set(t.split()) - set(q.split())) if q in counts else 0
        for q, t in zip(a.q, a.t)
    ] / count
    return x, count.notna().to_numpy()


def run(stage):
    previous = None
    records = []
    scores = {}
    for f in ("early", "repeat", "main"):
        a = load(f)
        if stage == 14:
            x, mask = duplicate(a)
        elif stage == 15:
            x, mask = apparel(a, f)
        else:
            x, mask = profile(a, f)
        if previous is not None:
            prev, px, pm = previous
            assert prev.day.max() < a.day.min()
            b = a.base.to_numpy()
            metric = Metric(a)
            ref = metric(b)
            np.testing.assert_allclose(
                ref.mean(),
                0.3160069001248824 if f == "repeat" else 0.30903131283689805,
                rtol=0,
                atol=1e-12,
            )
            g = pd.factorize(prev.search_id, sort=False)[0]
            y = prev.target.to_numpy(float)
            w = action_weights(y, g)
            groups = pd.factorize(pd.MultiIndex.from_frame(a[["search_id", "tid"]]))[0]
            for name in ("control", "expert"):
                cols = common(a).columns if name == "control" else x.columns
                ds = lgb.Dataset(
                    px.loc[pm, cols],
                    label=(y[pm] > 0).astype(int),
                    weight=w[pm],
                    init_score=prev.score.to_numpy()[pm] - 3,
                )
                for n in (25, 90):
                    model = lgb.train(
                        {
                            "objective": "binary",
                            "num_threads": 4,
                            "num_leaves": 10,
                            "learning_rate": 0.05,
                            "min_data_in_leaf": 60,
                            "lambda_l2": 10,
                            "verbosity": -1,
                        },
                        ds,
                        num_boost_round=n,
                    )
                    raw = np.zeros(len(a))
                    raw[mask] = model.predict(
                        x.loc[mask, cols], raw_score=True, num_threads=4
                    )
                    for alpha in (0.15, 0.4, 0.8, 1.0):
                        s = b + alpha * raw
                        if stage == 14:
                            s = reorder(b, groups, s)
                        d = metric(s) - ref
                        scores[f, name, n, alpha] = d
                        np.save(WORK / f"add{stage}_{f}_{name}_{n}_{alpha}.npy", s - b)
                        records.append(
                            [
                                f,
                                name,
                                n,
                                alpha,
                                ref.mean(),
                                ref.mean() + d.mean(),
                                d.mean(),
                                (d - scores[f, "control", n, alpha]).mean(),
                                int((d > 0).sum()),
                                int((d < 0).sum()),
                            ]
                        )
            print(stage, f, mask.sum(), flush=True)
        previous = a, x, mask
    frame = pd.DataFrame(
        records,
        columns=[
            "fold",
            "mode",
            "trees",
            "alpha",
            "r8",
            "ndcg",
            "delta",
            "vs_control",
            "wins",
            "losses",
        ],
    )
    res = frame[frame["mode"] == "expert"].groupby(["trees", "alpha"]).delta.min()
    key = res.idxmax()
    for f in ("repeat", "main"):
        m = (
            (frame.fold == f)
            & (frame["mode"] == "expert")
            & (frame.trees == key[0])
            & (frame.alpha == key[1])
        )
        frame.loc[m, ["low", "high"]] = paired(scores[f, "expert", *key])[1:]
    print(frame.dropna().to_string(index=False), flush=True)
    frame.to_csv(OUT / f"r{stage}.csv", index=False)


if __name__ == "__main__":
    for stage in (14, 15, 17):
        run(stage)
