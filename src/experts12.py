"""Train full-list LightGBM experts with time-separated validation."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from audit10 import CACHE
from compare4 import Metric
from features import FOLDS, KEY, ROOT
from improve import action_weights
from third import matrix

WORK = ROOT / "experts12"
DEST = ROOT.parent / "round12"
NAMES = ["cold", "history", "price", "repeat"]


def segments(df, g):
    hist = df.user_history_present.fillna(0).groupby(g).transform("max").to_numpy() > 0
    seen = df.user_item_views_7d.fillna(0).groupby(g).transform("max").to_numpy() > 0
    price = (
        df.user_logcat_median_view_price_7d.notna()
        .groupby(g)
        .transform("max")
        .to_numpy()
    )
    return np.select([seen, price, hist], [3, 2, 1], default=0)


def features(df, g):
    x = df.drop(columns=KEY + ["day", "target", "eligible"], errors="ignore").copy()
    views = x.user_item_views_7d.fillna(0)
    x["fresh"] = np.exp(-x.user_item_hours_since_view / 24)
    x["recent"] = x.fresh * np.log1p(views)
    x["budget"] = x.price_vs_user_logcat_median_7d.abs()
    x["budget_rank"] = x.budget.groupby(g).rank(pct=True)
    x["seen_count"] = (views > 0).groupby(g).transform("sum")
    return x


def run(fold):
    assert max(FOLDS[fold][0]) < min(FOLDS[fold][1])
    v = matrix(fold, False, ["past", "text"])
    v = v[v.groupby("search_id", sort=False).target.transform("max") > 0].reset_index(
        drop=True
    )
    ref = pd.read_pickle(CACHE / f"{fold}.pkl")
    for key in KEY + ["target"]:
        np.testing.assert_array_equal(v[key], ref[key])
    g = pd.factorize(v.search_id, sort=False)[0]
    seg = segments(v, g)
    vx = features(v, g)
    frame = v[
        [
            "search_id",
            "target",
            "day",
            "user_views_7d",
            "user_logcat_view_share_7d",
            "user_item_views_7d",
            "user_item_hours_since_view",
            "user_logcat_hours_since_view",
            "user_logcat_median_view_price_7d",
        ]
    ].copy()
    frame["seg"] = seg
    frame["base"] = ref.base
    start = np.r_[True, np.diff(g) != 0]
    base = Metric(frame)(frame.base.to_numpy())
    orig = frame.base.groupby(g).rank(ascending=False, method="first").to_numpy()
    seen = frame.user_item_views_7d.fillna(0).to_numpy() > 0
    y = frame.target.to_numpy()
    summary = []
    for i, name in enumerate(NAMES):
        m = seg[start] == i
        positive = (seg == i) & (y > 0)
        summary.append(
            [
                fold,
                name,
                m.sum(),
                base[m].mean(),
                (base[m] == 0).sum(),
                positive.sum(),
                (positive & seen).sum(),
                (positive & seen & (orig <= 10)).sum(),
                (positive & ~seen & (orig <= 10)).sum(),
            ]
        )
    stats = pd.DataFrame(
        summary,
        columns=[
            "fold",
            "segment",
            "groups",
            "r8",
            "misses",
            "actions",
            "seen_actions",
            "seen_hits",
            "unseen_hits",
        ],
    )
    stats.to_csv(DEST / f"{fold}.csv", index=False)
    print(stats.to_string(index=False), flush=True)
    del v, ref
    tr = matrix(fold, True, ["past", "text"])
    tg = pd.factorize(tr.search_id, sort=False)[0]
    ts = segments(tr, tg)
    x = features(tr, tg)
    assert x.columns.equals(vx.columns)
    label = tr.target.to_numpy(float)
    w = action_weights(label, tg)
    del tr
    for i, name in enumerate(["global", *NAMES]):
        keep = np.ones(len(x), bool) if not i else ts == i - 1
        ds = lgb.Dataset(
            x.loc[keep], label=(label[keep] > 0).astype(int), weight=w[keep]
        )
        model = lgb.train(
            {
                "objective": "binary",
                "num_leaves": 15,
                "learning_rate": 0.055,
                "min_data_in_leaf": 100,
                "lambda_l2": 10,
                "feature_fraction": 0.85,
                "num_threads": 5,
                "seed": 42,
                "verbosity": -1,
            },
            ds,
            num_boost_round=110 if not i or name == "price" else 70,
        )
        frame[name] = model.predict(vx, raw_score=True, num_threads=5)
        print(fold, name, int(keep.sum()), flush=True)
    frame.to_pickle(WORK / f"{fold}.pkl")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    for f in ("early", "repeat", "main"):
        run(f)
