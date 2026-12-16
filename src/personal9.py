"""Temporal residual models with and without additional history signals."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FOLDS, ROOT
from rerank5 import prepare

CACHE = ROOT / "personal9"


def signals(x, g):
    basic = x[
        [
            "log_price",
            "price_delta",
            "price_pct",
            "item_age_days",
            "e5",
            "center_r4",
            "pos_r4",
            "pctr",
            "category",
        ]
    ].copy()
    hist = x.filter(regex="^user_|^price_vs_user_").copy()
    gap = x.price_vs_user_logcat_median_7d
    dist = gap.abs()
    focus = x.user_logcat_view_share_7d.fillna(0)
    seen = x.user_item_views_7d.fillna(0)
    fresh = np.exp(-x.user_item_hours_since_view / 24).fillna(0)
    conf = (
        focus
        * np.log1p(x.user_logcat_views_7d.fillna(0))
        * np.exp(-x.user_logcat_hours_since_view.fillna(168) / 48)
    )
    extra = pd.DataFrame(
        {
            "dist": dist,
            "dist_rank": dist.groupby(g).rank(pct=True),
            "dist_gap": dist - dist.groupby(g).transform("min"),
            "premium": gap.clip(lower=0),
            "discount": (-gap).clip(lower=0),
            "focus_price": conf * dist,
            "focus_similarity": conf * x.e5,
            "intent": conf,
            "seen_share": seen / (1 + x.user_views_7d),
            "recent_views": fresh * np.log1p(seen),
            "recent_price": fresh * dist,
            "seen_count": (seen > 0).groupby(g).transform("sum"),
            "seen_rank": seen.groupby(g).rank(method="min", ascending=False),
        }
    )
    return {
        "control": basic,
        "raw": pd.concat([basic, hist], axis=1),
        "personal": pd.concat([basic, hist, extra], axis=1),
    }


def fit(train, test, fold):
    x, y, g, w, b = train
    vx, _, vg, _, _ = test
    ref = signals(vx, vg)
    active = (
        vx.user_history_present.fillna(0).groupby(vg).transform("max").to_numpy() > 0
    )
    np.save(CACHE / f"{fold}_active.npy", active)
    for mode, frame in signals(x, g).items():
        ds = lgb.Dataset(frame, label=(y > 0).astype(int), weight=w, init_score=b - 3)
        outputs = {30: [], 90: []}
        for seed in (42, 123, 777):
            model = lgb.train(
                {
                    "objective": "binary",
                    "num_leaves": 12,
                    "learning_rate": 0.05,
                    "min_data_in_leaf": 100,
                    "lambda_l2": 10,
                    "seed": seed,
                    "verbosity": -1,
                    "bagging_fraction": 0.85,
                    "bagging_freq": 1,
                    "num_threads": 4,
                },
                ds,
                num_boost_round=90,
            )
            for n, values in outputs.items():
                values.append(
                    model.predict(
                        ref[mode], num_iteration=n, raw_score=True, num_threads=4
                    )
                )
        for n, values in outputs.items():
            residual = np.where(active, np.mean(values, axis=0), 0.0)
            assert np.isfinite(residual).all()
            np.save(CACHE / f"{fold}_{mode}_{n}.npy", residual)
        print(fold, mode, flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    FOLDS["early"] = ([0], [1])
    train, _ = prepare("early", np.inf)
    for prev, fold in [("early", "repeat"), ("repeat", "main")]:
        assert max(FOLDS[prev][1]) < min(FOLDS[fold][1])
        test, _ = prepare(fold, np.inf)
        fit(train, test, fold)
        train = test
