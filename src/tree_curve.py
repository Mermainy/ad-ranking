"""Re-evaluate E along a longer training trajectory."""

import sys

import numpy as np

from rank import FOLDS, KEY, PARAMS, Path, cb, evaluate, load, pool

if __name__ == "__main__":
    for fold in sys.argv[1:]:
        tr, va = FOLDS[fold]
        dst = Path("artifacts/round2") / fold
        dst.mkdir(parents=True, exist_ok=True)
        p = pool(load(fold, tr, "E", True), True)
        model = cb.CatBoostRanker(**(PARAMS | {"iterations": 300}))
        model.fit(p)
        del p
        model.save_model(str(dst / "long.cbm"))
        v = load(fold, va, "E", False)
        p = pool(v, False)
        pred = v[KEY + ["day", "target"]].copy()
        del v
        for n, s in enumerate(
            model.staged_predict(p, eval_period=50, thread_count=6), 1
        ):
            pred["score"] = s
            np.save(dst / f"tree{n * 50}.npy", s)
            print(fold, n * 50, evaluate(pred).ndcg_at_10.mean(), flush=True)
