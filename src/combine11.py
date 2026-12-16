"""Measure the selected intent correction on top of R8 and R10."""

import pandas as pd

from check10 import correction
from compare import paired
from rank11 import DEST, Metric, adjust, data, fit, load


def intent(train, test):
    _, g, _, _, x = test
    protect = (x.seeks_special > 0) | (x.wants_broken > 0) | (x.wants_copy > 0)
    mask = (x["product"] > 1) & ~protect
    raw = fit(train, test, "intent", [20])[0]
    result = 0.1 * adjust(raw, g, mask.to_numpy())
    assert (result[protect] == 0).all()
    return result


def main():
    rows = []
    for prev, f in [("early", "repeat"), ("repeat", "main")]:
        test = load(f)
        metric = Metric(test[0])
        base = test[2]
        change = intent(load(prev), test)
        for label, s in [("R8", base), ("R10", base + correction(data(prev), data(f)))]:
            old = metric(s)
            new = metric(s + change)
            d = new - old
            rows.append(
                [
                    label,
                    f,
                    old.mean(),
                    new.mean(),
                    *paired(d),
                    int((d > 0).sum()),
                    int((d < 0).sum()),
                ]
            )
    report = pd.DataFrame(
        rows,
        columns=[
            "base",
            "fold",
            "old",
            "new",
            "delta",
            "low",
            "high",
            "wins",
            "losses",
        ],
    )
    print(report.to_string(index=False))
    report.to_csv(DEST / "combined.csv", index=False)


if __name__ == "__main__":
    main()
