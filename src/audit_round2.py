"""Audit validation predictions against daily labels in DuckDB."""

import json

import pandas as pd

from audit import audit
from improve import OUT

if __name__ == "__main__":
    scores = pd.read_csv(OUT / "validation.csv")
    results = []
    for row in scores[scores.seed == "mean"].itertuples():
        root = OUT / row.split
        (root / "metrics.json").write_text(
            json.dumps({"ndcg": row.score, "queries": row.n})
        )
        results.append(audit(row.split, "mean", root))
    pd.DataFrame(results).to_csv(OUT / "audit.csv", index=False)
