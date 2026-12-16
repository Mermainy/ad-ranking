"""Build a submission and check the actual decoded Stepik positions."""

import base64
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from features import KEY

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from pack_submission import (
    HEADER,
    align_predictions,
    index_format,
    pack_submission,
    test_fingerprint,
)


def submit(variant, root=Path("artifacts")):
    types = {k: "string" for k in KEY}
    sample = pd.read_csv(
        "data/sample_submission.csv", dtype=types, keep_default_na=False
    )[KEY]
    pred = pd.read_csv(
        root / "final" / variant / "scores.csv.gz",
        dtype=types,
        usecols=KEY + ["score"],
    )
    aligned = align_predictions(sample, pred)
    aligned.to_csv(root / "submission.csv", index=False)
    test = pd.read_csv(
        "data/test.csv.gz", usecols=KEY, dtype=types, keep_default_na=False
    )
    assert len(test) == 979632
    disk = pd.read_csv(root / "submission.csv", dtype=types)
    verified = align_predictions(test, disk)
    packed = pack_submission(verified)
    h, checksum, code = packed.splitlines()
    sorted_rows = verified.sort_values(KEY)
    assert h == HEADER and checksum == test_fingerprint(sorted_rows)
    groups = sorted_rows.groupby("search_id", sort=False)
    dtype = index_format(groups.size().max())
    decoded = np.frombuffer(zlib.decompress(base64.b64decode(code)), dtype=dtype)
    sorted_rows["idx"] = groups.cumcount()
    expected = sorted_rows.sort_values(
        ["search_id", "score"], ascending=[True, False], kind="stable"
    )
    expected = expected.groupby("search_id", sort=False).head(10)
    np.testing.assert_array_equal(decoded, expected.idx.to_numpy())
    (root / "submission-top10.txt").write_text(packed, encoding="ascii")
    print(variant, len(test), len(groups), len(decoded), len(packed))


if __name__ == "__main__":
    submit(Path("artifacts/selected.txt").read_text().strip())
