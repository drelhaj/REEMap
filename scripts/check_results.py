"""Verify provenance digests and reproduce the two national-map endpoint tables."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def check_policy(policy):
    groups = pd.read_csv(DATA / f"{policy}_groups.csv")
    scores = pd.read_csv(DATA / f"{policy}_spatial.csv")
    keys = ["fold", "target", "model"]
    assert not groups.duplicated(keys + ["group"]).any()
    derived = groups.groupby(keys).agg(
        groups=("group", "nunique"), auc=("auc", "mean"), recovery20=("r20", "mean")
    ).sort_index()
    expected = scores.set_index(keys).sort_index()[derived.columns]
    pd.testing.assert_index_equal(derived.index, expected.index)
    np.testing.assert_allclose(derived, expected, rtol=0, atol=1e-12)
    return len(expected)


if __name__ == "__main__":
    ledger = pd.read_csv(DATA / "result_sources.csv")
    for file, digest in zip(ledger.file, ledger.sha256):
        actual = hashlib.sha256((DATA / file).read_bytes()).hexdigest()
        assert actual == digest, f"Archive digest mismatch in {file}"
    for policy in ("original", "strict"):
        print(f"{policy}: reconciled {check_policy(policy)} model/fold/target rows")
