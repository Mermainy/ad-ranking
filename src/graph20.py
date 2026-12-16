"""Two-hop similarities through earlier search impressions."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cache13 import paths
from features import FOLDS, ROOT, connection
from trials14 import load

WORK = ROOT / "graph20"
OUT = ROOT.parent / "round20"


def graph(past, now, key, limit=250):
    # Compress the graph to nodes occurring in the current candidate set.
    keys, nodes = pd.factorize(now[key], sort=False)
    groups = pd.factorize(now.search_id, sort=False)[0]
    h = nodes.get_indexer(past[key])
    take = (h >= 0) & (past[key].to_numpy() != "")
    h = h[take]
    searches = pd.factorize(past.search_id[take], sort=False)[0]
    labels = past.target.to_numpy()[take]
    shape = (past.search_id.nunique(), len(nodes))
    hits = csr_matrix((np.ones(len(h), np.float32), (searches, h)), shape=shape)
    hits.data[:] = 1.0
    actions = csr_matrix((labels.astype(np.float32), (searches, h)), shape=shape)
    actions.eliminate_zeros()
    counts = np.asarray(hits.sum(0)).ravel()
    gains = np.asarray(actions.sum(0)).ravel()
    weights = (counts <= limit) / np.sqrt(1 + counts)
    out = {"freq": counts[keys], "gain": gains[keys]}
    viewed = now.user_item_views_7d.fillna(0).to_numpy() > 0
    size = (groups.max() + 1, len(nodes))
    for label, mask in [("all", np.ones(len(now), bool)), ("seen", viewed)]:
        anchor = csr_matrix(
            (np.ones(mask.sum(), np.float32), (groups[mask], keys[mask])), shape=size
        )
        anchor.data[:] = 1
        anchor = anchor.multiply(weights).tocsr()
        anchor.eliminate_zeros()
        own = np.asarray(anchor[groups, keys]).ravel()
        overlap = anchor @ hits.T
        for field, matrix, diag in [
            ("shows", hits, counts),
            ("actions", actions, gains),
        ]:
            # Remove paths that use the candidate itself as their only bridge.
            total = np.empty(len(keys))
            for i in range(0, size[0], 256):
                start, stop = np.searchsorted(groups, [i, i + 256])
                product = overlap[i : i + 256] @ matrix
                total[start:stop] = np.asarray(
                    product[groups[start:stop] - i, keys[start:stop]]
                ).ravel()
            values = total - own * diag[keys]
            out[label + "_" + field] = np.where(values > 1e-4, values, 0)
        out[label + "_rate"] = out[label + "_actions"] / (1 + out[label + "_shows"])
    return pd.DataFrame(out).astype("float32")


def build(f):
    train, valid = FOLDS[f]
    assert max(train) < min(valid)
    now = load(f)
    assert now.day.min() == min(valid)
    with connection() as db:
        past = db.execute(
            f"""select search_id,item_id,t,target from read_parquet({paths(train)})"""
        ).df()
    assert not past.search_id.isin(now.search_id).any()
    pieces = []
    for key in ["item_id", "t"]:
        x = graph(past, now, key)
        print(
            f,
            key,
            ((x > 0).groupby(now.search_id).max().mean()).round(4).to_dict(),
            flush=True,
        )
        pieces.append(x.add_prefix(key + "_"))
    pd.concat([now[["search_id", "item_id"]], *pieces], axis=1).to_pickle(
        WORK / f"{f}.pkl"
    )


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    for f in ["early", "repeat", "main"]:
        build(f)
