"""Tokenize the same ordered query/title pairs as R8."""

import numpy as np
from tokenizers import Tokenizer

from download import MODEL
from features import ROOT, connection

WORK = ROOT / "cross19"


def build(day, tok):
    with connection() as db:
        df = db.execute(f"""select search_id,item_id,target,pctr,q,t from '{ROOT.as_posix()}/day{day}.parquet'
            qualify max(target) over(partition by search_id)>0 order by search_id,item_id""").df()
    df["key"] = df.groupby(["q", "t"], sort=False).ngroup()
    unique = df.drop_duplicates("key")
    ids = np.ones((len(unique), 80), dtype=np.int32)
    lens = np.zeros(len(unique), dtype=np.int32)
    for start in range(0, len(unique), 8192):
        pairs = [
            ("query: " + q, "passage: " + t)
            for q, t in zip(
                unique.q.iloc[start : start + 8192], unique.t.iloc[start : start + 8192]
            )
        ]
        for j, b in enumerate(tok.encode_batch(pairs), start):
            lens[j] = len(b.ids)
            ids[j, : lens[j]] = b.ids
    print(day, len(df), len(unique), lens.mean(), flush=True)
    np.savez(WORK / f"tokens{day}.npz", ids=ids, lens=lens)
    df.drop(columns=["q", "t"]).to_pickle(WORK / f"rows{day}.pkl")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tok.enable_truncation(max_length=80)
    for d in range(5):
        build(d, tok)
