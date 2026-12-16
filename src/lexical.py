"""Exact character TF-IDF. One document per distinct text per role and split."""

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from features import FOLDS, ROOT, connection

WORDS = re.compile(r"\w+")
NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")


@lru_cache(8192)
def tokens(s):
    return set(WORDS.findall(s)), {x.replace(",", ".") for x in NUMBERS.findall(s)}


def lexical(q, t):
    w, n = tokens(q)
    v, m = tokens(t)
    state = 0 if not n else 1 if not m else 2 if not n & m else 3 if n - m else 4
    return len(w & v) / max(len(w), 1), state, not q, not t


def grams(text):
    return (text[i : i + k] for k in (3, 4, 5) for i in range(len(text) - k + 1))


def documents(db, days, field):
    paths = [(ROOT / f"day{day}.parquet").as_posix() for day in days]
    db.execute(f"select distinct {field} from read_parquet({paths}) where {field}<>''")
    while rows := db.fetchmany(20000):
        for row in rows:
            yield row[0]


def fit(db, days):
    df = Counter()
    count = 0
    for field in ("q", "t"):
        for doc in documents(db, days, field):
            df.update(set(grams(doc)))
            count += 1
    print("fit", days, count, len(df), flush=True)
    for key in df:
        df[key] = (1 + math.log((1 + count) / (1 + df[key]))) ** 2
    return df


def transform(db, day, idf, fold):
    @lru_cache(4096)
    def vector(s):
        x = Counter(grams(s))
        return x, math.sqrt(sum(v * v * idf.get(k, 0) for k, v in x.items()))

    db.execute(
        f"select q,t from '{ROOT.as_posix()}/day{day}.parquet' order by search_id,item_id"
    )
    chunks = []
    while rows := db.fetchmany(20000):
        batch = np.zeros((len(rows), 5), dtype="float32")
        for j, (q, t) in enumerate(rows):
            batch[j, :4] = lexical(q, t)
            a, na = vector(q)
            b, nb = vector(t)
            if na and nb:
                batch[j, 4] = sum(
                    a[k] * b[k] * idf.get(k, 0) for k in a.keys() & b.keys()
                ) / (na * nb)
        chunks.append(batch)
    values = np.concatenate(chunks)
    print(fold, day, values.mean(axis=0), flush=True)
    np.save(ROOT / f"{fold}_lex{day}.npy", values)
    vector.cache_clear()


def build(fold):
    db = connection()
    train, valid = FOLDS[fold]
    idf = fit(db, train)
    for day in train + valid:
        transform(db, day, idf, fold)
    db.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("fold", choices=list(FOLDS))
    build(parser.parse_args().fold)
