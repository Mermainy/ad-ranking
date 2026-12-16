"""Text features without fitting a vocabulary on validation days."""

import itertools
import math
import re
import sys
from collections import Counter
from functools import lru_cache

import numpy as np
import Stemmer

from download import MODEL
from features import DAYS, ROOT, connection

stemmer = Stemmer.Stemmer("russian")
words = re.compile(r"[а-яёa-z]+|\d+")
sizes = {"xxs", "xs", "s", "m", "l", "xl", "xxl", "xxxl"} | {
    str(i) for i in range(32, 65)
}
brands = [
    "nike",
    "adidas",
    "reebok",
    "zara",
    "mango",
    "asics",
    "newbalance",
    "puma",
    "apple",
    "samsung",
    "iphone",
    "honor",
    "xiaomi",
    "sony",
    "gucci",
    "chanel",
    "lacoste",
    "huawei",
    "bosch",
    "makita",
    "toyota",
    "bmw",
    "ford",
    "audi",
]
aliases = {
    "найк": "nike",
    "зара": "zara",
    "адидас": "adidas",
    "айфон": "iphone",
    "самсунг": "samsung",
    "сяоми": "xiaomi",
    "хонор": "honor",
    "сони": "sony",
    "бмв": "bmw",
    "пумa": "puma",
    "гугл": "google",
}
attrs = [
    {"мужск", "женск", "девочк", "мальчик", "детск"},
    {"летн", "зимн", "осен", "весен", "демисезон"},
    {"черн", "бел", "красн", "син", "зелен", "бежев", "сер", "розов", "коричнев"},
    {"кож", "замш", "мех", "шерст", "хлопок", "текстил"},
    set(brands),
    sizes,
]


@lru_cache(maxsize=100000)
def tokenize(text):
    raw = words.findall(text.replace("ё", "е"))
    seq = stemmer.stemWords([aliases.get(w, w) for w in raw])
    s = set(seq)
    return seq, s, set(itertools.pairwise(seq)), [s & a for a in attrs]


def lexical(query, titles):
    q, qs, bigrams, qa = tokenize(query)
    docs = [tokenize(t) for t in titles]
    n = len(docs)
    freq = Counter(w for _, s, _, _ in docs for w in s)
    mean_len = max(sum(len(d[0]) for d in docs) / n, 1)
    idf = {k: math.log((n + 1) / (v + 0.5)) for k, v in freq.items()}
    for seq, s, bi, ta in docs:
        intersect = qs & s
        tf = Counter(seq)
        k = 1.2 * (0.25 + 0.75 * len(seq) / mean_len)
        bm = sum(idf[w] * tf[w] * 2.2 / (tf[w] + k) for w in intersect)
        values = [
            bm,
            len(intersect) / max(len(qs), 1),
            len(qs - s),
            len(bigrams & bi) / max(1, len(bigrams)),
            float(bool(q) and q[0] in s),
            float(bool(seq) and seq[0] in qs),
            sum(freq[w] for w in s) / max(1, len(s) * n),
            sum(idf[w] for w in s - qs),
            len(s - qs),
            len(seq) - len(s),
        ]
        for a, b in zip(qa, ta):
            values.append(0 if not a else 1 if not b else 2 if not a & b else 3)
        yield values


def run(db, day, vec):
    path = (ROOT / f"day{day}.parquet").as_posix()
    pairs = np.load(MODEL / f"pairs{day}.npy", mmap_mode="r")
    frame = db.execute(f"""select search_id,item_id,day,q,t,log_price,pctr,
       min(target) over(partition by search_id)<>max(target) over(partition by search_id) eligible
       from '{path}' order by search_id,item_id""").df()
    names = [
        "bm25",
        "stemmed",
        "unmatched",
        "bigram",
        "head_query",
        "head_title",
        "typical",
        "novelty",
        "other",
        "repeats",
        "gender",
        "season",
        "color",
        "material",
        "brand",
        "size",
        "centrality",
        "nearest",
        "top3_sim",
        "vs_sim_price",
        "vs_sim_pctr",
    ]
    out = np.zeros((len(frame), len(names)), dtype=np.float32)
    groups = frame.search_id.to_numpy()
    begins = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1], True])
    price = frame.log_price.to_numpy()
    p = frame.pctr.to_numpy()
    titles = frame.t.to_numpy()
    queries = frame.q.to_numpy()
    for i, j in itertools.pairwise(begins):
        out[i:j, :16] = list(lexical(queries[i], titles[i:j]))
        if j == i + 1:
            continue
        x = vec[pairs[i:j, 1]].astype(np.float32)
        sim = x @ x.T
        np.fill_diagonal(sim, 0)
        out[i:j, 16] = sim.sum(1) / (j - i - 1)
        np.fill_diagonal(sim, -2)
        top = sim.argsort(axis=1)[:, -min(3, j - i - 1) :]
        out[i:j, 17] = sim.max(1)
        out[i:j, 18] = np.take_along_axis(sim, top, axis=1).mean(1)
        out[i:j, 19] = price[i:j] - price[i + top].mean(1)
        out[i:j, 20] = p[i:j] - p[i + top].mean(1)
    assert np.isfinite(out).all()
    z = frame[["search_id", "item_id", "day", "eligible"]].copy()
    z[names] = out
    for col in ["bm25", "centrality", "stemmed"]:
        z[f"{col}_pct"] = z.groupby("search_id", sort=False)[col].rank(pct=True)
    dst = (ROOT / f"r3_text_{day}.parquet").as_posix()
    db.execute(f"copy z to '{dst}' (format parquet)")
    print(day, len(frame), out.mean(0)[:4], flush=True)


if __name__ == "__main__":
    db = connection()
    vec = np.load(MODEL / "t.npy", mmap_mode="r")
    for day in list(map(int, sys.argv[1:])) or DAYS:
        run(db, day, vec)
