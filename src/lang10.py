"""Bilingual lexical features and time-safe query/title associations."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import Stemmer
from rapidfuzz import fuzz, process

from audit10 import CACHE, rows
from features import FOLDS

STEM = Stemmer.Stemmer("russian")
BRANDS = """nike найк найки
adidas адидас
newbalance ньюбаланс ньюбэланс невбалланс
apple эпл аппл
iphone айфон
samsung самсунг
xiaomi ксиаоми сяоми
honor хонор
sony сони
bmw бмв
google гугл
puma пума
reebok рибок
asics асикс
wrangler вранглер
lenovo леново
asus асус
acer асер
huawei хуавей
redmi редми
oppo оппо
vivo виво
realme реалми
ipad айпад
macbook макбук
zara зара
bershka бершка
mango манго
uniqlo юникло
levis левис левайс
gucci гуччи
chanel шанель
lacoste лакост
timberland тимберленд
vans ванс
converse конверс
bosch бош
makita макита
toyota тойота
ford форд
audi ауди
mercedes мерседес
volkswagen фольксваген
playstation плейстейшн
nintendo нинтендо
jordan джордан
dell делл
nvidia нвидиа
geforce джифорс
rtx ртх
gtx гтх
galaxy галакси
dyson дайсон
sneakers кроссовки кросовки кеды trainers sneaker
laptop ноутбук ноут ноутбуки notebook
jeans джинсы
phone смартфон телефон smartphone
jacket куртка пуховик
shoes туфли обувь
boots сапоги ботинки
bag сумка
shirt рубашка
tshirt футболка
dress платье
pants брюки штаны trousers
watch часы
headphones наушники earphones
gpu видеокарта
monitor монитор
tablet планшет
tyre шины резина tire
bike велосипед
black черный чёрный
white белый
blue синий голубой
green зеленый
red красный
pink розовый
brown коричневый
beige бежевый
gray серый grey
yellow желтый
purple фиолетовый
men мужской мужские mens man
women женский женские womens woman
kids детский детские children
winter зимний зима
summer летний лето
leather кожа кожаный
cotton хлопок
wool шерсть
suede замша
silk шелк"""
RU = "йцукенгшщзхъфывапролджэячсмитьбю"
EN = "qwertyuiop[]asdfghjkl;'zxcvbnm,."
LAYOUT = str.maketrans(RU + EN, EN + RU)
TRANS = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            [
                "a",
                "b",
                "v",
                "g",
                "d",
                "e",
                "e",
                "zh",
                "z",
                "i",
                "y",
                "k",
                "l",
                "m",
                "n",
                "o",
                "p",
                "r",
                "s",
                "t",
                "u",
                "f",
                "h",
                "ts",
                "ch",
                "sh",
                "shch",
                "_",
                "y",
                "_",
                "e",
                "yu",
                "ya",
            ],
        )
    )
)


def stem(w):
    return STEM.stemWord(w.replace("ё", "е"))


groups = [s.split() for s in BRANDS.splitlines()]
names = [g[0] for g in groups]
alias = {stem(w): g[0] for g in groups for w in g}
brands = set(names[: names.index("sneakers")])
types = set(names[names.index("sneakers") : names.index("black")])
colors = set(names[names.index("black") : names.index("men")])
attrs = set(names[names.index("men") :])


@lru_cache(120000)
def word(w):
    s = stem(w)
    if s in alias:
        return alias[s]
    fixed = stem(w.translate(LAYOUT))
    if len(w) >= 4 and fixed in alias:
        return alias[fixed]
    if len(w) >= 5:
        near = process.extractOne(s, alias.keys(), scorer=fuzz.ratio, score_cutoff=88)
        if near:
            return alias[near[0]]
    return s.translate(TRANS).replace("_", "") or w


@lru_cache(45000)
def tokens(t):
    t = re.sub(
        r"\b(?:new\s+balance|(?:нев|нью|ньюу)\s+б[аеэ]лл?анс)\b", "newbalance", t
    )
    raw = set(re.findall(r"[а-яёa-z]+|\d+", t))
    norm = {word(w) for w in raw}
    phon = {
        re.sub("[aeiouy]", "", w.replace("ph", "f").replace("w", "v").replace("c", "k"))
        for w in norm
    }
    models = {
        word(prefix) + digits
        for prefix, digits in re.findall(r"\b([a-zа-я]{1,12})\s*(\d{2,5})\b", t)
    }
    return raw, norm, {p for p in phon if len(p) >= 3}, models


def overlap(a, b):
    return len(a & b) / max(len(a), 1)


def match(a, b, group):
    x = a & group
    y = b & group
    return int(bool(x & y)) if x and y else -1


def associations(days):
    # Only previous days. Each positive title contributes each word once.
    count = Counter()
    for day in days:
        a = rows(day)
        for q, t in a.loc[a.target > 0, ["q", "t"]].itertuples(index=False, name=None):
            count.update(
                (u, v)
                for u in tokens(q)[1]
                for v in tokens(t)[1]
                if u != v and min(len(u), len(v)) >= 3
            )
    return {pair: n for pair, n in count.items() if n >= 3}


def pair(q, t, links):
    a, x, p, m = tokens(q)
    b, y, r, n = tokens(t)
    nums = {v for v in x if v.isdigit()}
    sim = (
        max(
            (fuzz.ratio(u, v) for u in x if len(u) >= 4 for v in y if len(v) >= 4),
            default=0,
        )
        / 100
    )
    learned = [links.get((u, v), 0) for u in x - y for v in y - x]
    fuzzy_brand = (
        max((fuzz.ratio(u, v) for u in x for v in y & brands), default=0) / 100
    )
    return (
        overlap(a, b),
        overlap(x, y),
        overlap(p, r),
        sim,
        match(x, y, brands),
        match(x, y, types),
        match(x, y, colors),
        match(x, y, attrs),
        overlap(nums, y),
        overlap(m, n),
        len(x & y) - len(a & b),
        fuzzy_brand,
        max(learned, default=0),
        sum(v > 0 for v in learned),
    )


COLS = [
    "raw",
    "canonical",
    "phonetic",
    "fuzzy",
    "brand",
    "product",
    "color",
    "attributes",
    "numbers",
    "model",
    "added",
    "fuzzy_brand",
    "links",
    "support",
]


def build(fold):
    df = pd.read_pickle(CACHE / f"{fold}.pkl")
    links = associations(FOLDS[fold][0])
    print(fold, len(links), flush=True)
    data = np.asarray([pair(q, t, links) for q, t in zip(df.q, df.t)], dtype=np.float32)
    np.save(CACHE / f"{fold}.npy", data)
    print(fold, data.shape, flush=True)


if __name__ == "__main__":
    for fold in ("early", "repeat", "main"):
        build(fold)
