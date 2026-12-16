"""Intent cues extracted independently from each query and title."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from audit10 import CACHE

PRODUCTS = [
    "шуб",
    "куртк",
    "костюм",
    "сапог",
    "дубленк",
    "плать",
    "сумк",
    "джинс",
    "пуховик",
    "диван",
    "пальто",
    "кроссовк",
    "комбинезон",
    "ботинк",
    "шкаф",
    "брюк",
    "перфоратор",
    "книг",
    "туфл",
    "коляск",
    "холодильник",
    "юбк",
    "телевизор",
    "стол",
    "пижам",
    "кроват",
    "шапк",
    "магнитол",
    "свитер",
    "кофточк",
    "жилет",
    "рубашк",
    "футболк",
    "свитшот",
    "худи",
    "кед",
    "босоножк",
    "дубленк",
    "халат",
    "бюстгальтер",
    "плащ",
    "куртк",
    "парка",
    "пиджак",
    "куртк",
    "пуховик",
    "толстовк",
    "шин",
    "диск",
    "колес",
    "бампер",
    "фар",
    "велосипед",
    "принтер",
    "монитор",
    "планшет",
    "ноутбук",
    "видеокарт",
    "смартфон",
    "наушник",
    "телефон",
]
CATEGORIES = re.compile(
    r"\b(?:" + "|".join(sorted(set(PRODUCTS), key=len, reverse=True)) + r")"
)
SPECIAL = re.compile(
    r"\b(чехол|чехл|кейс|case\b|пленк|защитн\w* стекл|ремеш|кабел|зарядн|зарядк|переходник|адаптер|держател|подставк|аксессуар|коробк|упаковк|запчаст|детал[ьи]|диспле|аккумулятор|шлейф|корпус|матриц|клавиатур|ремонт|починк|установк|замен[аыу]|обслуживан|прокат|аренд|пошив|доставк)"
)
BROKEN = re.compile(
    r"\b(?:на запчаст|под ремонт|неисправ|нерабоч|разбит|сломан|не включ|не работа|на разбор|дефект)"
)
COPY = re.compile(r"\b(?:копи[яию]|реплик|аналог\b|подделк|не оригинал|неоригинал)")
NEW = re.compile(r"\b(?:новая|новый|новое|новые|новых|новом|new|запечатан\w*)\b")
USED = re.compile(r"\b(?:б[ /]?у|бу|used|с пробегом|ношен\w*)\b")
MODEL = re.compile(
    r"\b(iphone|айфон|ipad|айпад|ps|пс|playstation|rtx|ртх|gtx|гтх|redmi|samsung galaxy|galaxy|s|a|rx|pixel)[ -]*(\d{1,4})(?!\d)"
)
FAMILY = {
    "айфон": "iphone",
    "айпад": "ipad",
    "пс": "ps",
    "playstation": "ps",
    "ртх": "rtx",
    "гтх": "gtx",
    "samsung galaxy": "galaxy",
}
EDITION = re.compile(
    r"(?<![а-яa-z])(pro|max|mini|plus|ultra|slim|плюс|про|мини|макс|ультра|ti|super|digital)(?![а-яa-z])"
)
SIZE = re.compile(r"\b(?:[2-5]\d|6[0-4]|xxs|xs|s|m|l|xl|xxl|xxxl)\b")
STORAGE = re.compile(r"\b(32|64|128|256|512|1024)\s*(?:gb|гб|гиг)")
GENDER = re.compile(r"\b(мужск|женск|детск|мальчик|девочк|men\b|women\b|kids\b)")
SYN = {
    "про": "pro",
    "мини": "mini",
    "макс": "max",
    "плюс": "plus",
    "ультра": "ultra",
    "чехл": "чехол",
    "case": "чехол",
    "men": "мужск",
    "women": "женск",
    "kids": "детск",
}
IGNORE = {
    "для",
    "на",
    "и",
    "в",
    "с",
    "от",
    "из",
    "продам",
    "продаю",
    "куплю",
    "размер",
    "р",
}


def norm(s):
    return s.replace("ё", "е").replace("б/у", "бу")


@lru_cache(60000)
def parse(text):
    s = norm(text)
    # Do not mistake a bundled accessory or "без ремонта" for the actual offer.
    head = re.split(r"\s+(?:с|без|в комплекте|плюс|\+)\s+", s, maxsplit=1)[0]
    special = SPECIAL.search(head)
    role = SYN.get(special[1], special[1]) if special else ""
    if role == "доставк" and special.start() > 0:
        role = ""
    broken = bool(BROKEN.search(head))
    fake = bool(COPY.search(head))
    condition = (
        "broken"
        if broken
        else "used"
        if USED.search(s)
        else "new"
        if NEW.search(s)
        else ""
    )
    models = {FAMILY.get(f, f) + n for f, n in MODEL.findall(s)}
    edition = {SYN.get(w, w) for w in EDITION.findall(s)} if models else set()
    products = {m.group() for m in CATEGORIES.finditer(s)}
    sizes = set(SIZE.findall(s)) if products and not models else set()
    tokens = [w for w in re.findall("[а-яa-z0-9]+", s) if w not in IGNORE]
    return (
        role,
        condition,
        fake,
        "оригинал" in s and not fake,
        models,
        edition,
        products,
        sizes,
        set(STORAGE.findall(s)),
        {SYN.get(w, w) for w in GENDER.findall(s)},
        tokens,
    )


def compare(q, t):
    if not q:
        return -1 if t else 0
    if not t:
        return 1
    return 3 if q & t else 2


def pair(query, title):
    a, b = parse(query), parse(title)
    role, trole = a[0], b[0]
    special = bool(role)
    bad = bool(trole and role != trole)
    broken = b[1] == "broken" and a[1] != "broken"
    fake = b[2] and not a[2]
    models, variants, product, size, storage, gender = [
        compare(a[i], b[i]) for i in range(4, 10)
    ]
    words = set(a[-1])
    other = set(b[-1])
    exact = bool(words) and words <= other
    conflict = (
        bad
        or broken
        or fake
        or models == 2
        or storage == 2
        or (models == 3 and a[5] != b[5])
    )
    return (
        special,
        bool(trole),
        bool(role and role == trole),
        bad,
        broken,
        fake,
        a[2],
        a[3],
        b[3],
        a[1] == "broken",
        b[1] == "new",
        b[1] == "used",
        bool(a[1] and a[1] == b[1]),
        models,
        variants,
        bool(a[5] - b[5]),
        bool(b[5] - a[5]),
        product,
        size,
        storage,
        gender,
        exact,
        len(words - other),
        len(other - words),
        a[-1][:1] == b[-1][:1],
        conflict,
        exact and not conflict,
    )


COLS = [
    "seeks_special",
    "offers_special",
    "same_role",
    "wrong_role",
    "broken",
    "replica",
    "wants_copy",
    "wants_original",
    "original",
    "wants_broken",
    "new",
    "used",
    "same_condition",
    "model",
    "variant",
    "missing_variant",
    "extra_variant",
    "product",
    "size",
    "storage",
    "gender",
    "exact",
    "missing",
    "extra",
    "first",
    "conflict",
    "clean_exact",
]


def build(fold):
    df = pd.read_pickle(CACHE / f"{fold}.pkl")
    z = np.asarray([pair(q, t) for q, t in zip(df.q, df.t)], dtype=np.float32)
    np.save(CACHE / f"intent_{fold}.npy", z)
    print(fold, z.shape, dict(zip(COLS, z.sum(0).astype(int).tolist())), flush=True)


if __name__ == "__main__":
    for fold in ("early", "repeat", "main"):
        build(fold)
