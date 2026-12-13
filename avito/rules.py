"""A transparent reference for selecting a price from several spans."""
import re

from .candidates import extract
from .data import DATA_DIR, read_chats
from .metrics import evaluate

OFFER = re.compile(r"\b(?:за|до|дам|даю|могу|бюджет|предлагаю|максимум|готов|возьму|заберу|есть|уложиться)\s*[:=]?\s*$")
ACTION = re.compile(r"^\s*[,?!.-]?\s*(?:заб|беру|возьм|отда|отдад|уступ|готов|продад|соглас|предлаг|куплю|даю|могу|максимум)")
OTHER = re.compile(r"(?:скидк\w*|доплат\w*|доставк\w*|скинете|сбросите)\s*(?:в|на)?\s*$")
WORDS = {"полтора": 1.5, "два": 2, "две": 2, "три": 3, "пять": 5,
         "полтинник": 50, "пятьдесят": 50, "сотку": 100, "сто": 100,
         "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500}


def amount(text):
    """Approximate numeric value for comparison only."""
    match = re.match(r"[\d.,\s]+", text)
    if match:
        raw = re.sub(r"\s", "", match.group()).strip(".,")
        parts = re.split("[.,]", raw)
        number = float("".join(parts) if len(parts[-1]) == 3 or len(parts) > 2 else raw.replace(",", "."))
        unit = text[match.end():].lower()
    else:
        unit = text.lower()
        number = WORDS.get(unit.split()[0], 1)
    if "полмиллиона" in unit:
        return 500000
    if re.search("мл|мил|лям|^м$", unit):
        return number * 1_000_000
    if re.search(r"тыс|тыщ|^[тkк]", unit) and unit not in WORDS:
        return number * 1000
    return number


def predict(messages):
    accepted = []
    for span in extract(messages):
        text = messages[span.index]["text"].lower()
        left, right = text[:span.start], text[span.end:]
        if OTHER.search(left) or "актуальн" in right:
            continue
        if OFFER.search(left) or ACTION.search(right) or not (left + right).strip(" ?!."):
            accepted.append(span.text)
    return max(accepted, key=amount, default="NONE")


if __name__ == "__main__":
    print(evaluate(read_chats(DATA_DIR / "val.csv"), predict))
