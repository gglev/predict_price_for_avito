"""Find possible prices without modifying the source message."""
from dataclasses import dataclass
import re
from collections import Counter

from .data import DATA_DIR, read_chats
from .metrics import VERTICALS

# Keep decimal punctuation and grouped thousands inside a single span.
NUMBER = r"(?:\d+(?:[.,]\d+)?(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+(?:[.,]\d+)*)"
SCALE = r"(?:тыс(?:яч[аиу]?)?|тыщ[аиу]?|[ктk]|млн|миллион(?:а|ов)?|мил|мл|лям(?:а|ов)?|м)"
CURRENCY = r"(?:руб(?:лей|ля|ль)?|[рp]|доллар(?:а|ов)?|евро|[₽$€])"
SUFFIX = rf"(?:\.?\s*{SCALE}(?:\.?\s*{CURRENCY})?|\s*{CURRENCY})(?![а-яёa-z])"
WORDS = (r"\b(?:пятьдесят|полтора|пятьсот|двести|триста|четыреста|тысяч[ауи]|"
         r"миллион(?:а|ов)?|полмиллиона|лям|сотку|полтинник|сто|два|две|три|пять)\b")
PRICE = re.compile(rf"(?:{NUMBER}|{WORDS})(?:{SUFFIX})?", re.I)


@dataclass(frozen=True)
class Span:
    index: int
    start: int
    end: int
    text: str


def extract(messages):
    for index, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        for match in PRICE.finditer(text):
            start, end = match.span()
            # Ignore indices in anonymization placeholders like <NAME-#1>.
            if start and text[start - 1] == "#":
                continue
            if text[end:end+1] == "." and re.search(r"т\.\s*р$", match.group(), re.I):
                end += 1
            yield Span(index, start, end, text[start:end])


def coverage(chats):
    counts = Counter()
    for chat in chats:
        spans = list(extract(chat["messages"]))
        counts["chats"] += 1
        counts["candidates"] += len(spans)
        if chat["target"] != "NONE":
            hit = any(s.text == chat["target"] for s in spans)
            counts["positive"] += 1
            counts["hit"] += hit
            if len(spans) > 1:
                counts["multiple"] += 1
                counts["multi_hit"] += hit
    return counts


if __name__ == "__main__":
    for split in ("train", "val"):
        rows = list(read_chats(DATA_DIR / f"{split}.csv"))
        print(split, coverage(rows))
        for v in VERTICALS:
            print(v, coverage(x for x in rows if x["vertical"] == v))
