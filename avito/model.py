"""Для каждого кандидата оцениваем, совпадёт ли он с итоговой ценой."""
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .boost import Boost
from .candidates import extract
from .cues import cues, explicit_bid
from .rules import OFFER, ACTION, OTHER, amount

SEED = 42


@dataclass
class Example:
    text: str
    context: str
    features: dict
    value: float
    neighbor: str
    intent: int


def normalize(text):
    text = re.sub(r"<[^>]+>", " ", text.lower().replace("ё", "е"))
    return re.sub(r"\s+", " ", re.sub(r"\d+", "0", text))


def examples(chat, semantic=False):
    messages = chat["messages"]
    spans = list(extract(messages))
    per_turn = Counter(s.index for s in spans)
    values = [amount(s.text) for s in spans]
    seller_text = " ".join(m["text"] for m in messages if m["side"])
    for i, span in enumerate(spans):
        raw = messages[span.index]["text"]
        left = normalize(raw[:span.start])
        right = normalize(raw[span.end:])
        context = "^" + left[-55:] + "@" + right[:55] + "$"
        digits = re.sub(r"\D", "", span.text)
        unit = re.sub(r"[\d\s.,]", "", span.text.lower())
        before = left.rstrip()
        after = right.lstrip()
        features = {
            "vertical": chat["vertical"],
            "unit": unit,
            "shape": re.sub(r"\d+", "N", span.text.lower()),
            "length": str(min(len(digits), 8)),
            "zeros": str(min(4, len(digits) - len(digits.rstrip("0")))),
            "value_bin": str(int(np.log10(max(1, values[i])))),
            "small": values[i] < 10,
            "year": 1950 <= values[i] <= 2035,
            "round": values[i] % 100 == 0,
            "currency": bool(re.search(r"[₽$€р]", unit)),
            "suffix": bool(unit),
            "first": i == 0,
            "last": i == len(spans) - 1,
            "only": len(spans) == 1,
            "single_turn": per_turn[span.index] == 1,
            "maximum": values[i] == max(values),
            "first_message": span.index == 0,
            "last_message": span.index == len(messages) - 1,
            "seller_mentions": span.text in seller_text,
            "alone": not (left + right).strip(" .?!,-"),
            "starts": not before,
            "ends": not after,
            "long": len(raw) > 80,
            "question": "?" in right,
            "left_edge": before[-1:],
            "right_edge": after[:1],
            "left_word": (re.findall(r"\w+", before) or [""])[-1],
            "right_word": (re.findall(r"\w+", after) or [""])[0],
            "offer": bool(OFFER.search(left)),
            "action": bool(ACTION.search(right)),
            "other": bool(OTHER.search(left)),
            "budget": bool(re.search(r"бюджет|рассчитыва|располага|пределах|уложи|на руках|максим", left[-38:])),
            "range_end": bool(re.search(r"0\s*[-–—]\s*$", left)),
            "range_start": bool(re.match(r"\s*[-–—]\s*0", right)),
        }
        if semantic:
            features.update(cues(messages, span, left, right, values[i]))
        nearby = []
        for j in (span.index - 1, span.index + 1):
            if 0 <= j < len(messages):
                role = "seller" if messages[j]["side"] else "buyer"
                snippet = normalize(messages[j]["text"])
                nearby.append(role + (snippet[-70:] if j < span.index else snippet[:70]))
            else:
                nearby.append("empty")
        yield Example(span.text, context, features, values[i], "|".join(nearby), explicit_bid(left, right))


class PriceModel:
    def __init__(self, neighbors=False, blend=0.0):
        if not 0 <= blend <= 1:
            raise ValueError("Blend must be between zero and one")
        self.blend = blend
        self.boost = Boost(SEED) if blend else None
        self.neighbors = neighbors
        self.dialogue = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=6)
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                          min_df=3, sublinear_tf=True)
        self.encoder = DictVectorizer()
        self.clf = LogisticRegression(alpha=0.25, solver="lbfgs", tol=1e-5, random_state=SEED, max_iter=300)

    def matrix(self, rows, fit=False):
        method = "fit_transform" if fit else "transform"
        context = getattr(self.vectorizer, method)([r.context for r in rows])
        metadata = getattr(self.encoder, method)([r.features for r in rows])
        blocks = [context * 2, metadata]
        if self.neighbors:
            blocks.append(getattr(self.dialogue, method)([r.neighbor for r in rows]))
        return hstack(blocks, format="csr")

    def fit(self, groups, chats):
        rows = [r for group in groups for r in group]
        y = [r.text == chat["target"] for group, chat in zip(groups, chats, strict=True)
             for r in group]
        if self.blend < 1:
            self.clf.fit(self.matrix(rows, fit=True), y)
        if self.boost:
            self.boost.fit(rows, y)
        return self

    def score(self, groups):
        rows = [r for group in groups for r in group]
        if not rows:
            return [[] for _ in groups]
        probs = np.zeros(len(rows))
        if self.blend < 1:
            probs += (1 - self.blend) * self.clf.predict_proba(self.matrix(rows))[:, 1]
        if self.boost:
            probs += self.blend * self.boost.predict(rows)
        return np.split(probs, np.cumsum([len(g) for g in groups])[:-1])


def choose(group, scores, threshold, explicit=False):
    # Сначала решаем, какие суммы учитывать. Из них выбираем самую большую.
    best_price = "NONE"
    best_rank = None
    for candidate, score in zip(group, scores, strict=True):
        accepted = score >= threshold
        if explicit and candidate.intent != 0:
            accepted = candidate.intent > 0
        if not accepted:
            continue

        # При равных суммах берём написание с большей оценкой модели.
        rank = (candidate.value, score)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_price = candidate.text
    return best_price
