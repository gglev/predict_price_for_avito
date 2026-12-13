from collections import Counter, defaultdict
from statistics import mean

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def evaluate(chats, predict):
    return score_pairs((chat, predict(chat["messages"])) for chat in chats)


def score_pairs(pairs):
    """Каждая пара содержит диалог с разметкой и ответ модели."""
    counts = defaultdict(Counter)
    for chat, pred in pairs:
        gold = chat["target"]
        if chat["vertical"] not in VERTICALS or not isinstance(pred, str) or not pred.strip():
            raise ValueError("Invalid category or empty prediction")
        stats = counts[chat["vertical"]]
        stats["P"] += pred != "NONE"
        stats["T"] += gold != "NONE"
        stats["C"] += pred == gold and gold != "NONE"

    results = {}
    for vertical in VERTICALS:
        stats = counts[vertical]
        p = stats["P"]
        t = stats["T"]
        c = stats["C"]
        results[vertical] = {
            "P": p, "T": t, "C": c,
            "precision": c / p if p else 0,
            "recall": c / t if t else 0,
            "f1": 2 * c / (p + t) if p + t else 0,
        }

    macro_f1 = mean(row["f1"] for row in results.values())
    return results, macro_f1
