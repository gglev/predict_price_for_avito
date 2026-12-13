from collections import Counter, defaultdict
from statistics import mean

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def evaluate(chats, predict):
    counts = defaultdict(Counter)
    for chat in chats:
        gold = chat["target"]
        pred = predict(chat["messages"])
        stats = counts[chat["vertical"]]
        stats["P"] += pred != "NONE"
        stats["T"] += gold != "NONE"
        stats["C"] += pred == gold and gold != "NONE"

    results = {}
    for vertical in VERTICALS:
        p, t, c = (counts[vertical][key] for key in "PTC")
        results[vertical] = dict(P=p, T=t, C=c,
                                 precision=c / p if p else 0,
                                 recall=c / t if t else 0,
                                 f1=2 * c / (p + t) if p + t else 0)
    return results, mean(row["f1"] for row in results.values())
