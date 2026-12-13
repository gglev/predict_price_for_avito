"""Count error types without saving chats or model inputs."""
from collections import Counter
from .candidates import extract
from .metrics import VERTICALS


def errors(chats, predictions):
    result = {v: Counter() for v in VERTICALS}
    for chat, price in zip(chats, predictions, strict=True):
        target = chat["target"]
        if price == target:
            continue
        if target == "NONE":
            reason = "false_positive"
        elif not any(s.text == target for s in extract(chat["messages"])):
            reason = "unavailable"
        elif price == "NONE":
            reason = "missed"
        else:
            reason = "wrong_span"
        result[chat["vertical"]][reason] += 1
    return result
