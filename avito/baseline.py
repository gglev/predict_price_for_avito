import argparse
import re

from .data import DATA_DIR, read_chats
from .metrics import evaluate


def predict(messages):
    result = "NONE"
    for message in messages:
        if message["side"] is False:
            numbers = re.findall(r"\d+", message["text"])
            if numbers:
                result = numbers[-1]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default=DATA_DIR / "val.csv")
    results, score = evaluate(read_chats(parser.parse_args().path), predict)
    print("vertical P T C precision recall F1")
    for name, row in results.items():
        print(name, "{P} {T} {C} {precision:.4f} {recall:.4f} {f1:.4f}".format(**row))
    print(f"Macro-F1 {score:.6f}")
