"""Run the same pipeline on validation and test without using validation labels to fit."""
import argparse
from collections import Counter

from .data import DATA_DIR, clean_train, read_chats
from .metrics import evaluate
from .diagnostics import errors
from .model import PriceModel, examples, choose
from .submission import submit


def report(chats, predictions):
    answers = iter(predictions)
    rows, macro = evaluate(chats, lambda _: next(answers))
    for name, row in rows.items():
        print(name, "P={P} T={T} C={C} precision={precision:.4f} recall={recall:.4f} F1={f1:.4f}".format(**row))
    print(f"Macro-F1 {macro:.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="Also write verified test predictions to this CSV")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--blend", type=float, default=0.0, help="Weight of gradient boosting")
    parser.add_argument("--neighbors", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    train = clean_train(read_chats(DATA_DIR / "train.csv"))
    groups = [list(examples(x, args.semantic)) for x in train]
    model = PriceModel(neighbors=args.neighbors, blend=args.blend).fit(groups, train)
    for split in (["val", "test"] if args.output else ["val"]):
        chats = list(read_chats(DATA_DIR / f"{split}.csv"))
        groups = [list(examples(x, args.semantic)) for x in chats]
        scores = model.score(groups)
        predictions = [choose(g, s, args.threshold, args.explicit) for g, s in zip(groups, scores)]
        if split == "val":
            report(chats, predictions)
            for name, counts in errors(chats, predictions).items():
                print(name, dict(counts))
        else:
            if len(chats) != 3349:
                raise ValueError("Unexpected test length")
            submit(chats, predictions, args.output)
            print("Checked", len(chats), "rows.", Counter(p != "NONE" for p in predictions))


if __name__ == "__main__":
    main()
