"""Run the same pipeline on validation and test without using validation labels to fit."""
import argparse
from pathlib import Path

from .data import DATA_DIR, clean_train, read_chats
from .metrics import score_pairs
from .diagnostics import errors
from .model import PriceModel, examples, choose
from .submission import submit


def report(chats, predictions):
    rows, macro = score_pairs(zip(chats, predictions, strict=True))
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
    parser.add_argument("--services-threshold", type=float)
    args = parser.parse_args()
    if any(t is not None and not 0 <= t <= 1 for t in (args.threshold, args.services_threshold)):
        parser.error("Threshold must be between zero and one")
    if args.output:
        inputs = {(DATA_DIR / f"{s}.csv").resolve() for s in ("train", "val", "test")}
        if Path(args.output).resolve() in inputs:
            parser.error("Output must not overwrite an input file")
    train = clean_train(read_chats(DATA_DIR / "train.csv"))
    groups = [list(examples(x, args.semantic)) for x in train]
    model = PriceModel(neighbors=args.neighbors, blend=args.blend).fit(groups, train)
    for split in (["val", "test"] if args.output else ["val"]):
        chats = list(read_chats(DATA_DIR / f"{split}.csv"))
        groups = [list(examples(x, args.semantic)) for x in chats]
        scores = model.score(groups)
        predictions = []
        for chat, group, probs in zip(chats, groups, scores, strict=True):
            threshold = args.threshold
            if chat["vertical"] == "Services" and args.services_threshold is not None:
                threshold = args.services_threshold
            predictions.append(choose(group, probs, threshold, args.explicit))
        if split == "val":
            report(chats, predictions)
            for name, counts in errors(chats, predictions).items():
                print(name, dict(counts))
        else:
            if len(chats) != 3349:
                raise ValueError("Unexpected test length")
            submit(chats, predictions, args.output)
            found = sum(p != "NONE" for p in predictions)
            print(f"Checked {len(chats)} rows, {found} prices in {args.output}")


if __name__ == "__main__":
    main()
