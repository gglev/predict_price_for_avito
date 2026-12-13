"""Generate out-of-fold predictions on train, grouped by the dialogue."""
import argparse
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import DATA_DIR, clean_train, read_chats
from .metrics import VERTICALS
from .model import PriceModel, SEED, choose, examples

GRID = [0.2, 0.3, 0.4, 0.5, 0.6]


def oof(chats, groups, neighbors, blend):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    strata = [x["vertical"] + str(x["target"] != "NONE") for x in chats]
    # Keep identical dialogues together even when their IDs differ.
    keys = [str(x["messages"]) for x in chats]
    for fold, (train, test) in enumerate(splitter.split(groups, strata, keys)):
        model = PriceModel(neighbors=neighbors, blend=blend)
        model.fit([groups[i] for i in train], [chats[i] for i in train])
        scores = model.score([groups[i] for i in test])
        for i, probs in zip(test, scores, strict=True):
            yield fold, chats[i], groups[i], probs


def compare(neighbors, semantic, explicit, blend):
    chats = clean_train(read_chats(DATA_DIR / "train.csv"))
    groups = [list(examples(x, semantic)) for x in chats]
    counts = defaultdict(lambda: np.zeros((3, 3), dtype=int))
    for fold, chat, group, probs in oof(chats, groups, neighbors, blend):
        gold = chat["target"]
        for threshold in GRID:
            price = choose(group, probs, threshold, explicit)
            counts[threshold, chat["vertical"]][fold] += [
                price != "NONE", gold != "NONE", gold == price != "NONE"
            ]
    print("threshold", *VERTICALS, "macro", "Services by fold")
    for threshold in GRID:
        f1 = []
        for v in VERTICALS:
            folds = counts[threshold, v]
            p, t, c = folds.sum(axis=0)
            f1.append(2 * c / (p + t))
        service = counts[threshold, "Services"]
        print(threshold, *[f"{x:.4f}" for x in f1], f"{np.mean(f1):.5f}",
              np.round(2 * service[:, 2] / service[:, :2].sum(axis=1), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--blend", type=float, default=0.0, help="Weight of gradient boosting")
    parser.add_argument("--neighbors", action="store_true")
    args = parser.parse_args()
    compare(args.neighbors, args.semantic, args.explicit, args.blend)
