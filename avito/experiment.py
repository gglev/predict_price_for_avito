"""Сравниваем пороги на train. Каждый диалог оценивается на отложенной части."""
import argparse
from collections import defaultdict

from sklearn.model_selection import StratifiedGroupKFold

from .data import DATA_DIR, clean_train, read_chats
from .metrics import VERTICALS, score_pairs
from .model import PriceModel, SEED, choose, examples

FOLDS = 3
GRID = [0.2, 0.3, 0.4, 0.5, 0.6]


def oof(chats, groups, neighbors, blend):
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    strata = [x["vertical"] + str(x["target"] != "NONE") for x in chats]
    # Одинаковые переписки с разными ID должны попасть в одну часть.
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
    predictions = defaultdict(list)
    services_by_fold = defaultdict(list)
    for fold, chat, group, probs in oof(chats, groups, neighbors, blend):
        for threshold in GRID:
            price = choose(group, probs, threshold, explicit)
            predictions[threshold].append((chat, price))
            if chat["vertical"] == "Services":
                services_by_fold[threshold, fold].append((chat, price))

    print("threshold", *VERTICALS, "macro", "Services by fold")
    for threshold in GRID:
        rows, macro = score_pairs(predictions[threshold])
        scores = [f"{rows[v]['f1']:.4f}" for v in VERTICALS]
        services = []
        for fold in range(FOLDS):
            fold_rows, _ = score_pairs(services_by_fold[threshold, fold])
            services.append(round(fold_rows["Services"]["f1"], 3))
        print(threshold, *scores, f"{macro:.5f}", services)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--blend", type=float, default=0.0, help="Weight of gradient boosting")
    parser.add_argument("--neighbors", action="store_true")
    args = parser.parse_args()
    compare(args.neighbors, args.semantic, args.explicit, args.blend)
