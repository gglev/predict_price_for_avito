"""Write a submission only after checking a full CSV round trip."""
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import DATA_DIR, read_chats

HEADER = ["chat_id", "target_price"]


def validate(path, chats):
    by_id = {chat["chat_id"]: chat for chat in chats}
    if len(by_id) != len(chats):
        raise ValueError("Duplicate input ID")
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Wrong header")
        for key, price in reader:
            if key not in by_id:
                raise ValueError("Duplicate or unknown ID")
            messages = by_id.pop(key)["messages"]
            if not price.strip() or price != price.strip():
                raise ValueError("Empty or untrimmed price")
            if price != "NONE" and not any(
                not m["side"] and price in m["text"] for m in messages
            ):
                raise ValueError("Not a buyer span")
        if by_id:
            raise ValueError("Missing IDs")


def submit(chats, predictions, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False)
    tmp = Path(file.name)
    try:
        with file:
            writer = csv.writer(file)
            writer.writerow(HEADER)
            for chat, price in zip(chats, predictions, strict=True):
                writer.writerow([chat["chat_id"], price])
        validate(tmp, chats)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    from .rules import predict

    test = list(read_chats(DATA_DIR / "test.csv"))
    if len(test) != 3349:
        raise ValueError("Unexpected test size")
    submit(test, [predict(x["messages"]) for x in test], "artifacts/rules.csv")
