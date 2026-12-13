import csv
import json
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("AVITO_DATA_DIR", "data")).expanduser()


def read_chats(path):
    """Сохраняем идентификаторы и текст разметки строками."""
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            row["messages"] = json.loads(row.pop("payload"))
            yield row


def clean_train(chats):
    """Keep one row per ID, dropping entire groups with inconsistent data."""
    first = {}
    conflicts = set()
    for chat in chats:
        key = chat["chat_id"]
        if first.setdefault(key, chat) != chat:
            conflicts.add(key)
    return [row for key, row in first.items() if key not in conflicts]
