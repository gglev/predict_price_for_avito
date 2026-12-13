import unittest
from avito.metrics import evaluate, VERTICALS


class MetricTests(unittest.TestCase):
    def test_exact_match_and_macro(self):
        chats = [dict(vertical=v, target="100", messages="100") for v in VERTICALS]
        for gold, pred in [("NONE", "NONE"), ("12,5к", "12500"),
                           ("NONE", "500"), ("10", "NONE")]:
            chats.append(dict(vertical="Goods", target=gold, messages=pred))
        rows, score = evaluate(chats, lambda value: value)
        self.assertEqual([rows["Goods"][k] for k in "PTC"], [3, 3, 1])
        self.assertAlmostEqual(score, (3 + 1 / 3) / 4)

    def test_bad_output(self):
        for pred in ["", " ", None]:
            with self.assertRaises(ValueError):
                evaluate([dict(vertical="Goods", target="NONE", messages=[])], lambda _: pred)
