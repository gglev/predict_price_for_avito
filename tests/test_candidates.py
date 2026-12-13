import unittest
from avito.candidates import extract


class CandidateTests(unittest.TestCase):
    def test_exact_spans(self):
        for text, expected in [
            ("За 12,5к заберу?", ["12,5к"]),
            ("от 10 до 13 тысяч", ["10", "13 тысяч"]),
            ("15 000 ₽ или 14К?", ["15 000 ₽", "14К"]),
            ("1.500.000 и 2,1 млн", ["1.500.000", "2,1 млн"]),
            ("5\u00a0000\u00a0₽", ["5\u00a0000\u00a0₽"]),
            ("10-15 тыс. рублей", ["10", "15 тыс. рублей"]),
            ("пятьсот тысяч рублей", ["пятьсот тысяч рублей"]),
            ("<PHONE-#0> 500 торг?", ["500"]),
        ]:
            with self.subTest(text=text):
                spans = list(extract([dict(side=True, text="1000"), dict(side=False, text=text)]))
                self.assertEqual([s.text for s in spans], expected)
                for s in spans:
                    self.assertEqual(s.index, 1)
                    self.assertEqual(text[s.start:s.end], s.text)
