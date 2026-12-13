import unittest
from avito.rules import predict, amount


class RuleTests(unittest.TestCase):
    def test_examples(self):
        for text, expected in [
            ("За 12,5к заберу?", "12,5к"),
            ("Бюджет от 10 до 13 тысяч", "13 тысяч"),
            ("Скидку 500 сделаете?", "NONE"),
            ("Сколько стоит ключ для Пежо 407?", "NONE"),
        ]:
            self.assertEqual(predict([dict(side=False, text=text)]), expected)

    def test_maximum(self):
        messages = [dict(side=False, text="Дам 15 000 ₽"),
                    dict(side=True, text="За 17 отдам"),
                    dict(side=False, text="Хотя лучше за 14к")]
        self.assertEqual(predict(messages), "15 000 ₽")
        self.assertEqual(amount("1.500.000"), 1500000)
        self.assertEqual(amount("12,5к"), 12500)
        self.assertEqual(amount("пятьсот тысяч"), 500000)
