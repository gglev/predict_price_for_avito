import unittest
from avito.model import examples, choose


class ModelTests(unittest.TestCase):
    def test_features_do_not_use_label(self):
        chat = dict(vertical="Goods", messages=[dict(side=False, text="Могу 12,5к или 11000")])
        group = list(examples(chat))
        self.assertEqual(group, list(examples(dict(chat, target="11000"))))
        self.assertEqual(choose(group, [0.6, 0.9], 0.5), "12,5к")
        self.assertEqual(choose(group, [0.1, 0.2], 0.5), "NONE")
        self.assertEqual(choose([], [], 0.5), "NONE")

    def test_threshold_and_price_order(self):
        chat = dict(vertical="Services", messages=[dict(side=False, text="1000 или 1500")])
        group = list(examples(chat))
        self.assertEqual(choose(group, [0.8, 0.3], 0.4), "1000")
        self.assertEqual(choose(group, [0.8, 0.3], 0.3), "1500")
        self.assertEqual(choose(group, [0.2, 0.3], 0.4), "NONE")

    def test_explicit_intent(self):
        for text, scores, expected in [
            ("Скидку 500 сделаете?", [0.98], "NONE"),
            ("Доплата 5000?", [0.8], "NONE"),
            ("Цена 2400₽ актуальна?", [0.9], "NONE"),
            ("Дам 15 000 ₽|Хотя лучше за 14к", [0.01, 0.9], "15 000 ₽"),
            ("Дам 13000, доставка 600", [0.85, 0.9], "13000"),
            ("Бюджет от 10 до 13 тысяч", [0.07, 0.9], "13 тысяч"),
            ("Сколько будет за 500 штук?", [0.01], "NONE"),
        ]:
            with self.subTest(text=text):
                messages = [dict(side=False, text=t) for t in text.split("|")]
                group = list(examples(dict(vertical="Services", messages=messages)))
                self.assertEqual(choose(group, scores, 0.3, explicit=True), expected)

    def test_blend_bounds(self):
        from avito.model import PriceModel
        with self.assertRaises(ValueError):
            PriceModel(blend=1.1)

    def test_group_alignment(self):
        from avito.model import PriceModel
        chats = [dict(vertical="Goods", target=target,
                      messages=[dict(side=False, text=text)])
                 for text, target in [("за 500 заберу", "500"),
                                      ("2015 год", "NONE"),
                                      ("здравствуйте", "NONE")] * 5]
        groups = [list(examples(x)) for x in chats]
        scores = PriceModel().fit(groups, chats).score(groups)
        self.assertEqual(list(map(len, scores)), [1, 1, 0] * 5)
        self.assertGreater(scores[0][0], scores[1][0])
