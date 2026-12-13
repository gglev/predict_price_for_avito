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
