import unittest
from avito.baseline import predict


class BaselineTests(unittest.TestCase):
    def test_seller_only(self):
        self.assertEqual(predict([{"side": True, "text": "За 100"}]), "NONE")

    def test_last_buyer_number(self):
        messages = [{"side": False, "text": "Дам 50 или 60"},
                    {"side": True, "text": "Хочу 80"},
                    {"side": False, "text": "Дорого"}]
        self.assertEqual(predict(messages), "60")
