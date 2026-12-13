import unittest
from avito.data import clean_train


class DataTests(unittest.TestCase):
    def test_duplicates_and_conflicts(self):
        a = dict(chat_id="007", target="100")
        b = dict(chat_id="7", target="100")
        self.assertEqual(clean_train([a, b, b, a, dict(b, target="NONE")]), [a])
