import unittest
from avito.diagnostics import errors


class DiagnosticTests(unittest.TestCase):
    def test_error_partition(self):
        chats = [dict(vertical="Goods", target=t, messages=[dict(side=False, text="10 или 20")])
                 for t in ("10", "10", "10", "NONE", "15")]
        stats = errors(chats, ["10", "NONE", "20", "20", "NONE"])
        self.assertEqual(stats["Goods"], dict(missed=1, false_positive=1,
                                              unavailable=1, wrong_span=1))
