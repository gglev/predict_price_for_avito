import tempfile
import unittest
from pathlib import Path
from avito.submission import submit


class SubmissionTests(unittest.TestCase):
    def test_roundtrip(self):
        chats = [dict(chat_id="007", messages=[dict(side=False, text="За 12,5к?")])]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "answer.csv"
            submit(chats, ["12,5к"], output)
            for invalid in [["12500"], [""], [], ["NONE", "NONE"]]:
                with self.assertRaises(ValueError):
                    submit(chats, invalid, output)
            self.assertEqual(output.read_text(), 'chat_id,target_price\n007,"12,5к"\n')
