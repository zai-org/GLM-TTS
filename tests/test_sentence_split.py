import unittest
from unittest.mock import patch

from cosyvoice.utils.frontend_utils import split_hard, split_into_units


class HardSplitTest(unittest.TestCase):
    @patch("cosyvoice.utils.frontend_utils.count_syllables", return_value=4)
    def test_weight_can_exceed_the_number_of_units(self, _):
        units = split_into_units("education education education.")
        self.assertEqual(
            split_hard([units], max_text_len=6),
            [["education ", "education "], ["education", "."]],
        )

    @patch("cosyvoice.utils.frontend_utils.count_syllables", return_value=4)
    def test_one_oversized_word_stays_intact(self, _):
        self.assertEqual(split_hard([["education"]], max_text_len=2), [["education"]])

    def test_keeps_punctuation_with_the_previous_chunk(self):
        self.assertEqual(
            split_hard([list("你好，世界。")], max_text_len=2),
            [list("你好，"), list("世界。")],
        )

    def test_nonpositive_limit(self):
        for limit in (0, -1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                split_hard([list("你好")], max_text_len=limit)
