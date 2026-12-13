import unittest

from term_contexts import Match
from term_contexts.encoding import prepare, window


class Tokenizer:
    def __call__(self, sentence, **kwargs):
        return {"input_ids": [10, 11, 12, 13, 14, 15],
                "offset_mapping": [(0, 1), (2, 4), (4, 6), (7, 9), (10, 12), (12, 13)]}

    def num_special_tokens_to_add(self, pair):
        return 2

    def build_inputs_with_special_tokens(self, ids):
        return [101, *ids, 102]


class WindowTests(unittest.TestCase):
    def test_both_subwords_shift_after_prefix(self):
        hit = Match("lung", "A lung is OK.", 2, 6)
        ids, positions = prepare(hit, Tokenizer(), 5)
        self.assertEqual(ids, [101, 11, 12, 13, 102])
        self.assertEqual(positions, [1, 2])

    def test_context_reaches_right_edge(self):
        self.assertEqual(window(21, 19, 21, 8), (13, 21))

    def test_target_too_long(self):
        with self.assertRaises(ValueError):
            window(30, 1, 10, 8)

    def test_whitespace_is_not_a_target_token(self):
        with self.assertRaisesRegex(ValueError, "No token"):
            prepare(Match(" ", "A lung is OK.", 1, 2), Tokenizer(), 8)

    def test_invalid_span(self):
        with self.assertRaisesRegex(ValueError, "character span"):
            prepare(Match("lung", "A lung is OK.", 2, 99), Tokenizer(), 8)
