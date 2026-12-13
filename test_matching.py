import unittest

from term_contexts import Matcher


class MatchingTests(unittest.TestCase):
    def test_chinese_word_boundary(self):
        text = "这页先介绍肺炎，再展示肺的结构。"
        hits = Matcher("zh", ["肺"]).find(text)
        self.assertEqual([(h.surface, h.start, h.end) for h in hits], [("肺", 11, 12)])

    def test_chinese_term_can_cover_more_than_one_word(self):
        hits = Matcher("zh", ["心脏结构"]).find("图中展示了心脏结构。")
        self.assertEqual([h.surface for h in hits], ["心脏结构"])

    def test_lemma_keeps_surface_and_offsets(self):
        hit, = Matcher("en", ["lung"]).find("Both lungs appear in the diagram.")
        self.assertEqual((hit.term, hit.surface, hit.start, hit.end), ("lung", "lungs", 5, 10))

    def test_exact_spelling_breaks_a_lemma_tie(self):
        hits = Matcher("en", ["lung", "lungs"]).find("One lung, two lungs.")
        self.assertEqual([h.term for h in hits], ["lung", "lungs"])

    def test_repeated_mentions_keep_separate_offsets(self):
        hits = Matcher("en", ["heart"]).find("Heart, heart.")
        self.assertEqual([(h.surface, h.start) for h in hits], [("Heart", 0), ("heart", 7)])

    def test_multiword_phrase(self):
        hit, = Matcher("en", ["blood vessel"]).find("Several blood vessels are visible.")
        self.assertEqual(hit.surface, "blood vessels")

    def test_no_substring_match(self):
        self.assertEqual(Matcher("en", ["arm"]).find("The room was warm."), [])

    def test_empty_input(self):
        self.assertEqual(Matcher("zh", ["肺"]).find(""), [])
        with self.assertRaises(ValueError):
            Matcher("en", ["   "])
