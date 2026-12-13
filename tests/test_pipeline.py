import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from term_contexts.matching import Match
from term_contexts.pipeline import Context, embeddings, extract, prototype, read_terms, run, score


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PipelineTests(unittest.TestCase):
    def test_example_from_raw_text_to_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            run(EXAMPLES, output, EXAMPLES / "embeddings.npz")
            self.assertEqual((output / "scores.csv").read_bytes(),
                             (EXAMPLES / "scores.csv").read_bytes())
            lines = (output / "contexts.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 48)
            self.assertEqual(sum(json.loads(line)["role"] == "target" for line in lines), 17)
            with (output / "neighbors.csv").open(encoding="utf-8") as handle:
                neighbors = list(csv.DictReader(handle))
            self.assertEqual(len(neighbors), 24)
            self.assertNotIn("A05", {r["anchor_id"] for r in neighbors})
            self.assertEqual((output / "neighbors.csv").read_bytes(),
                             (EXAMPLES / "neighbors.csv").read_bytes())
            for i, line in enumerate(lines):
                row = json.loads(line)
                self.assertEqual(row["row"], i)
                self.assertEqual(row["text"][row["start"]:row["end"]], row["surface"])
            with self.assertRaises(FileExistsError):
                run(EXAMPLES, output, EXAMPLES / "embeddings.npz")

    def test_repeated_sentence_and_word_boundaries(self):
        contexts, counts = extract(read_terms(EXAMPLES / "terms.csv"), EXAMPLES / "sentences.jsonl")
        self.assertEqual(sorted(n for n in counts.values() if n > 1), [2, 2])
        self.assertEqual([c.line for c in contexts if c.hit.term == "哮喘"], [1, 2])

    def test_first_mention_per_term_in_one_sentence(self):
        pairs = read_terms(EXAMPLES / "terms.csv")
        text = "Asthma was listed twice, once under asthma and once under pneumonia."
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.jsonl"
            path.write_text(json.dumps({"lang": "en", "text": text}), encoding="utf-8")
            contexts, counts = extract(pairs, path)
        self.assertEqual([(c.hit.surface, c.hit.start) for c in contexts],
                         [("Asthma", 0), ("pneumonia", text.index("pneumonia"))])
        self.assertEqual(list(counts.values()), [1, 1])

    def test_missing_context_is_not_zero(self):
        pair = {"id": "one", "zh": "肺炎", "en": "pneumonia"}
        contexts = [Context("zh", 1, Match("肺炎", "肺炎", 0, 2))]
        (row,), _ = score([pair], contexts, np.ones((1, 2)))
        self.assertEqual((row["cosine"], row["status"]), ("", "missing_context"))

    def test_mean_before_normalization(self):
        sample = np.array([[3, 0], [0, 4]], dtype=np.float16)
        np.testing.assert_allclose(prototype(sample), [0.6, 0.8])
        with self.assertRaises(ValueError):
            prototype(np.array([[1, 1], [-1, -1]]))

    def test_cache_tracks_the_span_independently_of_row_order(self):
        contexts, _ = extract(read_terms(EXAMPLES / "terms.csv"), EXAMPLES / "sentences.jsonl")
        cache = EXAMPLES / "embeddings.npz"
        vectors = embeddings(contexts, cache)
        np.testing.assert_array_equal(embeddings(contexts[::-1], cache), vectors[::-1])
        edited = Context("en", 1, Match("asthma", "New asthma example.", 4, 10))
        with self.assertRaisesRegex(ValueError, "Cache misses"):
            embeddings([edited], cache)
