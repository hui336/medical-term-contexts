from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

import ahocorasick
import jieba
import simplemma


WORD = re.compile(r"\w+")
APOSTROPHES = dict.fromkeys((0x27, 0x60, 0x2018, 0x2019, 0x02BB, 0x02BC, 0x2032, 0x00B4), "ʻ")


@dataclass(frozen=True)
class Match:
    term: str
    sentence: str
    start: int
    end: int

    @property
    def surface(self):
        return self.sentence[self.start:self.end]


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


@lru_cache(maxsize=1)
def segmenter():
    dictionary = Path(jieba.__file__).parent / "dict.txt"
    tokenizer = jieba.Tokenizer(dictionary=str(dictionary))
    tokenizer.initialize()
    return tokenizer


@lru_cache(maxsize=32768)
def lemma(token):
    return simplemma.lemmatize(token, lang="en").lower()


def words(sentence):
    return [(lemma(m.group().lower()), m.start(), m.end())
            for m in WORD.finditer(sentence.translate(APOSTROPHES))]


class Matcher:
    def __init__(self, language: str, terms: list[str]):
        if language not in ("zh", "en"):
            raise ValueError("Expected zh or en")
        if not terms or any(not term.strip() for term in terms):
            raise ValueError("Provide at least one nonempty term")
        self.language = language
        self.names = {}
        for term in terms:
            self.names.setdefault(normalize(term), term.strip())

        if language == "zh":
            self.patterns = ahocorasick.Automaton()
            for term in self.names.values():
                self.patterns.add_word(term.lower(), term)
            self.patterns.make_automaton()
        else:
            self.patterns = defaultdict(list)
            for term in self.names.values():
                pattern = tuple(w for w, _, _ in words(term))
                if not pattern:
                    raise ValueError(f"No English tokens in {term!r}")
                self.patterns[pattern[0]].append((pattern, term))

    def _chinese(self, sentence):
        tokens = list(segmenter().tokenize(sentence, mode="default", HMM=True))
        starts = {start for _, start, _ in tokens}
        ends = {end for _, _, end in tokens}
        # Lowercasing can expand a character. Offsets must still index the source.
        text, offsets = [], []
        for i, char in enumerate(sentence):
            part = char.lower()
            text.append(part)
            offsets.extend([i] * len(part))
        for last, term in self.patterns.iter("".join(text)):
            start = offsets[last + 1 - len(term.lower())]
            end = offsets[last] + 1
            if start in starts and end in ends:
                yield start, end, term

    def _english(self, sentence):
        tokens = words(sentence)
        lemmas = tuple(w for w, _, _ in tokens)
        for i, (word, start, _) in enumerate(tokens):
            for pattern, term in self.patterns.get(word, ()):
                stop = i + len(pattern)
                if lemmas[i:stop] == pattern:
                    yield start, tokens[stop - 1][2], term

    def find(self, sentence: str) -> list[Match]:
        candidates = self._chinese if self.language == "zh" else self._english
        spans = defaultdict(set)
        for start, end, term in candidates(sentence):
            spans[start, end].add(term)

        hits = []
        for (start, end), terms in sorted(spans.items()):
            # If both "lung" and "lungs" are listed, prefer the spelling in the text.
            surface = normalize(sentence[start:end])
            exact = {t for t in terms if normalize(t) == surface}
            for term in sorted(exact or terms):
                hits.append(Match(term, sentence, start, end))
        return hits
