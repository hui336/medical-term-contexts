"""Build one contextual representation per term and language."""

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np

from . import neighborhood
from .encoding import Encoder, MODEL, REVISION
from .matching import Match, Matcher, normalize


@dataclass(frozen=True)
class Context:
    lang: str
    line: int
    hit: Match

    def cache_key(self):
        # A span can move even when the sentence text stays the same.
        data = [MODEL, REVISION, self.lang, self.hit.sentence, self.hit.start, self.hit.end]
        return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def read_terms(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    if not pairs or any(not row.get(k, "").strip() for row in pairs for k in ("id", "zh", "en")):
        raise ValueError("Each row needs an id and two names")
    if len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("Duplicate pair ID")
    return pairs


def extract(pairs, path):
    matchers = {lang: Matcher(lang, [p[lang] for p in pairs]) for lang in ("zh", "en")}
    counts = defaultdict(int)
    contexts = []
    with path.open(encoding="utf-8") as handle:
        for line, raw in enumerate(handle, start=1):
            record = json.loads(raw)
            lang, sentence = record["lang"], record["text"]
            if lang not in matchers:
                raise ValueError(f"Unknown language on line {line}")
            digest = sentence_digest(sentence)
            seen = set()
            for hit in matchers[lang].find(sentence):
                # Keep the first valid mention of each name in this sentence.
                term = normalize(hit.term)
                if term in seen:
                    continue
                seen.add(term)
                key = (lang, term, digest)
                counts[key] += 1
                if counts[key] == 1:
                    contexts.append(Context(lang, line, hit))
    if not contexts:
        raise ValueError("No terms found in either language")
    return contexts, counts


def sentence_digest(sentence):
    normalized = " ".join(unicodedata.normalize("NFC", sentence).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def embeddings(contexts, cache=None, checkpoint=MODEL):
    keys = [c.cache_key() for c in contexts]
    if cache is None:
        encoder = Encoder(checkpoint)
        values = np.stack([encoder.encode(c.hit).numpy() for c in contexts]).astype(np.float16)
    else:
        with np.load(cache, allow_pickle=False) as saved:
            index = {key: i for i, key in enumerate(saved["keys"].tolist())}
            if any(key not in index for key in keys):
                raise ValueError("Cache misses a context. Run again with --encode.")
            values = saved["vectors"][[index[key] for key in keys]]
    if values.shape != (len(contexts), 768) or not np.isfinite(values).all():
        raise ValueError("Invalid embedding shape or non-finite value")
    if np.any(np.linalg.norm(values.astype(np.float64), axis=1) == 0):
        raise ValueError("Zero context vector")
    return values


def prototype(matrix):
    mean = np.mean(matrix, axis=0, dtype=np.float64)
    length = np.linalg.norm(mean)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Undefined cosine for this term")
    return mean / length


def format_score(value):
    return "" if value is None else f"{value:.6f}"


def score(pairs, contexts, vectors, anchors=None, k=4):
    if len(contexts) != len(vectors):
        raise ValueError("Expected one vector per context")
    grouped = defaultdict(list)
    for row, context in enumerate(contexts):
        grouped[context.lang, normalize(context.hit.term)].append(row)
    means = {key: prototype(vectors[indices]) for key, indices in grouped.items()}

    langs = ("zh", "en")
    shared = [a for a in (anchors or [])
              if all((lang, normalize(a[lang])) in means for lang in langs)]
    anchor_ids = [a["id"] for a in shared]
    anchor_forms = {lang: [normalize(a[lang]) for a in shared] for lang in langs}
    anchor_vectors = {
        lang: np.stack([means[lang, form] for form in anchor_forms[lang]])
        for lang in langs
    } if shared else {}

    results, neighbors = [], []
    for pair in pairs:
        keys = {lang: (lang, normalize(pair[lang])) for lang in langs}
        available = all(key in means for key in keys.values())
        cosine = float(np.clip(means[keys["zh"]] @ means[keys["en"]], -1, 1)) if available else None
        row = {
            "id": pair["id"], "zh": pair["zh"], "en": pair["en"],
            "n_zh": len(grouped[keys["zh"]]), "n_en": len(grouped[keys["en"]]),
            "cosine": format_score(cosine),
            "status": "ok" if available else "missing_context",
        }
        if anchors is not None:
            r_zh, r_en, alignment = None, None, None
            status = "insufficient_anchors" if available else "missing_context"
            if available and shared:
                profiles = {lang: np.clip(anchor_vectors[lang] @ means[keys[lang]], -1, 1)
                            for lang in langs}
                (r_zh, r_en), selected, status = neighborhood.compare(
                    profiles, anchor_ids, anchor_forms, k
                )
                if status == "ok":
                    alignment = (r_zh + r_en) / 2
                for lang, indices in selected.items():
                    for rank, i in enumerate(indices, start=1):
                        neighbors.append({
                            "id": pair["id"], "selected_in": lang, "rank": rank,
                            "anchor_id": anchor_ids[i], "zh": shared[i]["zh"], "en": shared[i]["en"],
                            "zh_similarity": f"{profiles['zh'][i]:.9f}",
                            "en_similarity": f"{profiles['en'][i]:.9f}",
                        })
            row.update(r_zh_neighbors=format_score(r_zh), r_en_neighbors=format_score(r_en),
                       neighborhood_r=format_score(alignment), neighborhood_status=status)
        results.append(row)
    return results, neighbors


def write_csv(path, rows, fields=None):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(inputs: Path, output: Path, cache=None, checkpoint=MODEL, k=4):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. {output} already exists.")
    if k < 2:
        raise ValueError("Choose at least two neighbors")
    pairs = read_terms(inputs / "terms.csv")
    anchor_file = inputs / "anchors.csv"
    anchors = read_terms(anchor_file) if anchor_file.is_file() else None
    anchor_terms = {(lang, normalize(a[lang])) for a in (anchors or []) for lang in ("zh", "en")}
    if any((lang, normalize(p[lang])) in anchor_terms for p in pairs for lang in ("zh", "en")):
        raise ValueError("Target names and anchor names must be distinct within each language")
    contexts, counts = extract(pairs + (anchors or []), inputs / "sentences.jsonl")
    vectors = embeddings(contexts, cache, checkpoint)
    rows, neighbors = score(pairs, contexts, vectors, anchors, k)

    output.mkdir(parents=True, exist_ok=False)
    with (output / "contexts.jsonl").open("x", encoding="utf-8") as handle:
        for i, c in enumerate(contexts):
            h = c.hit
            form = normalize(h.term)
            role = "anchor" if (c.lang, form) in anchor_terms else "target"
            record = dict(row=i, source_line=c.line, role=role, lang=c.lang, term=h.term,
                          text=h.sentence, start=h.start, end=h.end, surface=h.surface,
                          copies=counts[c.lang, form, sentence_digest(h.sentence)])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    np.savez_compressed(output / "embeddings.npz", vectors=vectors,
                        keys=[c.cache_key() for c in contexts])
    write_csv(output / "scores.csv", rows)
    if anchors is not None:
        write_csv(output / "neighbors.csv", neighbors, fields=[
            "id", "selected_in", "rank", "anchor_id", "zh", "en", "zh_similarity", "en_similarity"
        ])
    return rows
