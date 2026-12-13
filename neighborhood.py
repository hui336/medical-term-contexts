"""Bidirectional semantic neighborhood correlation."""

import numpy as np


def select_neighbors(profile, ids, forms, k):
    # Deduplicate before taking k, using the display forms in this language.
    ranked = sorted(range(len(ids)), key=lambda i: (-profile[i], ids[i]))
    selected, seen = [], set()
    for i in ranked:
        if forms[i] in seen:
            continue
        selected.append(i)
        seen.add(forms[i])
        if len(selected) == k:
            return selected
    return []


def pearson(first, second):
    a = first - first.mean()
    b = second - second.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / scale, -1, 1)) if scale else None


def compare(profiles, ids, forms, k):
    if k < 2:
        raise ValueError("Choose at least two neighbors")
    selected = {
        lang: select_neighbors(profiles[lang], ids, forms[lang], k)
        for lang in ("zh", "en")
    }
    if not all(selected.values()):
        return (None, None), selected, "insufficient_anchors"
    # Use the same concept indices to read both profiles in each direction.
    correlations = tuple(
        pearson(profiles["zh"][indices], profiles["en"][indices])
        for indices in selected.values()
    )
    status = "ok" if None not in correlations else "constant_profile"
    return correlations, selected, status
