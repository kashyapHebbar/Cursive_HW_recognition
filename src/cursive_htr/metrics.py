"""Corpus error rates. A rate of 0.1 means ten percent."""

import unicodedata
from collections import Counter, defaultdict

import regex
from rapidfuzz.distance import Levenshtein


def normalize(text: str) -> str:
    """Keep case, punctuation and joiners. Fold whitespace after NFC."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def units(text):
    return {"cer": list(text), "wer": text.split(), "ger": regex.findall(r"\X", text)}


def evaluate(rows, predictions):
    """Require exactly one prediction per ID, including explicit empty strings."""
    references = {row["id"]: row for row in rows}
    if not rows or len(references) != len(rows):
        raise ValueError("Expected nonempty references with unique IDs")
    if references.keys() != predictions.keys():
        raise ValueError(
            f"Prediction IDs differ: {len(references.keys() - predictions.keys())} missing, {len(predictions.keys() - references.keys())} unexpected"
        )
    groups = defaultdict(Counter)
    for key, row in references.items():
        ref, hyp = normalize(row["text"]), normalize(predictions[key])
        if not ref:
            raise ValueError(f"Empty reference {key}")
        counts = Counter(samples=1, exact=int(ref == hyp))
        expected, actual = units(ref), units(hyp)
        for name, tokens in expected.items():
            counts[name + "_edits"] = Levenshtein.distance(tokens, actual[name])
            counts[name + "_units"] = len(tokens)
        for group in ("overall", row["lang"]):
            groups[group].update(counts)
    return {
        group: {
            **c,
            "exact_match": c["exact"] / c["samples"],
            **{
                name: c[name + "_edits"] / c[name + "_units"]
                for name in ("cer", "wer", "ger")
            },
        }
        for group, c in groups.items()
    }
