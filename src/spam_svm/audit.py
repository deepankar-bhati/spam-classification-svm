"""Corpus-provenance flags and proper-noun redaction for anything written to tracked files.

* `feature_category` flags tokens / features that come from the corpus provenance
  (config `artifact_lexicon`: list names, list footers, MIME/HTML residue, ...).
* `redact` masks tokens that the TRAINING text uses almost exclusively as capitalised
  proper nouns (people, and also companies/products), so that personal names of 2002
  mailing-list posters never reach metrics.json, figures or reports. Lexicon tokens are
  never masked (they are the provenance signal the audit is about).
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from spam_svm.config import load_config
from spam_svm.preprocessing import _EMAIL_ADDR, _URL_FULL, _stem

REDACTED = "[name]"
_WORD_CASED = re.compile(r"\b[A-Za-z][A-Za-z]+\b")


@lru_cache(maxsize=8)
def _lexicon(stemmer: str = "none", posthoc: bool = False) -> dict[str, str]:
    """token -> category. With a stemmer, the stemmed forms are added (for stemmed features).
    `posthoc=True` adds the categories found by coefficient inspection (prefixed 'posthoc_')."""
    cfg = load_config()
    sources = [cfg["artifact_lexicon"]] + ([cfg.get("artifact_lexicon_posthoc", {})] if posthoc else [])
    out: dict[str, str] = {}
    for lex in sources:
        for category, words in lex.items():
            for w in words:
                out.setdefault(w, category)
                if stemmer != "none":
                    out.setdefault(_stem(stemmer, w), category)
    return out


def is_posthoc(category: str | None) -> bool:
    return bool(category) and category.startswith("posthoc_")


def token_category(token: str, stemmer: str = "none") -> str | None:
    """A-priori lexicon only (used by the EDA)."""
    return _lexicon(stemmer).get(token.lower())


def feature_category(feature: str, stemmer: str = "none", posthoc: bool = False) -> str | None:
    """Category of a vectorizer feature such as 'word__mailing list' or 'char__ rpm'.

    Word features: flagged if any token of the n-gram is in the lexicon.
    Character n-gram features: flagged if a whitespace-delimited piece of >= 3 letters
    is a lexicon word.
    """
    kind, _, text = feature.partition("__")
    if not text:
        kind, text = "word", feature
    lex = _lexicon(stemmer, posthoc)
    if kind == "char":
        for tok in text.split():
            if len(tok) >= 3 and tok in lex:
                return lex[tok]
        return None
    for tok in text.split(" "):
        if tok in lex:
            return lex[tok]
    return None


# ----------------------------------------------------------------------------- redaction

@lru_cache(maxsize=1)
def _casing_tables() -> tuple[frozenset[str], frozenset[str]]:
    """(proper-noun tokens, all other lower-cased word types) from the TRAINING split only."""
    from spam_svm.data_loader import load_split
    title, lower, total = Counter(), Counter(), Counter()
    for r in load_split("train"):
        text = _EMAIL_ADDR.sub(" ", _URL_FULL.sub(" ", f"{r.subject}\n{r.body}"))
        for w in _WORD_CASED.findall(text):
            k = w.lower()
            total[k] += 1
            if w[0].isupper() and (len(w) == 1 or w[1:].islower()):
                title[k] += 1
            elif w.islower():
                lower[k] += 1
    proper = frozenset(k for k, n in total.items()
                       if n >= 2 and title[k] / n >= 0.9 and lower[k] / n <= 0.05)
    return proper, frozenset(total) - proper


@lru_cache(maxsize=4)
def _proper_stems(stemmer: str) -> frozenset[str]:
    """Stems produced only by proper-noun tokens (never by an ordinary word)."""
    proper, common = _casing_tables()
    return frozenset({_stem(stemmer, p) for p in proper} - {_stem(stemmer, c) for c in common})


def is_proper_noun(token: str, stemmer: str = "none") -> bool:
    if token_category(token, stemmer):
        return False
    t = token.lower()
    if t in _casing_tables()[0]:
        return True
    return stemmer != "none" and t in _proper_stems(stemmer)


def redact(feature_text: str, kind: str = "word", stemmer: str = "none") -> tuple[str, bool]:
    """Mask proper-noun tokens. Returns (display text, whether anything was masked).

    For character n-grams, the fragment is masked when its letters occur only inside
    proper-noun tokens (never inside an ordinary word of the training vocabulary).
    """
    if kind == "char":
        core = re.sub(r"[^a-z]", "", feature_text.lower())
        if len(core) >= 3 and not token_category(core, stemmer):
            proper, common = _casing_tables()
            if any(core in p for p in proper) and not any(core in c for c in common):
                return REDACTED, True
        return feature_text, False
    toks = feature_text.split(" ")
    out = [REDACTED if is_proper_noun(t, stemmer) else t for t in toks]
    return " ".join(out), out != toks
