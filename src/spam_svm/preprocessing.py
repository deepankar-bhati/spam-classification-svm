"""Text preprocessing: HTML cleaning, dedup hashing, and model-input cleaning.

Two independent concerns live here:

* Data preparation: `html_to_text`, `exact_hash`, `normalized_body_hash`.
* Model input: `clean_tokens` / `clean_chars`, the stateless per-document
  cleaning used by `spam_svm.features.TextCleaner` -- residual-HTML stripping,
  canonical placeholders (<URL>, <EMAIL>, <NUM>), tokenisation, optional stop-word
  removal (scikit-learn's built-in English list; no NLTK data download) and optional
  Porter / Snowball stemming (NLTK's stemmers are pure Python and need no data files).
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser

_WS = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_TAG_FALLBACK = re.compile(r"<[^>]*>")
_URL = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
_HIDDEN_BLOCKS = re.compile(r"<(script|style)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_NON_LETTER = re.compile(r"[^a-z]+")


class _VisibleText(HTMLParser):
    """Collect text a reader would see; skip <script>, <style>, <head> content."""

    # Newer Python releases also read <iframe> and similar elements as raw text, so markup inside
    # them would count as visible text. Fixing the list keeps the parse the same on every version.
    CDATA_CONTENT_ELEMENTS = ("script", "style")
    _HIDDEN = {"script", "style", "head", "title", "noscript"}
    _BLOCK = {"br", "p", "div", "tr", "li", "td", "h1", "h2", "h3", "h4", "h5", "h6", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == "body":  # spam HTML often leaves <head>/<style>/<title> unclosed
            self._hidden_depth = 0
        elif tag in self._HIDDEN:
            self._hidden_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._HIDDEN and self._hidden_depth:
            self._hidden_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._hidden_depth:
            self.parts.append(data)


_BODY_OPEN = re.compile(r"<body\b", re.IGNORECASE)
_RAW_TEXT_OPEN = re.compile(r"<(title|style|script|textarea)\b[^>]*>", re.IGNORECASE)


def _close_unclosed_raw_text(html: str) -> str:
    """Close <title>/<style>/<script>/<textarea> left open before <body>.

    html.parser treats these elements as raw text up to their end tag, so one left
    unclosed in the head would swallow the entire visible body. Documents without
    such a tag are returned unchanged.
    """
    m = _BODY_OPEN.search(html)
    if not m:
        return html
    head, low = html[:m.start()], html[:m.start()].lower()
    closers = "".join(f"</{om.group(1).lower()}>" for om in _RAW_TEXT_OPEN.finditer(head)
                      if f"</{om.group(1).lower()}" not in low[om.end():])
    return head + closers + html[m.start():] if closers else html


def html_to_text(html: str) -> str:
    """Strip tags but keep visible body and link text. Falls back to a regex on parser errors."""
    html = _close_unclosed_raw_text(html)
    parser = _VisibleText()
    try:
        parser.feed(html)
        parser.close()
        text = "".join(parser.parts)
    except Exception:
        text = ""
    if not text.strip():  # parser error, or malformed markup hid everything
        text = unescape(_TAG_FALLBACK.sub(" ", _HIDDEN_BLOCKS.sub(" ", html)))
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def exact_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


MIN_BODY_CHARS_FOR_DEDUP = 40


def normalize_for_dedup(text: str) -> str:
    """Canonical form used to detect near-identical messages (spam templates, re-sends).

    HTML tags are stripped, text lowercased, digit runs masked (tracking IDs, dates) and
    whitespace collapsed. Routing headers and timestamps never reach this function.
    """
    if "<" in text and ">" in text:
        text = html_to_text(text)
    text = _DIGITS.sub("0", text.lower())
    return _WS.sub(" ", text).strip()


def normalized_body_hash(subject: str, body: str, markup: str = "") -> str:
    """SHA-256 of the normalized body, so templates with rotated subjects still collide.

    Bodies with little prose besides URLs/timestamps are not distinctive (e.g. "thanks", or
    a news-feed item that is only a link + date whose digits get masked), so when the body
    has fewer than MIN_BODY_CHARS_FOR_DEDUP letters outside URLs, the subject is included
    too. Image-only HTML messages (no visible text) are keyed on their normalized markup,
    so spam templates with randomised subjects still collide. Returns "" when there is no
    content at all; empty keys are never grouped.
    """
    if not body.strip() and markup.strip():
        canon = _WS.sub(" ", _DIGITS.sub("0", markup.lower())).strip()
        return hashlib.sha256(("markup:" + canon).encode("utf-8")).hexdigest()
    norm = normalize_for_dedup(body)
    letters = _NON_LETTER.sub("", normalize_for_dedup(_URL.sub(" ", body)))
    if len(letters) < MIN_BODY_CHARS_FOR_DEDUP:
        norm = normalize_for_dedup(f"{subject}\n{body}")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else ""


# ============================================================================ model-input cleaning

URL_TOKEN, EMAIL_TOKEN, NUM_TOKEN = "<URL>", "<EMAIL>", "<NUM>"
PLACEHOLDERS = (URL_TOKEN, EMAIL_TOKEN, NUM_TOKEN)
STOPWORD_MODES = ("none", "sklearn_english")
STEMMERS = ("none", "porter", "snowball")

# Residual markup inside text/plain parts (spam often sends HTML as text/plain).
_RESIDUAL_TAG = re.compile(r"</?[a-zA-Z!][^<>]{0,400}>")
_EMAIL_ADDR = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.UNICODE)
_URL_FULL = re.compile(r"(?:https?://|ftp://|www\.)[^\s<>\"']+", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# Placeholders, words (any script; apostrophe-joined), and two punctuation cues.
_TOKEN = re.compile(r"<URL>|<EMAIL>|<NUM>|[^\W_]+(?:'[^\W_]+)?|[$!]", re.UNICODE)


def _stopwords() -> frozenset[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return frozenset(ENGLISH_STOP_WORDS)


@lru_cache(maxsize=None)
def _stemmer(name: str):
    if name == "porter":
        from nltk.stem import PorterStemmer
        return PorterStemmer()
    if name == "snowball":
        from nltk.stem.snowball import SnowballStemmer
        return SnowballStemmer("english")
    raise ValueError(f"unknown stemmer {name!r}; expected one of {STEMMERS}")


@lru_cache(maxsize=500_000)
def _stem(name: str, token: str) -> str:
    return _stemmer(name).stem(token)


_URL_MARK, _EMAIL_MARK = "\ue000", "\ue001"      # private-use code points: cannot start a tag


def normalize_text(text: str, *, placeholders: bool = True, strip_html_residue: bool = True) -> str:
    """Lowercase, optionally strip leftover tags, optionally insert canonical placeholders.

    Order matters. URLs and addresses are first swapped for private-use marker characters,
    so that an address written as `Name <user@host>` is not mistaken for an HTML tag (a
    marker cannot start a tag), while a URL inside a real tag (`href="..."`) is still
    removed together with that tag. URLs are replaced before addresses and numbers, so
    digits inside a URL never become `<NUM>`.
    """
    if placeholders:
        text = _URL_FULL.sub(f" {_URL_MARK} ", text)
        text = _EMAIL_ADDR.sub(f" {_EMAIL_MARK} ", text)
    if strip_html_residue and "<" in text:
        text = unescape(_RESIDUAL_TAG.sub(" ", text))
    text = text.lower()
    if placeholders:
        text = _NUMBER.sub(f" {NUM_TOKEN} ", text)
        text = text.replace(_URL_MARK, f" {URL_TOKEN} ").replace(_EMAIL_MARK, f" {EMAIL_TOKEN} ")
    return text


def clean_tokens(text: str, *, placeholders: bool = True, stopwords: str = "none",
                 stemmer: str = "none", strip_html_residue: bool = True) -> list[str]:
    """Tokens a word-level vectorizer should see. Pure function of `text` (no fitted state)."""
    if stopwords not in STOPWORD_MODES:
        raise ValueError(f"unknown stopwords mode {stopwords!r}; expected one of {STOPWORD_MODES}")
    if stemmer not in STEMMERS:
        raise ValueError(f"unknown stemmer {stemmer!r}; expected one of {STEMMERS}")
    tokens = _TOKEN.findall(normalize_text(text, placeholders=placeholders,
                                           strip_html_residue=strip_html_residue))
    if stopwords == "sklearn_english":
        stop = _stopwords()
        tokens = [t for t in tokens if t not in stop]
    if stemmer != "none":
        tokens = [t if (t in PLACEHOLDERS or not t.isalpha()) else _stem(stemmer, t) for t in tokens]
    return tokens


def clean_chars(text: str, *, placeholders: bool = True, strip_html_residue: bool = True) -> str:
    """Text a character n-gram vectorizer should see: normalized, whitespace collapsed."""
    return _WS.sub(" ", normalize_text(text, placeholders=placeholders,
                                       strip_html_residue=strip_html_residue)).strip()
