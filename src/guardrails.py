"""Vocabulary guardrails: keep aberrant tokens (spam, encoding artifacts,
one-off typos) out of the persisted bag-of-words vocabulary."""
import re
from dataclasses import dataclass

_REPEATED_CHAR_RE = re.compile(r'(.)\1{3,}')
_INVALID_CHAR_RE = re.compile(r'[�\x00-\x08\x0b\x0c\x0e-\x1f]')


@dataclass
class GuardrailConfig:
    max_word_len: int = 25
    repeated_char_run: int = 4
    min_doc_frequency: int = 2
    max_doc_frequency_ratio: float = 0.9


def compute_document_frequencies(texts, tokenizer):
    """Counts, per word, the number of distinct documents it appears in."""
    doc_frequencies = {}
    for text in texts:
        for word in set(tokenizer(text)):
            doc_frequencies[word] = doc_frequencies.get(word, 0) + 1
    return doc_frequencies


def is_aberrant_word(word, doc_frequency, total_docs, config):
    """Returns (is_aberrant, reason). reason is None when the word is fine."""
    if word.isalpha():
        if len(word) > config.max_word_len:
            return True, "too_long"
        if _REPEATED_CHAR_RE.search(word):
            return True, "repeated_chars"
        if _INVALID_CHAR_RE.search(word):
            return True, "invalid_chars"

    if doc_frequency < config.min_doc_frequency:
        return True, "too_rare"
    if total_docs > 0 and doc_frequency / total_docs > config.max_doc_frequency_ratio:
        return True, "too_common"

    return False, None


def validate_submission_text(text, max_len=5000):
    """Sanity-checks free text submitted for live prediction/feedback before
    it gets stored. Returns (is_valid, reason)."""
    if not text or not text.strip():
        return False, "empty"
    if len(text) > max_len:
        return False, "too_long"
    return True, None


def filter_vocabulary(doc_frequencies, total_docs, stopwords, config=None):
    """Splits candidate words into an accepted {word: index} dict and a list
    of (word, reason, doc_frequency) tuples for words rejected by the
    guardrails or excluded as stopwords."""
    config = config or GuardrailConfig()

    accepted = {}
    rejected = []

    for word, doc_frequency in sorted(doc_frequencies.items()):
        if word in stopwords:
            rejected.append((word, "stopword", doc_frequency))
            continue

        aberrant, reason = is_aberrant_word(word, doc_frequency, total_docs, config)
        if aberrant:
            rejected.append((word, reason, doc_frequency))
            continue

        accepted[word] = len(accepted)

    return accepted, rejected
