import src.guardrails as guardrails


def test_validate_submission_text_rejects_empty():
    is_valid, reason = guardrails.validate_submission_text("   ")
    assert not is_valid
    assert reason == "empty"


def test_validate_submission_text_rejects_too_long():
    is_valid, reason = guardrails.validate_submission_text("a" * 5001)
    assert not is_valid
    assert reason == "too_long"


def test_validate_submission_text_accepts_normal_text():
    is_valid, reason = guardrails.validate_submission_text("This product is great!")
    assert is_valid
    assert reason is None


def test_too_long_word_rejected():
    config = guardrails.GuardrailConfig()
    word = "a" * 40
    aberrant, reason = guardrails.is_aberrant_word(word, doc_frequency=10, total_docs=100, config=config)
    assert aberrant
    assert reason == "too_long"


def test_repeated_chars_rejected():
    config = guardrails.GuardrailConfig()
    aberrant, reason = guardrails.is_aberrant_word("aaaaawesome", doc_frequency=10, total_docs=100, config=config)
    assert aberrant
    assert reason == "repeated_chars"


def test_rare_word_rejected_by_min_doc_frequency():
    config = guardrails.GuardrailConfig(min_doc_frequency=2)
    aberrant, reason = guardrails.is_aberrant_word("typo", doc_frequency=1, total_docs=50, config=config)
    assert aberrant
    assert reason == "too_rare"

    config = guardrails.GuardrailConfig(min_doc_frequency=1)
    aberrant, reason = guardrails.is_aberrant_word("typo", doc_frequency=1, total_docs=50, config=config)
    assert not aberrant
    assert reason is None


def test_too_common_word_rejected():
    config = guardrails.GuardrailConfig(max_doc_frequency_ratio=0.9)
    aberrant, reason = guardrails.is_aberrant_word("the", doc_frequency=96, total_docs=100, config=config)
    assert aberrant
    assert reason == "too_common"


def test_single_char_punctuation_not_penalized_on_length_or_chars():
    config = guardrails.GuardrailConfig(max_word_len=25, min_doc_frequency=2)
    aberrant, reason = guardrails.is_aberrant_word("!", doc_frequency=10, total_docs=100, config=config)
    assert not aberrant
    assert reason is None


def test_filter_vocabulary_excludes_stopwords_regardless_of_frequency():
    doc_frequencies = {"the": 90, "movie": 40, "typo": 1}
    accepted, rejected = guardrails.filter_vocabulary(
        doc_frequencies, total_docs=100, stopwords={"the"}
    )
    assert "the" not in accepted
    assert "movie" in accepted
    assert "typo" not in accepted

    reasons = {word: reason for word, reason, _ in rejected}
    assert reasons["the"] == "stopword"
    assert reasons["typo"] == "too_rare"


def test_compute_document_frequencies_counts_documents_not_occurrences():
    texts = ["good good movie", "good film"]
    doc_frequencies = guardrails.compute_document_frequencies(texts, lambda t: t.split())
    assert doc_frequencies["good"] == 2
    assert doc_frequencies["movie"] == 1
    assert doc_frequencies["film"] == 1
