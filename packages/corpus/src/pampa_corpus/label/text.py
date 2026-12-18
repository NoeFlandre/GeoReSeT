"""Text helpers of the labelling: the vector folders' key columns and the letterless rule.

A text's key is ``pampa_common.digest.sha256_text``.
"""

# The vector folders of the dataset are keyed by the sha256 of the text they embed: folder -> key column.
KEY_COLUMN = {"embeddings": "text_sha256", "embeddings_en": "text_en_sha256"}


def has_no_letters(text: str) -> bool:
    """True when ``text`` has no alphabetic character at all (such texts are labelled ``no`` by rule).

    Digits, punctuation, symbols, emoji and whitespace do not count; any Unicode letter does.
    """
    return not any(ch.isalpha() for ch in text)
