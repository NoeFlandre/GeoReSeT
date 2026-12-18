import hashlib

from hypothesis import given
from hypothesis import strategies as st

from pampa_common.digest import sha256_text


def test_sha256_text_is_the_hex_digest_of_the_utf8_bytes():
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_sha256_text_does_not_normalise():
    assert sha256_text("é") != sha256_text("e\u0301")  # composed and decomposed é are two texts


@given(st.text())
def test_sha256_text_matches_hashlib_on_any_text(text):
    assert sha256_text(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
