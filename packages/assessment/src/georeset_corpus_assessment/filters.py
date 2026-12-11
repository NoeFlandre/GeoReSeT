"""Candidate noise filters for corpus sentences, as one yes/no flag per sentence.

A filter never removes anything: it flags the sentences it would remove, and the
ablation (``ablation``) scores the evaluation with and without them. Most filters
read the text alone; ``repeated`` counts each text over every English row of the
corpus, ``coarse_place`` reads the polygon's primary OpenStreetMap tag, and
``disagreement`` compares the two labelling rounds. Only sentences tied to one
polygon get a flag, because only those enter the evaluation pools.
"""

from __future__ import annotations

import polars as pl

# A text that appears at least this many times in the corpus is template or navigation text.
REPEATED_MIN = 10
# Texts with fewer words are fragments: headings, menu items, names.
SHORT_WORDS = 4

# Each filter's name and what it flags, as the card explains it.
FILTERS = {
    "repeated": (
        f"The same text, ignoring case and outer spaces, appears {REPEATED_MIN} times or more "
        "in the English corpus."
    ),
    "short": f"Fewer than {SHORT_WORDS} words.",
    "boilerplate": (
        "Website interface text: read more, skip to, cookies, sign in, add to cart, newsletter, and the like."
    ),
    "marketing": "Written in the first or second person (we, our, us, you, your), as advertising is.",
    "listing": "Contact and practical details: a phone number, e-mail, web address, price or hours.",
    "reference": "Citations, reference-list entries, Wikipedia edit marks or coordinates.",
    "coarse_place": "Tied to a whole administrative area or settlement (OSM boundary=* or place=*).",
    "disagreement": "The two labelling rounds (LFM2.5 and Gemma) do not give it the same decision.",
    "indoor_terms": (
        "Names an indoor space or its contents: room, kitchen, menu, interior, nave, altar, and the like."
    ),
}

_BOILERPLATE = (
    r"read more|skip to|click here|cookies?|privacy policy|terms (?:and|&) conditions|subscribe|sign in|"
    r"log in|login|add to (?:cart|basket|wishlist)|opens in a new|view (?:our|all|more|menu)|download|"
    r"book now|contact us|newsletter|copyright|all rights reserved|follow us|loading|learn more|shop now|"
    r"checkout|enquire|get a quote|faq|sitemap|javascript|back to top|share (?:this|on)|load more"
)
_MARKETING = r"we|our|ours|us|you|your|yours"
_LISTING = (
    r"☏|\+\d{1,3}[ -]?\d|\S+@\S+\.\w|https?://|www\.|[€$£]\s?\d|\d\s?(?:€|EUR|USD)\b|"
    r"\b\d{1,2}[:.]\d{2}\s?[-\u2013]\s?\d{1,2}[:.]\d{2}\b|\b(?:Mo|Tu|We|Th|Fr|Sa|Su)[-\u2013](?:Mo|Tu|We|Th|Fr|Sa|Su)\b|"
    r"updated [A-Z][a-z]{2} \d{4}"
)
_REFERENCE = (
    r"^\s*\^|\bdoi\b|\bISBN\b|\bISSN\b|\bJSTOR\b|\bRetrieved\b|\[ ?edit ?\]|\bet al\.|Main article:|"
    r"\bpp?\. \d|\(\d{4}\)\.\s|\bVol\.|Archived from|\d+°\s?\d+\u2032|\d+\.\d{3,}\s*[;,]?\s*-?\d+\.\d{3,}"
)
_INDOOR = (
    r"rooms?|bedrooms?|kitchens?|bathrooms?|lobby|interiors?|indoors?|menus?|dishes|breakfast|massages?|"
    r"facials?|wi-?fi|ceilings?|furniture|altars?|naves?|fresco(?:e?s)?|stained glass|showrooms?|"
    r"classrooms?|lounges?|suites?|en-?suite|reception|staircases?|corridors?|hallways?|auditorium"
)
_COARSE_KEYS = ("boundary", "place")


def _words(pattern: str) -> str:
    """Return ``pattern``'s alternatives as whole words or phrases, case ignored."""
    return rf"(?i)\b(?:{pattern})\b"


def _flags() -> dict[str, pl.Expr]:
    """Return each filter's flag, over a frame with ``text``, ``osm_tag``, ``repeats`` and ``agree``."""
    text = pl.col("text")
    words = text.str.strip_chars().str.split(" ").list.len()
    return {
        "repeated": pl.col("repeats") >= REPEATED_MIN,
        "short": words < SHORT_WORDS,
        "boilerplate": text.str.contains(_words(_BOILERPLATE)),
        "marketing": text.str.contains(_words(_MARKETING)),
        "listing": text.str.contains(_LISTING),
        "reference": text.str.contains(_REFERENCE),
        "coarse_place": pl.col("osm_tag").str.split("=").list.first().is_in(_COARSE_KEYS).fill_null(False),
        "disagreement": ~pl.col("agree"),
        "indoor_terms": text.str.contains(_words(_INDOOR)),
    }


def corpus_flags(corpus: pl.LazyFrame, lfm: pl.LazyFrame, gemma: pl.LazyFrame) -> pl.LazyFrame:
    """Return ``id``, ``source`` and one flag per filter for every single-polygon row.

    ``corpus`` holds the English rows (``id``, ``text``, ``source``, ``osm_tag``,
    ``polygon_ids``); ``lfm`` and ``gemma`` hold each round's ``id`` and ``decision``.
    A row missing from either round counts as a disagreement. Texts are counted by a
    64-bit hash of their key, so the whole corpus fits in memory.
    """
    keyed = corpus.with_columns(key=pl.col("text").str.strip_chars().str.to_lowercase().hash())
    repeats = keyed.group_by("key").agg(repeats=pl.len())
    single = keyed.filter(pl.col("polygon_ids").list.len() == 1)
    ids = single.select("id")
    rounds = (
        lfm.join(ids, on="id", how="semi")
        .join(gemma.join(ids, on="id", how="semi"), on="id", how="inner", suffix="_gemma")
        .select("id", agree=pl.col("decision") == pl.col("decision_gemma"))
    )
    joined = (
        single.join(repeats, on="key", how="left", maintain_order="left")
        .join(rounds, on="id", how="left", maintain_order="left")
        .with_columns(pl.col("agree").fill_null(False))
    )
    return joined.select("id", "source", **_flags())
