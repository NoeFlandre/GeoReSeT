# 0005. Texts the splitter left whole become sentences, or leave the release

Status: Accepted (2026-12-09)

## Context

Release v3.0 split text into sentences only in the 85 languages of SaT and kept the rest whole in `unlabelled`
(`status = unsplit`): 1,328,162 rows, linked to 236,590 polygons, of which 101,981 have no sentence in `data/`.
An audit of those rows found:

- 1,229,548 Wikipedia and Wikivoyage paragraphs (92% of the rows) reach 5,646 of those new polygons: the others
  have sentences from another language edition of the same article. 39% of the distinct paragraphs are bot
  templates, about 17% reference lists, and most are in languages the relevance benchmark does not cover.
- 66,974 `osm_description` tags reach 61,404 new polygons. They are a few words each, and short text misled the
  language detector (`Annexe` as Tsonga).
- 31,640 website pages reach about 35,000 new polygons. Most are English or German pages GlotLID read as another
  language on whole messy pages; 2,430 are bytes decoded with the wrong charset (`zxx_*`).
- SaT needs no language: it splits Chechen or Tatar about as well as the languages it was trained on.
- 407,890 Wikipedia and Wikivoyage sentences of `data/` start with their section's edit link (`[ edit ]`).

## Decision

- Each description is one sentence; each readable website page is split with SaT (the upstream datasets' pinned
  `sat-3l-sm`); both are labelled in the repair's rounds and join `data/`.
- Wikipedia and Wikivoyage paragraphs leave the release. Each row's `url` was a revision permalink to its text.
- A new row's language is GlotLID's when it is at least 0.9 sure and `data/` already has that language, else its
  page's (the language of most of its sure characters), else `und_Zzzz`.
- The edit link is stripped from the sentences of `data/`; their new text is labelled and translated again.
- `unlabelled` is deleted: v4.0 has no unlabelled rows. It ships with the label repair
  ([ADR 0004](0004-repair-failed-labels.md)), so the config disappears in one release, without an interim rename.

## Consequences

- About 92,000 more polygons have sentences, for about 1.5M more texts labelled by both rounds.
- `data/` gains `und_Zzzz` folders and sentences in languages outside the benchmark's; their labels are not
  validated by it.
- The corpus no longer holds unsplit Wikipedia text in Egyptian Arabic, Chechen, Tatar and others.
