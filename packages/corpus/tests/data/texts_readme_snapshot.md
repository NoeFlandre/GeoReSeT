# texts

The text the Corpus fetched once. The Geofabrik extracts give back the polygons, but not this text.
Each folder is one source. Each table has one row per key.

| Table | Key | Rows | What a row is |
| --- | --- | --- | --- |
| `website/pages` | `url`, `field` | 2 | One web page per URL and OSM tag (`website`, `contact:website`): what Trafilatura read, its GlotLID language and its SaT sentences. |
| `wikipedia/documents` | `document_id` | 1 | One Wikipedia article at a pinned revision, as plain text, with its Wikidata item and licence. |
| `wikipedia/sections` | `section_id` | 1 | One section of a Wikipedia article, read from the rendered page. SaT split each section into the sentences of `data/`. |
| `wikivoyage/documents` | `document_id` | 1 | One Wikivoyage article at a pinned revision, as plain text, with its Wikidata item and licence. |
| `wikivoyage/sections` | `section_id` | 1 | One section of a Wikivoyage article, read from the rendered page. SaT split each section into the sentences of `data/`. |
| `wikidata/facts` | `fact_id` | 1 | One Wikidata statement about an item an article is about, with its qualifiers and references. |
| `osm/descriptions` | `description_identity` | 1 | One OSM `description` tag value, its Lingua language and its SaT sentences. |
| `osm/wiki_links` | `polygon_id`, `document_id` | 1 | One link from a Wikipedia or Wikivoyage article to an OSM polygon, as the article's fetch resolved it. |

A sentence of `data/` comes from a section, a web page or a description. Join `osm/wiki_links` on
`document_id` to find the polygons of an article.

Up to v5.0 this folder also held the sentence tables and the first LFM2.5 labels. The sentences are
in `data/`, and `labels/lfm25` replaces the first labels. Get them, and every row left out here, at
the v5.0 tag.

Wikidata facts are under CC0 1.0. The rest has the terms of its source, given on each row.
