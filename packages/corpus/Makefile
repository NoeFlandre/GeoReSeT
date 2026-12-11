MUTATION_FLOOR := 0.95
DATASET := NoeFlandre/GeoReSeT-Corpus
SKELETON := src/georeset/publish/templates/card.skeleton
HAS_SPACE := 1
HERO := corpus
HERO_OUT := src/georeset/publish/assets/hero.png
include ../package.mk

.PHONY: run
run:  ## Download, build, write the card and publish to the Hub
	uv run georeset run --publish
