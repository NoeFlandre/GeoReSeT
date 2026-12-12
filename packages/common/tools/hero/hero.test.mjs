// Tests for the hero drawings: run with `npm test`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { SCENES, drawing, labels, svg } from "./hero.mjs";
import { cardCounts } from "./scenes/corpus.mjs";

const COUNTS = { languages: "88", regions: "386" };
const HEADLINE =
  "**96,675,303 sentences in 88 languages (95 language-script codes), tied to " +
  "3,704,364 OpenStreetMap polygons in 386 regions, each labelled ...**";
const NAMES = Object.keys(SCENES);

for (const name of NAMES) {
  test(`${name}: the drawing is the same on every run`, () => {
    assert.equal(svg(name, COUNTS), svg(name, COUNTS));
  });

  test(`${name}: another seed gives other strokes`, () => {
    assert.notEqual(svg(name, COUNTS, 1), svg(name, COUNTS, 2));
  });

  test(`${name}: the canvas has the scene's size`, () => {
    const { width, height } = SCENES[name].SIZE;
    assert.match(svg(name, COUNTS), new RegExp(`viewBox="0 0 ${width} ${height}"`));
  });

  test(`${name}: every label is written`, () => {
    const drawn = svg(name, COUNTS);
    for (const label of labels(name, COUNTS)) {
      assert.ok(drawn.includes(`>${label.replaceAll("&", "&amp;")}<`), label);
    }
  });

  test(`${name}: the font travels inside the file`, () => {
    assert.match(svg(name, COUNTS), /@font-face\{font-family:"Patrick Hand";[^}]*base64,/);
  });
}

test("an unknown dataset is an error", () => {
  assert.throws(() => drawing("nope"), /no scene "nope"/);
});

test("corpus: the pipeline names its places, sources, steps, models and output", () => {
  for (const label of [
    "OSM polygons",
    "websites",
    "descriptions",
    "Wikipedia",
    "sentences",
    "LFM2.5 · Gemma",
    "NLLB · Harrier",
    "on the Hub",
  ]) {
    assert.ok(labels("corpus", COUNTS).includes(label), label);
  }
});

test("corpus: the counts are read from the card's headline", () => {
  const alt = "![… split into sentences in 85 languages; …](assets/pipeline.png)";
  assert.deepEqual(cardCounts(`# GeoReSeT-Corpus\n\n${alt}\n\n${HEADLINE}\n`), COUNTS);
});

test("corpus: a card without the counts is an error, not a silent drawing", () => {
  assert.throws(() => cardCounts("# GeoReSeT-Corpus\n"), /headline/);
});

test("corpus: the drawing shows the card's language and region counts", () => {
  const all = labels("corpus", { languages: "1,234", regions: "56" });
  assert.ok(all.includes("1,234 languages"));
  assert.ok(all.includes("56 regions"));
});

test("photos: the pipeline names its sources, steps, models and output", () => {
  for (const label of [
    "photo links",
    "stored photos",
    "deduplicated · capped",
    "SigLIP2",
    "Gemma · LFM3-VL",
    "Harrier",
    "on the Hub",
  ]) {
    assert.ok(labels("photos").includes(label), label);
  }
});

test("assessment: the eval names its texts, methods, maps and score, in bold labels only", () => {
  assert.deepEqual(labels("assessment"), [
    "sentences",
    "captions",
    "LLM",
    "k-NN",
    "vs",
    "EUNIS · WorldCover",
    "F1 ± 95% CI",
  ]);
});

test("inat: the filtering names its source, cap, model, threshold and output", () => {
  assert.deepEqual(labels("inat"), [
    "iNaturalist",
    "73M photos",
    "H3 cells",
    "≤ 1,000 per cell",
    "SigLIP2",
    "landscape score",
    "score ≥ t",
    "2.2M at 0.04",
    "on the Hub",
    "all · subsets · embeddings",
  ]);
});
