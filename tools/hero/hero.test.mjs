// Tests for the hero diagram: run with `npm test`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { HEIGHT, WIDTH, cardCounts, heroSvg, labels } from "./hero.mjs";

const COUNTS = { languages: "88", regions: "386" };
const HEADLINE =
  "**96,675,303 sentences in 88 languages (95 language-script codes), tied to " +
  "3,704,364 OpenStreetMap polygons in 386 regions, each labelled ...**";

test("the drawing is the same on every run", () => {
  assert.equal(heroSvg(COUNTS), heroSvg(COUNTS));
});

test("another seed gives other strokes", () => {
  assert.notEqual(heroSvg(COUNTS, 1), heroSvg(COUNTS, 2));
});

test("the canvas has the stated size", () => {
  assert.match(heroSvg(COUNTS), new RegExp(`viewBox="0 0 ${WIDTH} ${HEIGHT}"`));
});

test("every label is written", () => {
  const svg = heroSvg(COUNTS);
  for (const label of labels(COUNTS)) {
    assert.ok(svg.includes(`>${label.replaceAll("&", "&amp;")}<`), label);
  }
});

test("the pipeline names its places, sources, steps, models and output", () => {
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
    assert.ok(labels(COUNTS).includes(label), label);
  }
});

test("the font travels inside the file", () => {
  assert.match(
    heroSvg(COUNTS),
    /@font-face\{font-family:"Patrick Hand";[^}]*base64,/,
  );
});

test("the counts are read from the card's headline", () => {
  const alt =
    "![… split into sentences in 85 languages; …](assets/pipeline.png)";
  assert.deepEqual(
    cardCounts(`# GeoReSeT-Corpus\n\n${alt}\n\n${HEADLINE}\n`),
    COUNTS,
  );
});

test("a card without the counts is an error, not a silent drawing", () => {
  assert.throws(() => cardCounts("# GeoReSeT-Corpus\n"), /headline/);
});

test("the drawing shows the card's language and region counts", () => {
  const all = labels({ languages: "1,234", regions: "56" });
  assert.ok(all.includes("1,234 languages"));
  assert.ok(all.includes("56 regions"));
});
