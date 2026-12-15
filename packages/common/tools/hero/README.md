# Hero images

The hand-drawn pipeline at the top of each PAMPA dataset card, drawn with [rough.js](https://roughjs.com) in the
project's colours (its pampas green `#4e7a2c` in three shades, on white) and the Patrick Hand font (SIL OFL),
embedded, so the cards read as a set.

| File | What it holds |
|---|---|
| `engine.mjs` | the style, the shapes a scene is made of, and the SVG and PNG rendering |
| `scenes/corpus.mjs`, `scenes/photos.mjs`, `scenes/assessment.mjs`, `scenes/inat.mjs` | each dataset's drawing |
| `hero.mjs` | the command line: `node hero.mjs <corpus\|photos\|assessment\|inat> <output.png>` |
| `hero.test.mjs` | every drawing is deterministic, names its steps and embeds its font |

Each dataset package renders its own with `make hero`, which runs the tests and writes the PNG it ships:

| Package | PNG |
|---|---|
| corpus | `src/pampa_corpus/publish/assets/hero.png` |
| photos | `dataset/assets/pipeline.png` |
| assessment | `src/pampa_assessment/assets/pipeline.png` |

The `inat` drawing is the hero of [NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering), whose code is archived: render it with `node hero.mjs inat inat.png`, keep it here as `inat.png`, and upload it to the card's `assets/hero.png` (and to `sources/inaturalist/assets/hero.png` of PAMPA-Photos, which copies that card) through Hub pull requests.

```bash
cd packages/common/tools/hero
npm ci
npm test                                  # no browser, no network
node hero.mjs photos /tmp/pipeline.png    # needs Playwright's Chromium
```

The corpus drawing shows the language and region counts of the
[published card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus), read from its headline and from the number
of Geofabrik extracts its method names, so its build
needs network access. Rebuild it after a card refresh that changes them. A PNG is drawn at twice the canvas size for
sharp screens and cut to 64 colours. Change a drawing in its scene file and commit the new PNG with it.
