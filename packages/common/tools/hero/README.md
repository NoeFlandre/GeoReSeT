# Hero images

The hand-drawn pipeline at the top of each GeoReSeT dataset card, drawn with [rough.js](https://roughjs.com) and
the Patrick Hand font (SIL OFL), embedded, in one "field notebook" style so the cards read as a set.

| File | What it holds |
|---|---|
| `engine.mjs` | the style, the shapes a scene is made of, and the SVG and PNG rendering |
| `scenes/corpus.mjs`, `scenes/photos.mjs`, `scenes/assessment.mjs`, `scenes/inat.mjs` | each dataset's drawing |
| `hero.mjs` | the command line: `node hero.mjs <corpus\|photos\|assessment\|inat> <output.png>` |
| `hero.test.mjs` | every drawing is deterministic, names its steps and embeds its font |

Each dataset package renders its own with `make hero`, which runs the tests and writes the PNG it ships:

| Package | PNG |
|---|---|
| corpus | `src/georeset/publish/assets/hero.png` |
| photos | `dataset/assets/pipeline.png` |
| assessment | `src/georeset_corpus_assessment/assets/pipeline.png` |

The `inat` drawing is the hero of [NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering), whose code is archived: render it with `node hero.mjs inat hero.png` and upload it to the card's `assets/hero.png` through a Hub pull request.

```bash
cd packages/common/tools/hero
npm ci
npm test                                  # no browser, no network
node hero.mjs photos /tmp/pipeline.png    # needs Playwright's Chromium
```

The corpus drawing shows the language and region counts of the
[published card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus), read from its headline, so its build
needs network access; rebuild it after a card refresh that changes them. A PNG is drawn at twice the canvas size for
sharp screens and cut to 64 colours. Change a drawing in its scene file and commit the new PNG with it.
