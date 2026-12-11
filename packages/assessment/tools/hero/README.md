# Hero image

`hero.mjs` draws the eval pipeline shown at the top of the dataset card as hand-drawn icons,
with [rough.js](https://roughjs.com) and the Patrick Hand font (SIL OFL), embedded. Its "field
notebook" style is shared with the GeoReSeT-geotagged-photos card.
It writes `src/georeset_corpus_assessment/assets/pipeline.png`, which ships with the
package; every card refresh commits it to the dataset at `assets/pipeline.png`.

```bash
cd tools/hero
npm ci
npm test        # the drawing is deterministic and names every step
npm run build   # re-render the PNG (needs Playwright's Chromium)
```

The PNG is drawn at twice the canvas size for sharp screens and cut to 64 colours.
Change the drawing in `SCENE`; commit the new PNG with it.
