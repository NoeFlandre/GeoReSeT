# Hero image

`hero.mjs` draws the pipeline shown at the top of the dataset card as hand-drawn icons, with
[rough.js](https://roughjs.com) and the Patrick Hand font (SIL OFL), embedded, in a "field notebook" style. It writes
`src/georeset/publish/assets/hero.png`, which ships with the package; every card build copies it to `assets/hero.png`.
Its style is shared with the hero images of
[`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment) and
[`packages/photos`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos), so the three cards read as a set.

```bash
cd tools/hero
npm ci
npm test        # the drawing is deterministic and names every step
npm run build   # re-render the PNG (needs Playwright's Chromium)
```

The language and region counts under the icons are read from the headline of the
[published card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus), so the build needs network access;
rebuild after a card refresh that changes them.
The PNG is drawn at twice the canvas size for sharp screens and cut to 64 colours.
Change the drawing in `SCENE`; commit the new PNG with it.
