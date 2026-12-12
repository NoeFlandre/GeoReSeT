# Figures

Hand-drawn diagrams of the GeoReSeT pipelines, made with [rough.js](https://roughjs.com) and the
[Kalam](https://fonts.google.com/specimen/Kalam) font (SIL Open Font License), rendered to PDF (vector, font
embedded), SVG and PNG. All are 454 pt wide.

| folder | shows | design |
|---|---|---|
| `corpus-pipeline/` | an OpenStreetMap polygon, its websites, Wikipedia / Wikivoyage articles and description tags, their languages, the sentences with their two relevance labels, English translation and embedding | `D_example` |
| `photos-pipeline/` | photos from eight platforms, capped per H3 cell, then a SigLIP2 embedding and landscape score, and a Gemma and an LFM caption, each embedded by Harrier | `E_final` |
| `ground-truth/` | a sentence takes every class covering at least 10% of its polygon; a photo takes the class of the pixel under it | `B_two_panels` |

*Table: one row per figure, what it shows, and the design in its `design.js` that `figure.*` is drawn from.*

Each folder holds `design.js` (every design tried, as functions of `DESIGNS`; `FINAL` names the one used) and
the rendered `figure.pdf`, `figure.svg` and `figure.png`. `lib.js` holds the shared palette, text and icon
helpers. The numbers on the figures are written in `design.js`: change them there when the data changes.

## Rebuild

Needs Node 18+ and Google Chrome (`CHROME=/path/to/chrome` if it is not at `/usr/bin/google-chrome`).

```bash
cd figures
npm ci
npm run render                             # the three figure.{pdf,svg,png}
node render.mjs photos-pipeline --all      # every design of one figure, into photos-pipeline/out/
```

Rough strokes are seeded, so a rebuild draws the same strokes; only the PDF dates and PNG anti-aliasing change.
