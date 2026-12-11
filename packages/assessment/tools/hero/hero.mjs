// The hero image of the dataset card: the whole eval in hand-drawn icons (rough.js).
//
// Sentences and photo captions go to a predictor (an LLM, or nearest neighbours in
// embedding space); their predicted land classes are checked against the map at their
// place (EUNIS or WorldCover), and F1 with 95% intervals scores the match.
// `heroSvg()` returns a self-contained SVG (the font is embedded); run this file to
// render it to PNG, the format the Hugging Face card shows:
//
//   npm ci && npm run build
//
// The style is shared with the GeoReSeT-geotagged-photos card, so the two read as a set.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

import rough from "roughjs/bundled/rough.esm.js";

export const WIDTH = 1460;
export const HEIGHT = 570;
const PALETTE = 64;

// Field notebook: warm earth tones on paper, soft hatching, a handwritten hand.
const STYLE = {
  background: "#fbf6ec",
  ink: "#3b2f2a",
  muted: "#7a6a5c",
  paper: "#fffdf8",
  fills: {
    text: "#4f7cac",
    photo: "#d0663a",
    predict: "#8e5f9e",
    truth: "#6f9a55",
    score: "#e0a526",
  },
  hatching: {
    fillStyle: "hachure",
    hachureGap: 6,
    fillWeight: 1.6,
    hachureAngle: -41,
  },
  roughness: 1.5,
  strokeWidth: 2.2,
  font: "Patrick Hand",
};

// One shape or label of the drawing, kept as data so the labels can be listed.
// A shape's ``fill`` is a role of STYLE.fills (hatched), "paper", "ink" or none;
// ``solid`` fills a small shape flat, where hatching would be noise.
const box = (x, y, w, h, fill, options = {}) => ({
  kind: "box",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
const ellipse = (x, y, w, h, fill, options = {}) => ({
  kind: "ellipse",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
const polygon = (points, fill) => ({ kind: "polygon", points, fill });
const line = (points, strokeWidth = STYLE.strokeWidth) => ({
  kind: "line",
  points,
  strokeWidth,
});
const arrow = (points) => ({ kind: "arrow", points });
const dot = (x, y, size = 14) => ({ kind: "dot", x, y, size });
const text = (x, y, value, size, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});
const title = (x, y, value) => text(x, y, value, 28, { bold: true });
const caption = (x, y, value) => text(x, y, value, 19, { muted: true });

// --- Icons: (x, y) is the top-left corner of each ----------------------------

const sentencesIcon = (x, y) => [
  box(x, y, 96, 120, "text"),
  box(x + 14, y + 16, 68, 88, "paper"),
  ...[0, 1, 2, 3].map((k) =>
    line(
      [
        [x + 24, y + 34 + k * 17],
        [x + 72 - (k === 3) * 20, y + 34 + k * 17],
      ],
      2,
    ),
  ),
];

const cameraIcon = (x, y) => [
  box(x + 32, y, 46, 22, "photo"),
  box(x, y + 16, 128, 90, "photo"),
  ellipse(x + 64, y + 61, 58, 58, "paper"),
  ellipse(x + 64, y + 61, 24, 24, "paper"),
];

const llmIcon = (x, y) => [
  polygon(
    [
      [x + 40, y + 88],
      [x + 28, y + 122],
      [x + 72, y + 92],
    ],
    "predict",
  ),
  ellipse(x + 75, y + 55, 150, 100, "predict"),
  ...[-30, 0, 30].map((dx) => dot(x + 75 + dx, y + 55)),
];

const neighboursIcon = (x, y) => [
  ellipse(x + 75, y + 60, 140, 110, "paper", { dashed: true }),
  dot(x + 75, y + 60, 18),
  ...[
    [-38, -20],
    [30, -30],
    [40, 22],
    [-20, 34],
    [-50, 12],
  ].map(([dx, dy]) =>
    ellipse(x + 75 + dx, y + 60 + dy, 20, 20, "predict", { solid: true }),
  ),
];

const mapIcon = (x, y) => [
  polygon(
    [
      [x, y + 20],
      [x + 60, y],
      [x + 120, y + 20],
      [x + 180, y],
      [x + 180, y + 120],
      [x + 120, y + 140],
      [x + 60, y + 120],
      [x, y + 140],
    ],
    "truth",
  ),
  line(
    [
      [x + 60, y],
      [x + 60, y + 120],
    ],
    1.6,
  ),
  line(
    [
      [x + 120, y + 20],
      [x + 120, y + 140],
    ],
    1.6,
  ),
  polygon(
    [
      [x + 75, y + 52],
      [x + 105, y + 52],
      [x + 90, y + 92],
    ],
    "ink",
  ),
  ellipse(x + 90, y + 47, 36, 36, "paper"),
];

// Three bars with their confidence intervals.
const scoreIcon = (x, y) => [
  line([
    [x, y + 140],
    [x + 170, y + 140],
  ]),
  ...[
    [10, 70],
    [65, 100],
    [120, 55],
  ].flatMap(([dx, height]) => {
    const [left, mid, right] = [x + dx + 10, x + dx + 20, x + dx + 30];
    const [low, high] = [y + 162 - height, y + 118 - height];
    return [
      box(x + dx, y + 140 - height, 40, height, "score"),
      line(
        [
          [mid, high],
          [mid, low],
        ],
        2,
      ),
      line(
        [
          [left, high],
          [right, high],
        ],
        2,
      ),
      line(
        [
          [left, low],
          [right, low],
        ],
        2,
      ),
    ];
  }),
];

const SCENE = [
  // The texts.
  ...sentencesIcon(105, 40),
  title(153, 196, "sentences"),
  caption(153, 224, "yes · no · translated"),
  ...cameraIcon(89, 280),
  title(153, 425, "captions"),
  caption(153, 453, "Gemma · LFM3-VL"),
  // Every text goes to both predictors.
  line([
    [262, 110],
    [320, 230],
    [262, 340],
  ]),
  dot(320, 230),
  arrow([
    [320, 230],
    [380, 130],
    [430, 110],
  ]),
  arrow([
    [320, 230],
    [380, 330],
    [430, 350],
  ]),
  ...llmIcon(450, 30),
  title(525, 190, "LLM"),
  ...neighboursIcon(450, 280),
  title(525, 435, "k-NN"),
  // Predicted classes against the map at the place.
  arrow([
    [620, 100],
    [800, 150],
    [900, 215],
  ]),
  arrow([
    [620, 350],
    [800, 300],
    [900, 250],
  ]),
  text(950, 245, "vs", 46, { bold: true }),
  ...mapIcon(860, 330),
  title(950, 510, "EUNIS · WorldCover"),
  caption(950, 538, "the map at the place"),
  arrow([
    [950, 325],
    [950, 275],
  ]),
  // The score, and the slices it is reported on.
  arrow([
    [1000, 232],
    [1170, 232],
  ]),
  ...scoreIcon(1210, 120),
  title(1295, 320, "F1 ± 95% CI"),
  caption(1295, 348, "per source · place"),
  caption(1295, 372, "label · language"),
];

/** Every label of the drawing, in drawing order. */
export const LABELS = SCENE.filter((item) => item.kind === "text").map(
  (item) => item.value,
);

/** Return the drawing as an SVG document; ``seed`` fixes the hand-drawn strokes. */
export function heroSvg(seed = 7) {
  const generator = rough.generator({
    options: {
      seed,
      stroke: STYLE.ink,
      roughness: STYLE.roughness,
      strokeWidth: STYLE.strokeWidth,
    },
  });
  const body = SCENE.map((item) => draw(generator, item)).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${HEIGHT}" width="${WIDTH}" height="${HEIGHT}">
<style>${fontFace()}text{font-family:"${STYLE.font}",cursive;text-anchor:middle}</style>
<rect width="${WIDTH}" height="${HEIGHT}" fill="${STYLE.background}"/>
${body}
</svg>
`;
}

function fillOptions(fill, solid = false) {
  if (!fill) return {};
  const flat = { paper: STYLE.paper, ink: STYLE.ink }[fill];
  if (flat) return { fill: flat, fillStyle: "solid" };
  const colour = STYLE.fills[fill];
  return solid
    ? { fill: colour, fillStyle: "solid" }
    : { fill: colour, ...STYLE.hatching };
}

function draw(generator, item) {
  const options = fillOptions(item.fill, item.solid);
  switch (item.kind) {
    case "box":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, options),
      );
    case "ellipse":
      return paths(
        generator,
        generator.ellipse(item.x, item.y, item.w, item.h, {
          ...options,
          ...(item.dashed ? { strokeLineDash: [8, 8] } : {}),
        }),
      );
    case "polygon":
      return paths(generator, generator.polygon(item.points, options));
    case "line":
      return paths(
        generator,
        generator.linearPath(item.points, { strokeWidth: item.strokeWidth }),
      );
    case "dot":
      return paths(
        generator,
        generator.circle(item.x, item.y, item.size, {
          ...fillOptions("ink"),
          roughness: 0.6,
        }),
      );
    case "arrow":
      return arrowPaths(generator, item.points);
    default:
      return label(item);
  }
}

// Coordinates to a tenth of a pixel: hatching can differ in the last float digit
// from run to run, and the file is smaller.
const rounded = (d) =>
  d.replace(/-?\d+\.\d+/g, (number) => Number(number).toFixed(1));

function paths(generator, drawable) {
  return generator
    .toPaths(drawable)
    .map(
      (path) =>
        `<path d="${rounded(path.d)}" stroke="${path.stroke}" stroke-width="${path.strokeWidth}" fill="${path.fill ?? "none"}"/>`,
    )
    .join("");
}

// A shaft through ``points`` (curved through three) and a two-stroke head.
function arrowPaths(generator, points) {
  const options = { strokeWidth: STYLE.strokeWidth - 0.5 };
  const [tipX, tipY] = points.at(-1);
  const [fromX, fromY] = points.at(-2);
  const angle = Math.atan2(tipY - fromY, tipX - fromX);
  const barb = (turn) => [
    tipX - 18 * Math.cos(angle + turn),
    tipY - 18 * Math.sin(angle + turn),
  ];
  return [
    points.length > 2
      ? generator.curve(points, options)
      : generator.linearPath(points, options),
    generator.linearPath([barb(0.45), [tipX, tipY], barb(-0.45)], options),
  ]
    .map((drawable) => paths(generator, drawable))
    .join("");
}

function label({ x, y, value, size, bold = false, muted = false }) {
  const weight = bold ? ' font-weight="700"' : "";
  const colour = muted ? STYLE.muted : STYLE.ink;
  const safe = value.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${colour}"${weight}>${safe}</text>`;
}

// Patrick Hand (SIL Open Font License), embedded so the SVG renders the same
// anywhere. Its "1" does not read as "l", which matters for F1.
function fontFace() {
  const file = createRequire(import.meta.url).resolve(
    "@fontsource/patrick-hand/files/patrick-hand-latin-400-normal.woff2",
  );
  const data = readFileSync(file).toString("base64");
  return `@font-face{font-family:"${STYLE.font}";src:url(data:font/woff2;base64,${data}) format("woff2")}`;
}

/** Render the drawing to ``output``: a PNG at twice the size, for sharp screens,
 * cut to 64 colours, which keeps the look at a fraction of the bytes. */
async function render(output) {
  const { chromium } = await import("playwright");
  const { default: UPNG } = await import("upng-js");
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: WIDTH, height: HEIGHT },
    deviceScaleFactor: 2,
  });
  await page.setContent(`<body style="margin:0">${heroSvg()}</body>`);
  await page.evaluate(() => document.fonts.ready);
  const image = UPNG.decode(await page.locator("svg").screenshot());
  await browser.close();
  const rgba = UPNG.toRGBA8(image);
  writeFileSync(
    output,
    Buffer.from(UPNG.encode(rgba, image.width, image.height, PALETTE)),
  );
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  await render(process.argv[2] ?? "pipeline.png");
}
