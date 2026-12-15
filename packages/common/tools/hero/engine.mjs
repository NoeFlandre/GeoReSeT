// The hand-drawn style of the PAMPA dataset cards' hero images (rough.js): the shapes a scene is made of,
// and the code that draws a scene as a self-contained SVG (the font is embedded) or renders it to PNG, the
// format the Hugging Face cards show. Each dataset's scene is in scenes/; hero.mjs is the command line.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";

import rough from "roughjs/bundled/rough.esm.js";

const PALETTE = 64;

// The project's colours (its pampas green #4e7a2c in three shades, its ink, on white) in a hand-drawn
// look: soft hatching and a handwritten hand.
export const STYLE = {
  background: "#ffffff",
  ink: "#1f2a30",
  muted: "#7a8490",
  paper: "#f1f6eb",
  fills: {
    text: "#4e7a2c",
    photo: "#87c358",
    predict: "#2f4a1b",
    truth: "#4e7a2c",
    score: "#2f4a1b",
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
export const box = (x, y, w, h, fill, options = {}) => ({
  kind: "box",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
export const ellipse = (x, y, w, h, fill, options = {}) => ({
  kind: "ellipse",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
export const polygon = (points, fill) => ({ kind: "polygon", points, fill });
export const line = (points, strokeWidth = STYLE.strokeWidth) => ({
  kind: "line",
  points,
  strokeWidth,
});
export const arrow = (points) => ({ kind: "arrow", points });
export const dot = (x, y, size = 14) => ({ kind: "dot", x, y, size });
export const text = (x, y, value, size, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});
export const title = (x, y, value) => text(x, y, value, 28, { bold: true });
export const caption = (x, y, value) => text(x, y, value, 19, { muted: true });

/** Every label of ``items``, in drawing order. */
export function labelsOf(items) {
  return items.filter((item) => item.kind === "text").map((item) => item.value);
}

/** Return ``items`` drawn on a ``width`` x ``height`` canvas as an SVG document; ``seed`` fixes the
 * hand-drawn strokes. */
export function heroSvg(items, { width, height }, seed = 7) {
  const generator = rough.generator({
    options: {
      seed,
      stroke: STYLE.ink,
      roughness: STYLE.roughness,
      strokeWidth: STYLE.strokeWidth,
    },
  });
  const body = items.map((item) => draw(generator, item)).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">
<style>${fontFace()}text{font-family:"${STYLE.font}",cursive;text-anchor:middle}</style>
<rect width="${width}" height="${height}" fill="${STYLE.background}"/>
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

/** Render ``svg``, of the given size, to ``output``: a PNG at twice the size, for sharp screens, cut to
 * 64 colours, which keeps the look at a fraction of the bytes. */
export async function render(output, svg, { width, height }) {
  const { chromium } = await import("playwright");
  const { default: UPNG } = await import("upng-js");
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width, height },
    deviceScaleFactor: 2,
  });
  await page.setContent(`<body style="margin:0">${svg}</body>`);
  await page.evaluate(() => document.fonts.ready);
  const image = UPNG.decode(await page.locator("svg").screenshot());
  await browser.close();
  const rgba = UPNG.toRGBA8(image);
  writeFileSync(
    output,
    Buffer.from(UPNG.encode(rgba, image.width, image.height, PALETTE)),
  );
}
