// Assessment: round-robin sample, regional test split, LLM and kNN scored on the same test texts. Width 454 pt.
const W = 454;
const M = { width: 0.8, color: C.muted };
const A = { width: 0.9, color: C.accent };

function stat(S, x, y, big, small, o = {}) {
  text(S, x, y, big, { size: o.size || 10, weight: 600, color: C.accent, anchor: 'middle' });
  if (small) text(S, x, y + (o.size || 10) * 0.95, small, { size: 6.5, color: C.muted, anchor: 'middle' });
}

// 1. pool: texts tied to one polygon, true classes from EUNIS and WorldCover
function pool(S, cx, cy) {
  docIcon(S, cx - 38, cy - 24, 22, 16, { lines: 2 });
  const m = landMap(S, cx - 10, cy - 22, 50, 44, { veil: 0.55 });
  const pts = osmOutline(S, m);
  dashed(S, cx - 15, cy - 13, pts[0][0] - 2, pts[0][1] + 1, { color: C.accent, width: 1 });
  tag(S, cx - 36, cy + 30, 'EUNIS', { w: 30 });
  tag(S, cx - 3, cy + 30, 'WorldCover', { w: 40 });
  text(S, cx - 1, cy + 50, 'true classes ≥ 10%', { size: 6.3, anchor: 'middle' });
}

// 2. round robin over H3 res-5 cells: each round takes one text per cell that still has some
function sample(S, cx, cy, r) {
  // per cell: [round 1, round 2, left over]
  const fill = [[1, 1, 2], [1, 0, 0], [1, 1, 1], [1, 1, 3], [1, 0, 0], [1, 1, 0], [1, 1, 1]];
  flower(cx, cy, r).forEach(([x, y], i) => {
    hex(S, x, y, r, i === 3 ? { fill: C.panel, fillStyle: 'solid' } : {});
    const [a, b, c] = fill[i], ds = [...Array(a).fill('dark'), ...Array(b).fill('light'), ...Array(c).fill('hollow')];
    const spots = [[-3.2, -2.6], [3.2, -2.6], [-3.2, 2.8], [3.2, 2.8], [0, 0]];
    ds.forEach((k, j) => dot(S, x + spots[j][0], y + spots[j][1], k));
  });
  const ly = cy + 2 * Math.sqrt(3) * r / 2 + r + 9;
  dot(S, cx - 26, ly, 'dark'); text(S, cx - 22, ly + 0.4, 'round 1', { size: 6, color: C.muted });
  dot(S, cx + 6, ly, 'light'); text(S, cx + 10, ly + 0.4, 'round 2', { size: 6, color: C.muted });
}

// 3. the LLM reads a text and names classes
function llm(S, cx, cy) {
  docIcon(S, cx - 20, cy - 14, 40, 26, { lines: 3 });
  tag(S, cx - 2, cy - 19, 'Qwen3.5-9B', { w: 40 });
  arrow(S, cx, cy + 15, cx, cy + 25, M);
  classes(S, cx - 13, cy + 28, ['tree', 'grass', 'water']);
}

// 4. res-2 parents: 20% of them are test regions
function split(S, cx, cy, R) {
  const test = new Set([2, 4]);
  flower(cx, cy, R).forEach(([x, y], i) => {
    const t = test.has(i);
    hex(S, x, y, R, t ? { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.6, fillWeight: 0.45, stroke: C.accent, strokeWidth: 1.3 } : { stroke: C.ink });
    // a few res-5 cells inside each parent
    for (const [u, v] of [[-0.35, -0.3], [0.3, -0.25], [0, 0.32]]) {
      const px = x + u * R, py = y + v * R;
      S.add(el('polygon', { points: hexPts(px, py, R * 0.17).map((p) => p.join(',')).join(' '), fill: C.white, stroke: t ? C.accent : C.muted, 'stroke-width': 0.5 }));
    }
  });
}

// kNN: a test text, its k nearest training texts (Harrier vectors), majority vote
function knn(S, cx, cy) {
  S.add(el('circle', { cx, cy, r: 24, fill: 'none', stroke: C.muted, 'stroke-width': 0.8, 'stroke-dasharray': '2.5 2' }));
  const near = [[-15, -12, 'tree'], [12, -15, 'tree'], [17, 6, 'grass'], [-4, 18, 'tree'], [-18, 8, 'grass'], [5, -4, 'tree']];
  const far = [[-34, -18], [32, -22], [36, 16], [-30, 24], [10, 30], [-6, -32]];
  for (const [u, v] of far) dot(S, cx + u, cy + v, 'hollow');
  for (const [u, v, k] of near) {
    S.add(el('line', { x1: cx, y1: cy, x2: cx + u, y2: cy + v, stroke: C.muted, 'stroke-width': 0.55 }));
    dot(S, cx + u, cy + v, k === 'tree' ? 'dark' : 'light');
  }
  S.add(S.rc.circle(cx, cy, 6, { fill: C.white, fillStyle: 'solid', stroke: C.accent, strokeWidth: 1.3, roughness: 0.4 }));
}

// rows of scored methods (no numbers: the results are in the results figure)
function methods(S, x, y0, w) {
  const rows = [['LLM', 'dark'], ['kNN, text', 'dark'], ['kNN, location', 'light'], ['majority class', 'hollow']];
  rows.forEach(([s, k], i) => {
    const y = y0 + i * 15;
    S.add(S.rc.rectangle(x, y, w, 11, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.8, roughness: 0.6 }));
    dot(S, x + 6, y + 5.5, k);
    text(S, x + 12, y + 5.8, s, { size: 6.3, weight: 500 });
  });
}

function twoRows() {
  const H = 274, S = mkSvg(W, H), cy = 62, hy = 10;
  // row 1: pool -> sample -> LLM -> split
  const p = 46, s = 146, l = 252, t = 370;
  head(S, p, hy, 'pool: texts and true classes');
  pool(S, p, cy);
  arrow(S, p + 40, cy, s - 34, cy, M);
  head(S, s, hy, 'round robin over H3 res-5 cells');
  sample(S, s, cy, 10.5);
  stat(S, s, cy + 60, '100k', 'texts sampled');
  arrow(S, s + 34, cy, l - 26, cy, M);
  head(S, l, hy, 'LLM, zero shot');
  llm(S, l, cy);
  stat(S, l, cy + 60, '100k', 'texts labelled');
  arrow(S, l + 26, cy, t - 52, cy, M);
  head(S, t, hy, 'H3 res-2 regions');
  split(S, t, cy, 17);
  text(S, t + 46, cy - 40, 'test 20%', { size: 6.5, weight: 600, color: C.accent });
  text(S, t + 46, cy + 40, 'train 80%', { size: 6.5, weight: 500, color: C.muted });
  stat(S, t, cy + 60, '~18k', 'sampled test texts');

  // row 2 panels
  const top = 146, ph = H - top - 3;
  S.add(S.rc.rectangle(3, top, 178, ph, { fill: C.panel, fillStyle: 'solid', stroke: 'none', roughness: 0.6 }));
  S.add(S.rc.rectangle(189, top, W - 192, ph, { fill: C.panel, fillStyle: 'solid', stroke: 'none', roughness: 0.6 }));

  // right panel: LLM vs kNN on the same test texts
  const ry = top + 12;
  text(S, 322, ry, 'LLM vs kNN, same test texts', { size: 7.5, weight: 600, color: C.accent, anchor: 'middle' });
  const kx = 394, ky = top + 54;
  knn(S, kx, ky);
  head(S, kx, ky + 36, 'k = 25 nearest Harrier vectors', { color: C.ink });
  head(S, kx, ky + 45, 'classes held by ≥ half of them');
  head(S, kx, ky + 54, 'train: whole pool in train regions');
  arrow(S, t + 38, cy + 66, kx + 10, ky - 28, { ...A, curve: [t + 44, ky - 36] });
  const mx = 214;
  methods(S, mx, top + 22, 78);
  arrow(S, kx - 30, ky, mx + 82, top + 43, M);
  arrow(S, l, cy + 76, l, top + 19, A);
  head(S, mx + 39, top + 94, 'micro and macro F1', { color: C.ink });
  head(S, mx + 39, top + 103, '95% bootstrap intervals');

  // left panel: fair comparison of two text groups (LLM)
  text(S, 11, ry, 'fair text groups, LLM', { size: 7.5, weight: 600, color: C.accent });
  dot(S, 14, ry + 13, 'dark'); text(S, 18, ry + 13.4, 'land use', { size: 6, color: C.muted });
  dot(S, 62, ry + 13, 'light'); text(S, 66, ry + 13.4, 'other', { size: 6, color: C.muted });
  dot(S, 14, ry + 22, 'dark'); text(S, 18, ry + 22.4, 'English', { size: 6, color: C.muted });
  dot(S, 62, ry + 22, 'light'); text(S, 66, ry + 22.4, 'translated', { size: 6, color: C.muted });
  const gy = top + 64;
  groups(S, 30, gy, 10.5);
  arrow(S, 70, gy, 94, gy, M);
  balance(S, 126, gy);
  head(S, 41, top + 92, 'shared res-5 cells', { color: C.ink });
  head(S, 126, top + 92, 'same class mix', { color: C.ink });
  head(S, 126, top + 101, 'by reweighting');
  text(S, 92, top + 116, 'weighted F1 vs majority class', { size: 7, weight: 600, color: C.accent, anchor: 'middle' });
  return S;
}

// B. Light: one row, sample -> test regions -> LLM and kNN -> F1 against EUNIS / WorldCover.
function light() {
  const H = 122, S = mkSvg(W, H), cy = 54, hy = 10;
  const s = 52, t = 168, p = 292, f = 398;
  head(S, s, hy, 'round robin, H3 res-5 cells');
  sample(S, s, cy - 4, 10.5);
  stat(S, s, H - 20, '100k', 'sampled texts');
  arrow(S, s + 34, cy - 4, t - 46, cy - 4, M);
  head(S, t, hy, '20% of res-2 regions as test');
  split(S, t, cy - 4, 14);
  stat(S, t, H - 20, '~18k', 'test texts');
  // two predictors
  const ly = cy - 24, ky = cy + 22;
  arrow(S, t + 44, cy - 12, p - 26, ly, M);
  arrow(S, t + 44, cy + 4, p - 26, ky, M);
  docIcon(S, p - 18, ly - 11, 36, 22, { lines: 2 });
  tag(S, p - 4, ly - 16, 'LLM', { w: 22 });
  S.add(el('circle', { cx: p, cy: ky, r: 13, fill: 'none', stroke: C.muted, 'stroke-width': 0.8, 'stroke-dasharray': '2.5 2' }));
  for (const [u, v, k] of [[-8, -6, 'dark'], [7, -8, 'dark'], [9, 4, 'light'], [-2, 10, 'dark'], [-10, 5, 'light']]) {
    S.add(el('line', { x1: p, y1: ky, x2: p + u, y2: ky + v, stroke: C.muted, 'stroke-width': 0.5 }));
    dot(S, p + u, ky + v, k);
  }
  S.add(S.rc.circle(p, ky, 5, { fill: C.white, fillStyle: 'solid', stroke: C.accent, strokeWidth: 1.2, roughness: 0.4 }));
  text(S, p + 18, ky + 1, 'kNN', { size: 7, weight: 600, color: C.accent });
  text(S, p, H - 20, 'k = 25 Harrier neighbours', { size: 6.3, color: C.muted, anchor: 'middle' });
  text(S, p, H - 11, 'from train regions', { size: 6.3, color: C.muted, anchor: 'middle' });
  // F1 against the truth
  arrow(S, p + 22, ly, f - 26, cy - 6, M);
  arrow(S, p + 34, ky, f - 26, cy + 2, M);
  head(S, f, hy, 'same test texts');
  scoreBox(S, f, cy - 2);
  tag(S, f - 31, cy + 20, 'EUNIS', { w: 28 });
  tag(S, f + 0, cy + 20, 'WorldCover', { w: 38 });
  text(S, f, H - 20, 'micro and macro', { size: 6.3, color: C.muted, anchor: 'middle' });
  return S;
}

// C. Light, one row, with the pool: the test texts come from the 100k sample, the kNN neighbours from the
// whole pool in the train regions, and several k are scored.
function lightPool() {
  const H = 140, S = mkSvg(W, H), cy = 50, hy = 10;
  const o = 30, s = 112, t = 202, p = 306, f = 414;
  // pool
  head(S, o, hy, 'pool');
  for (const d of [0, 4, 8]) docIcon(S, o - 16 + d, cy - 18 + d, 24, 18, { lines: 2 });
  text(S, o, cy + 22, 'every text', { size: 6.3, color: C.muted, anchor: 'middle' });
  text(S, o, cy + 31, 'with its truth', { size: 6.3, color: C.muted, anchor: 'middle' });
  arrow(S, o + 20, cy - 4, s - 32, cy - 4, M);
  // sample
  head(S, s, hy, 'round robin, res-5 cells');
  sample(S, s, cy - 4, 9.5);
  stat(S, s, cy + 46, '100k', 'sampled texts');
  arrow(S, s + 31, cy - 4, t - 40, cy - 4, M);
  // test regions
  head(S, t, hy, '20% of res-2 as test');
  split(S, t, cy - 4, 12);
  stat(S, t, cy + 46, '~18k', 'sampled test texts');
  // predictors
  const ly = cy - 22, ky = cy + 20;
  arrow(S, t + 38, cy - 10, p - 24, ly, M);
  arrow(S, t + 38, cy + 2, p - 18, ky - 4, M);
  docIcon(S, p - 18, ly - 11, 36, 22, { lines: 2 });
  tag(S, p - 4, ly - 16, 'LLM', { w: 22 });
  S.add(el('circle', { cx: p, cy: ky, r: 13, fill: 'none', stroke: C.muted, 'stroke-width': 0.8, 'stroke-dasharray': '2.5 2' }));
  for (const [u, v, k] of [[-8, -6, 'dark'], [7, -8, 'dark'], [9, 4, 'light'], [-2, 10, 'dark'], [-10, 5, 'light']]) {
    S.add(el('line', { x1: p, y1: ky, x2: p + u, y2: ky + v, stroke: C.muted, 'stroke-width': 0.5 }));
    dot(S, p + u, ky + v, k);
  }
  S.add(S.rc.circle(p, ky, 5, { fill: C.white, fillStyle: 'solid', stroke: C.accent, strokeWidth: 1.2, roughness: 0.4 }));
  text(S, p + 18, ky - 3, 'kNN', { size: 7, weight: 600, color: C.accent });
  text(S, p + 18, ky + 6, 'k = 1 to 50', { size: 6.3, color: C.muted });
  // training lane: the whole pool in the train regions, not the sample
  const lane = H - 12;
  S.add(S.rc.curve([[o, cy + 38], [o + 6, lane], [p - 40, lane], [p - 10, ky + 16]], { stroke: C.accent, strokeWidth: 1, roughness: 0.6, disableMultiStroke: true }));
  arrow(S, p - 13, ky + 19, p - 7, ky + 12, A);
  text(S, (o + p) / 2 - 10, lane - 6, 'neighbours: every pool text in the train regions, not only the 100k', { size: 6.5, weight: 500, color: C.accent, anchor: 'middle' });
  // F1 against the truth
  arrow(S, p + 22, ly, f - 26, cy - 8, M);
  arrow(S, p + 56, ky, f - 26, cy + 2, M);
  head(S, f, hy, 'same test texts');
  scoreBox(S, f, cy - 3);
  tag(S, f - 33, cy + 18, 'EUNIS', { w: 28 });
  tag(S, f - 2, cy + 18, 'WorldCover', { w: 38 });
  text(S, f, cy + 40, 'micro and macro F1', { size: 6.3, color: C.muted, anchor: 'middle' });
  return S;
}

const DESIGNS = {
  // A. Sampling on top, the two comparisons below.
  // B. Light, one row: the LLM vs kNN part only (the text groups are ../text-groups).
  B_light() { return light(); },

  // C. B with the pool and the kNN training lane, every k.
  C_light_pool() { return lightPool(); },

  A_two_rows() { return twoRows(); },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'C_light_pool';
