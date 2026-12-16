// Shared helpers of the diagrams (rough.js, "field notebook" style): palette, text, icons, arrows.
const C = { accent: '#4E7A2C', ink: '#1F2A30', panel: '#EAF5E2', muted: '#7A8490', light: '#98CC71', white: '#FFFFFF' };
const NS = 'http://www.w3.org/2000/svg';
const SEED = 7;

// Example land-cover classes (WorldCover-like names, generic enough for EUNIS too).
const CLS = {
  tree:  { name: 'Tree cover', o: { fill: C.accent, fillStyle: 'hachure', hachureGap: 3, fillWeight: 0.55, hachureAngle: -45 } },
  grass: { name: 'Grassland',  o: { fill: C.light,  fillStyle: 'hachure', hachureGap: 4.2, fillWeight: 0.55, hachureAngle: 45 } },
  crop:  { name: 'Cropland',   o: { fill: C.muted,  fillStyle: 'hachure', hachureGap: 3.2, fillWeight: 0.5, hachureAngle: 0 } },
  built: { name: 'Built-up',   o: { fill: C.ink,    fillStyle: 'cross-hatch', hachureGap: 2.6, fillWeight: 0.45 } },
  water: { name: 'Water',      o: { fill: C.accent, fillStyle: 'zigzag', hachureGap: 3.6, fillWeight: 0.5, hachureAngle: 90 } },
};

// Map regions in normalised coords; later = on top. Background is grassland.
const REGIONS = [
  ['tree',  [[0,0],[0.47,0],[0.53,0.22],[0.42,0.5],[0.33,0.72],[0,0.8]]],
  ['crop',  [[0.7,0],[1,0],[1,1],[0.64,1],[0.71,0.62],[0.66,0.3]]],
  ['water', [[0,0.86],[0.22,0.8],[0.44,0.9],[0.55,1],[0,1]]],
  ['built', [[0.46,0.58],[0.58,0.56],[0.6,0.74],[0.47,0.76]]],
];
// OSM polygon the sentence is tied to.
const OSM = [[0.16,0.22],[0.44,0.1],[0.6,0.32],[0.56,0.66],[0.38,0.76],[0.2,0.56]];
// Photo location.
const PHOTO = [0.85, 0.83];

function pip(p, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function classAt(p) {
  let c = 'grass';
  for (const [k, poly] of REGIONS) if (pip(p, poly)) c = k;
  return c;
}
// Real shares of each class inside the OSM polygon (sampled).
function shares() {
  const n = {}; let tot = 0;
  for (let i = 0; i < 600; i++) for (let j = 0; j < 600; j++) {
    const p = [(i + 0.5) / 600, (j + 0.5) / 600];
    if (!pip(p, OSM)) continue;
    const c = classAt(p); n[c] = (n[c] || 0) + 1; tot++;
  }
  return Object.entries(n).map(([k, v]) => [k, Math.round(100 * v / tot)]).sort((a, b) => b[1] - a[1]);
}

function mkSvg(w, h) {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('xmlns', NS);
  svg.setAttribute('width', w + 'pt'); svg.setAttribute('height', h + 'pt');
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  document.body.appendChild(svg);
  const rc = rough.svg(svg, { options: { seed: SEED, roughness: 1.1, bowing: 0.8, strokeWidth: 0.9, stroke: C.ink } });
  return { svg, rc, add: (n) => { svg.appendChild(n); return n; } };
}
function el(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
}
// The web font subset lacks ≥ and →, so draw them as strokes.
function text(S, x, y, s, o = {}) {
  if (!/[≥→]/.test(s)) return text1(S, x, y, s, o);
  const sz = o.size || 8, parts = s.split(/([≥→])/).map(t => t.trim()).filter(t => t !== ''), gap = sz * 0.28;
  const symW = { '≥': sz * 0.62 + 2 * gap, '→': sz * 1.05 + 2 * gap };
  const widths = parts.map(t => symW[t] ?? (() => { const n = text1(S, 0, 0, t, { ...o, anchor: 'start' }); const w = n.getComputedTextLength(); n.remove(); return w; })());
  const tot = widths.reduce((a, b) => a + b, 0);
  let cx = o.anchor === 'middle' ? x - tot / 2 : o.anchor === 'end' ? x - tot : x;
  const col = o.color || C.ink, sw = sz * (o.weight >= 600 ? 0.1 : 0.085);
  const g = S.add(el('g', {}));
  parts.forEach((t, i) => {
    const w = widths[i];
    if (t === '≥') {
      const a = cx + gap + sz * 0.1, b = cx + gap + sz * 0.52, h = sz * 0.24, yc = y - sz * 0.1;
      g.appendChild(el('path', { d: `M${a},${yc - h} L${b},${yc} L${a},${yc + h} M${a},${yc + h + sz * 0.22} L${b},${yc + h + sz * 0.22}`, stroke: col, 'stroke-width': sw, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
    } else if (t === '→') {
      const a = cx + gap + sz * 0.1, b = cx + w - gap - sz * 0.1, yc = y, h = sz * 0.22;
      g.appendChild(el('path', { d: `M${a},${yc} L${b},${yc} M${b - h * 1.2},${yc - h} L${b},${yc} L${b - h * 1.2},${yc + h}`, stroke: col, 'stroke-width': sw, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
    } else {
      const n = text1(S, cx, y, t, { ...o, anchor: 'start' }); g.appendChild(n);
    }
    cx += w;
  });
  return g;
}
function text1(S, x, y, s, o = {}) {
  return S.add(el('text', {
    x, y, 'font-family': 'Kalam', 'font-size': o.size || 8, 'font-weight': o.weight || 400,
    fill: o.color || C.ink, 'text-anchor': o.anchor || 'start', 'dominant-baseline': o.base || 'middle',
    ...(o.italic ? { 'font-style': 'italic' } : {}),
  }, s));
}
const scale = (poly, x, y, w, h) => poly.map(([u, v]) => [x + u * w, y + v * h]);

// Land-cover map. Returns helpers to place things in map coords.
function landMap(S, x, y, w, h, o = {}) {
  const g = S.add(el('g', {}));
  const clip = 'clip' + Math.random().toString(36).slice(2, 8);
  const defs = S.add(el('defs', {}));
  const cp = el('clipPath', { id: clip }); cp.appendChild(el('rect', { x, y, width: w, height: h })); defs.appendChild(cp);
  const inner = el('g', { 'clip-path': `url(#${clip})`, opacity: o.opacity ?? 0.55 }); g.appendChild(inner);
  const pad = 6;
  inner.appendChild(S.rc.rectangle(x - pad, y - pad, w + 2 * pad, h + 2 * pad, { ...CLS.grass.o, stroke: 'none' }));
  for (const [k, poly] of REGIONS) {
    const pts = scale(poly.map(([u, v]) => [u < 0.001 ? -0.05 : u > 0.999 ? 1.05 : u, v < 0.001 ? -0.05 : v > 0.999 ? 1.05 : v]), x, y, w, h);
    inner.appendChild(el('polygon', { points: pts.map(p => p.join(',')).join(' '), fill: C.white }));
    inner.appendChild(S.rc.polygon(pts, { ...CLS[k].o, stroke: C.muted, strokeWidth: 0.5, roughness: 0.9 }));
  }
  if (o.grid) {
    const n = o.grid, cw = w / n, rows = Math.round(h / cw), ch = h / rows;
    for (let i = 1; i < n; i++) inner.appendChild(el('line', { x1: x + i * cw, y1: y, x2: x + i * cw, y2: y + h, stroke: C.white, 'stroke-width': 0.6, opacity: 0.9 }));
    for (let j = 1; j < rows; j++) inner.appendChild(el('line', { x1: x, y1: y + j * ch, x2: x + w, y2: y + j * ch, stroke: C.white, 'stroke-width': 0.6, opacity: 0.9 }));
    g.cell = (u, v) => { const i = Math.floor(u * n), j = Math.floor(v * rows); return [x + i * cw, y + j * ch, cw, ch]; };
  }
  if (o.veil) {
    const pp = scale(OSM, x, y, w, h);
    g.appendChild(el('path', { d: `M${x},${y}h${w}v${h}h${-w}Z M` + pp.map(p => p.join(',')).join(' L') + 'Z', 'fill-rule': 'evenodd', fill: C.white, opacity: o.veil, 'clip-path': `url(#${clip})` }));
  }
  g.appendChild(S.rc.rectangle(x, y, w, h, { stroke: C.ink, strokeWidth: 1 }));
  g.at = (u, v) => [x + u * w, y + v * h];
  g.poly = (poly) => scale(poly, x, y, w, h);
  return g;
}
function osmOutline(S, m, o = {}) {
  const pts = m.poly(OSM);
  S.add(el('polygon', { points: pts.map(p => p.join(',')).join(' '), fill: C.white, opacity: o.veil ?? 0 }));
  S.add(S.rc.polygon(pts, { stroke: C.accent, strokeWidth: 2.2, roughness: 1.2 }));
  return pts;
}
function pin(S, x, y, s = 1) {
  // teardrop tip at (x, y)
  const r = 4.2 * s;
  const d = `M ${x} ${y} C ${x - 1.5 * s} ${y - 4 * s}, ${x - r} ${y - 6 * s}, ${x - r} ${y - 9 * s} A ${r} ${r} 0 1 1 ${x + r} ${y - 9 * s} C ${x + r} ${y - 6 * s}, ${x + 1.5 * s} ${y - 4 * s}, ${x} ${y} Z`;
  S.add(S.rc.path(d, { fill: C.accent, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.8, roughness: 0.6 }));
  S.add(el('circle', { cx: x, cy: y - 9 * s, r: 1.5 * s, fill: C.white }));
}
function pixelBox(S, cell) {
  const [x, y, w, h] = cell;
  S.add(S.rc.rectangle(x, y, w, h, { stroke: C.accent, strokeWidth: 2, roughness: 0.6 }));
}
function docIcon(S, x, y, w = 34, h = 26, o = {}) {
  S.add(S.rc.rectangle(x, y, w, h, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 1 }));
  const n = o.lines || 3;
  for (let i = 0; i < n; i++) {
    const ly = y + (i + 1) * h / (n + 1), lw = i === n - 1 ? w * 0.45 : w - 10;
    S.add(S.rc.line(x + 5, ly, x + 5 + lw, ly, { stroke: C.muted, strokeWidth: 1.1, roughness: 0.8 }));
  }
}
function cameraIcon(S, x, y, w = 34, h = 24) {
  S.add(S.rc.rectangle(x + w * 0.32, y - 4, w * 0.3, 5, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.9 }));
  S.add(S.rc.rectangle(x, y, w, h, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 1 }));
  S.add(S.rc.circle(x + w / 2, y + h / 2 + 1, h * 0.62, { stroke: C.ink, strokeWidth: 1, fill: C.panel, fillStyle: 'solid', roughness: 0.5 }));
  S.add(el('circle', { cx: x + w / 2, cy: y + h / 2 + 1, r: h * 0.14, fill: C.accent }));
}
function arrow(S, x1, y1, x2, y2, o = {}) {
  const col = o.color || C.ink, sw = o.width || 1;
  if (o.curve) {
    const [cx, cy] = o.curve;
    S.add(S.rc.curve([[x1, y1], [cx, cy], [x2, y2]], { stroke: col, strokeWidth: sw, roughness: 0.7, disableMultiStroke: true }));
    x1 = cx; y1 = cy;
  } else S.add(S.rc.line(x1, y1, x2, y2, { stroke: col, strokeWidth: sw, roughness: 0.7, disableMultiStroke: true }));
  const a = Math.atan2(y2 - y1, x2 - x1), L = 5.5;
  for (const s of [-1, 1]) S.add(S.rc.line(x2, y2, x2 - L * Math.cos(a + s * 0.45), y2 - L * Math.sin(a + s * 0.45), { stroke: col, strokeWidth: sw, roughness: 0.5 }));
}
function dashed(S, x1, y1, x2, y2, o = {}) {
  S.add(el('line', { x1, y1, x2, y2, stroke: o.color || C.muted, 'stroke-width': o.width || 0.9, 'stroke-dasharray': o.dash || '2.5 2', 'stroke-linecap': 'round' }));
}
function swatch(S, k, x, y, w = 10, h = 10) {
  S.add(el('rect', { x, y, width: w, height: h, fill: C.white }));
  S.add(S.rc.rectangle(x, y, w, h, { ...CLS[k].o, stroke: C.ink, strokeWidth: 0.7, roughness: 0.7 }));
}
// Label chip: swatch + name (+ optional share). Returns width.
function chip(S, k, x, y, o = {}) {
  const label = CLS[k].name + (o.share != null ? `  ${o.share}%` : '');
  const t = text(S, 0, 0, label, { size: o.size || 7.5, weight: 500 });
  const tw = t.getComputedTextLength(); t.remove();
  const h = o.h || 15, w = tw + 24;
  const off = !!o.off;
  S.add(S.rc.rectangle(x, y, w, h, { fill: off ? C.white : C.panel, fillStyle: 'solid', stroke: off ? C.muted : C.ink, strokeWidth: 0.9, roughness: 0.8 }));
  swatch(S, k, x + 4, y + (h - 8) / 2, 8, 8);
  text(S, x + 16, y + h / 2 + 0.3, label, { size: o.size || 7.5, weight: 500, color: off ? C.muted : C.ink });
  if (off) S.add(S.rc.line(x - 2, y + h / 2, x + w + 2, y + h / 2, { stroke: C.accent, strokeWidth: 0.8, roughness: 1, disableMultiStroke: true }));
  return w;
}

// ---------- assessment figures: H3 cells, dots, tags, text groups ----------
// flat-top hexagon
const hexPts = (cx, cy, r) => [0, 1, 2, 3, 4, 5].map((i) => [cx + r * Math.cos(i * Math.PI / 3), cy + r * Math.sin(i * Math.PI / 3)]);
function hex(S, cx, cy, r, o = {}) { return S.add(S.rc.polygon(hexPts(cx, cy, r), { stroke: C.ink, strokeWidth: 0.8, roughness: 0.6, ...o })); }
// centres of a 7-cell flower
function flower(cx, cy, r) {
  const dx = 1.5 * r, dy = Math.sqrt(3) / 2 * r;
  return [[cx, cy - 2 * dy], [cx - dx, cy - dy], [cx + dx, cy - dy], [cx, cy], [cx - dx, cy + dy], [cx + dx, cy + dy], [cx, cy + 2 * dy]];
}
const head = (S, x, y, s, o = {}) => text(S, x, y, s, { size: 6.5, weight: 500, anchor: 'middle', color: C.muted, ...o });
const dot = (S, x, y, kind) => S.add(el('circle', kind === 'hollow'
  ? { cx: x, cy: y, r: 1.15, fill: C.white, stroke: C.muted, 'stroke-width': 0.55 }
  : { cx: x, cy: y, r: 1.25, fill: kind === 'light' ? C.light : kind === 'ink' ? C.ink : C.accent }));
function tag(S, x, y, s, o = {}) {
  const w = o.w || 34;
  S.add(S.rc.rectangle(x, y, w, 10, { fill: o.fill || C.accent, fillStyle: 'solid', stroke: 'none', roughness: 0.4 }));
  text(S, x + w / 2, y + 5.3, s, { size: 6, weight: 600, color: o.color || C.white, anchor: 'middle' });
}
function cross(S, x, y, s = 3) {
  S.add(el('path', { d: `M${x - s},${y - s} L${x + s},${y + s} M${x + s},${y - s} L${x - s},${y + s}`, stroke: C.accent, 'stroke-width': 1.1, 'stroke-linecap': 'round' }));
}
// class-set swatches (stand-ins for EUNIS / WorldCover classes)
function classes(S, x, y, ks, s = 7) { ks.forEach((k, i) => swatch(S, k, x + i * (s + 2.5), y, s, s)); }
// fair text groups: cells with both groups kept, then the class mix evened out
function groups(S, x0, cy, r) {
  const cells = [[x0, cy - 13, ['dark', 'light', 'dark'], true], [x0, cy + 13, ['dark', 'dark'], false], [x0 + 22, cy, ['light', 'dark', 'light'], true]];
  for (const [x, y, ds, keep] of cells) {
    hex(S, x, y, r, keep ? { fill: C.white, fillStyle: 'solid' } : { stroke: C.muted });
    ds.forEach((k, j) => dot(S, x - 3.5 + j * 3.5, y + (j % 2 ? 2 : -2), k));
    if (!keep) cross(S, x + r * 0.9, y - r * 0.6, 2.6);
  }
}
// balance: two pans with the same class mix
function balance(S, cx, cy) {
  S.add(S.rc.line(cx, cy - 12, cx, cy + 12, { stroke: C.ink, strokeWidth: 1, roughness: 0.4 }));
  S.add(S.rc.line(cx - 6, cy + 12, cx + 6, cy + 12, { stroke: C.ink, strokeWidth: 1, roughness: 0.4 }));
  S.add(S.rc.line(cx - 18, cy - 10, cx + 18, cy - 10, { stroke: C.ink, strokeWidth: 1, roughness: 0.4 }));
  for (const [s, k] of [[-1, 'dark'], [1, 'light']]) {
    const px = cx + s * 16;
    S.add(el('path', { d: `M${px},${cy - 10} L${px - 6},${cy - 1} M${px},${cy - 10} L${px + 6},${cy - 1}`, stroke: C.muted, 'stroke-width': 0.6 }));
    S.add(el('path', { d: `M${px - 8},${cy - 1} Q${px},${cy + 5} ${px + 8},${cy - 1} Z`, fill: C.white, stroke: C.ink, 'stroke-width': 0.8 }));
    classes(S, px - 6.5, cy - 8, ['tree', 'grass'], 5);
    dot(S, px, cy + 6.5, k);
  }
}
// a score box: F1 on a panel
function scoreBox(S, x, y) {
  S.add(S.rc.rectangle(x - 22, y - 13, 44, 26, { fill: C.panel, fillStyle: 'solid', stroke: C.ink, strokeWidth: 1 }));
  text(S, x, y + 0.5, 'F1', { size: 11, weight: 600, color: C.accent, anchor: 'middle' });
}
