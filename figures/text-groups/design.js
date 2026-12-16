// Fair comparison of two text groups (land use vs other, English vs translated): only H3 res-5 cells holding
// both groups, the same class mix by reweighting, then the LLM's weighted F1. Width 454 pt.
const W = 454;
const M = { width: 0.8, color: C.muted };

function groupsLight() {
  const H = 82, S = mkSvg(W, H), cy = 46, hy = 10;
  const g = 70, c = 196, b = 304, f = 400;
  head(S, g, hy, 'two groups of texts');
  dot(S, g - 34, cy - 14, 'dark'); text(S, g - 29, cy - 13.6, 'land use / English', { size: 6.5 });
  dot(S, g - 34, cy + 2, 'light'); text(S, g - 29, cy + 2.4, 'other / translated', { size: 6.5 });
  arrow(S, g + 46, cy - 6, c - 44, cy - 6, M);
  head(S, c, hy, 'keep res-5 cells holding both');
  groups(S, c - 12, cy - 6, 10.5);
  arrow(S, c + 30, cy - 6, b - 30, cy - 6, M);
  head(S, b, hy, 'same class mix');
  balance(S, b, cy - 6);
  text(S, b, cy + 22, 'by reweighting', { size: 6.3, color: C.muted, anchor: 'middle' });
  arrow(S, b + 30, cy - 6, f - 26, cy - 6, M);
  head(S, f, hy, 'weighted, LLM');
  scoreBox(S, f, cy - 6);
  text(S, f, cy + 22, 'vs majority class', { size: 6.3, color: C.muted, anchor: 'middle' });
  return S;
}

// B. The two pairs named: each pair is compared on its own.
function pairs() {
  const H = 82, S = mkSvg(W, H), cy = 46, hy = 10;
  const g = 62, c = 214, b = 318, f = 414;
  head(S, g, hy, 'two pairs, each compared on its own');
  const pair = (y, a, z) => {
    S.add(S.rc.rectangle(g - 58, y - 8, 116, 16, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.8, roughness: 0.6 }));
    dot(S, g - 50, y, 'dark'); text(S, g - 45, y + 0.4, a, { size: 6.5, weight: 500 });
    text(S, g + 6, y + 0.4, 'vs', { size: 6.3, color: C.muted, anchor: 'middle' });
    dot(S, g + 16, y, 'light'); text(S, g + 21, y + 0.4, z, { size: 6.5, weight: 500 });
  };
  pair(cy - 16, 'land use', 'other');
  pair(cy + 8, 'English', 'translated');
  text(S, g, cy + 28, 'translated: non-English text in English', { size: 6, color: C.muted, anchor: 'middle' });
  arrow(S, g + 62, cy - 4, c - 40, cy - 4, M);
  head(S, c, hy, 'res-5 cells holding both');
  groups(S, c - 12, cy - 4, 10.5);
  arrow(S, c + 30, cy - 4, b - 30, cy - 4, M);
  head(S, b, hy, 'same class mix');
  balance(S, b, cy - 4);
  text(S, b, cy + 24, 'by reweighting', { size: 6.3, color: C.muted, anchor: 'middle' });
  arrow(S, b + 30, cy - 4, f - 26, cy - 4, M);
  head(S, f, hy, 'LLM, per group');
  scoreBox(S, f, cy - 4);
  text(S, f, cy + 24, 'weighted, vs majority class', { size: 6.3, color: C.muted, anchor: 'middle' });
  return S;
}

const DESIGNS = {
  // A. One row: groups, shared cells, same class mix, weighted F1.
  A_row() { return groupsLight(); },

  // B. The two pairs named, each compared on its own.
  B_pairs() { return pairs(); },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'B_pairs';
