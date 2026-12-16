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

const DESIGNS = {
  // A. One row: groups, shared cells, same class mix, weighted F1.
  A_row() { return groupsLight(); },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'A_row';
