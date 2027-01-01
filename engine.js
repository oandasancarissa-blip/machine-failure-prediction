// Prediction engine: runs the exported Random Forest, exact tree SHAP, the guardrails and the CSV reader.
const Engine = {
  build(a) { return { ...a[0], trees: a.slice(1).map(([f, t, l, r, p, w]) => ({ f, t, l, r, p, w })) }; },
  inRange: (M, v, i) => Number.isFinite(v) && v >= M.low[i] && v <= M.high[i],
  predict(M, x) {
    let s = 0;
    for (const t of M.trees) { let n = 0; while (t.f[n] >= 0) n = Math.fround(x[t.f[n]]) <= t.t[n] ? t.l[n] : t.r[n]; s += t.p[n]; }
    return s / M.trees.length;
  },
  // Average prediction when only the sensors in bit mask S are known
  known(t, x, S, n = 0) {
    const f = t.f[n];
    if (f < 0) return t.p[n];
    const l = t.l[n], r = t.r[n];
    if (S >> f & 1) return this.known(t, x, S, Math.fround(x[f]) <= t.t[n] ? l : r);
    return (t.w[l] * this.known(t, x, S, l) + t.w[r] * this.known(t, x, S, r)) / (t.w[l] + t.w[r]);
  },
  shap(M, x) {
    const v = [], W = [1 / 5, 1 / 20, 1 / 30, 1 / 20, 1 / 5], bits = s => { let c = 0; for (; s; s &= s - 1) c++; return c; };
    for (let S = 0; S < 32; S++) v[S] = M.trees.reduce((a, t) => a + this.known(t, x, S), 0) / M.trees.length;
    return [0, 1, 2, 3, 4].map(i => { let s = 0; for (let S = 0; S < 32; S++) if (!(S >> i & 1)) s += W[bits(S)] * (v[S | 1 << i] - v[S]); return s; });
  },
  decide(M, x, tau) {
    if (!x.every((v, i) => this.inRange(M, v, i))) return { p: null, d: "Check sensor" };
    const p = this.predict(M, x);
    return { p, d: Math.abs(p - tau) <= 0.1 + 1e-9 ? "Engineer review" : p >= tau ? "Alarm" : "Normal" };
  },
  drift(M, X) { return [0, 1, 2, 3, 4].filter(i => Math.abs(X.reduce((a, x) => a + x[i], 0) / X.length - M.mean[i]) / M.std[i] > 0.5); },
  curve(val, a, b) {
    return Array.from({ length: 19 }, (_, k) => { const t = (k + 1) * 5 / 100; let fn = 0, fp = 0; for (const [p, y] of val) { if (y && p < t) fn++; if (!y && p >= t) fp++; } return { t, fn, fp, c: a * fn + b * fp }; });
  },
  parse(text) {
    const L = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter(l => l.trim()).map(l => l.split(/[,;\t]/).map(c => c.trim().replace(/^"|"$/g, "")));
    if (L.length < 2) throw Error("the file has no data rows.");
    const H = L[0].map(h => h.toLowerCase().replace(/_/g, " ")), at = (...w) => H.findIndex(h => w.some(k => h.includes(k)));
    const c = [at("air temp"), at("process temp"), at("speed"), at("torque"), at("wear")], miss = ["air temperature", "process temperature", "rotational speed", "torque", "tool wear"].filter((_, i) => c[i] < 0);
    if (miss.length) throw Error("missing column: " + miss.join(", ") + ".");
    const y = at("machine failure"), id = H.findIndex(h => ["udi", "machine", "id", "uid"].includes(h)), D = L.slice(1);
    return { x: D.map(r => c.map(i => r[i] ? Number(r[i]) : NaN)), y: y < 0 ? null : D.map(r => +r[y] === 1), id: D.map((r, i) => id < 0 ? i + 1 : r[id]) };
  }
};
if (typeof module !== "undefined") module.exports = Engine;
