// "Studies" view: global sensitivity analysis (LHS-PRCC) and the virtual anti-PD-1 trial.
// Reads window.ABM_STUDIES (written by studies/analyze.py). Plain SVG, styled to match the dashboard.
(() => {
  const S = window.ABM_STUDIES;
  const root = document.getElementById("studies");
  if (!S || !root) return;
  const NS = "http://www.w3.org/2000/svg";
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const txt = (parent, x, y, s, attrs = {}) => { const t = el("text", { x, y, fill: css("--text-muted"), "font-size": 11, ...attrs }, parent); t.textContent = s; return t; };
  const pct = v => (100 * v).toFixed(0) + "%";
  const fmtP = p => p < 1e-4 ? "<0.0001" : p.toPrecision(2);

  // shared tooltip
  const tip = document.createElement("div");
  tip.className = "tip";
  document.body.appendChild(tip);
  tip.style.position = "fixed";
  const showTip = (ev, html) => { tip.innerHTML = html; tip.style.opacity = 1; tip.style.left = (ev.clientX + 14) + "px"; tip.style.top = (ev.clientY + 12) + "px"; };
  const hideTip = () => { tip.style.opacity = 0; };

  // diverging scale for PRCC: blue (negative) - neutral - orange (positive)
  const NEG = [57, 135, 229], POS = [217, 89, 38], MID = [38, 44, 60];
  const div = r => {
    const a = Math.min(1, Math.abs(r) / 0.8), e = r < 0 ? NEG : POS;
    return `rgb(${e.map((c, i) => Math.round(MID[i] + (c - MID[i]) * a)).join(",")})`;
  };
  const RESP = { CR: "#0ca30c", PR: "#7fd67f", SD: "#c98500", PD: "#e66767" };
  const RESP_LBL = { CR: "Complete response", PR: "Partial response", SD: "Stable disease", PD: "Progressive disease" };

  function card(title, sub, cls = "") {
    const c = document.createElement("div");
    c.className = "card chart " + cls;
    c.innerHTML = `<h3>${title}</h3>${sub ? `<div class="csub">${sub}</div>` : ""}`;
    return c;
  }

  // ---------- Sensitivity ----------
  function sensitivity(L, host) {
    const P = L.params, n = P.length;
    const dummyIdx = P.findIndex(p => p.key === "dummy");
    const sig = (o, d, i) => {
      const v = L.prcc[o][d][i], dm = Math.abs(L.prcc[o][d][dummyIdx].r);
      return v.p < 0.01 && Math.abs(v.r) > dm && i !== dummyIdx;
    };
    const order = [...P.keys()].sort((a, b) => Math.abs(L.prcc.tumor["40"][b].r) - Math.abs(L.prcc.tumor["40"][a].r));
    const outs = Object.keys(L.outputs), days = L.days.map(String);

    // heatmap
    const c1 = card("Which parameters drive each outcome (PRCC)",
      `Partial rank correlation over ${L.n} untreated runs (Latin hypercube, 1 seed each). Orange = higher parameter raises the output, blue = lowers it. Faded cells are not significant (p ≥ 0.01, or no stronger than the dummy parameter).`);
    c1.classList.add("wide2");
    const lw = 190, cw = 34, ch = 22, gap = 12, top = 44;
    const W = lw + outs.length * (days.length * cw + gap), H = top + n * ch + 8;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "plot", style: `cursor:default;max-width:${Math.round(W * 1.15)}px` }, c1);
    outs.forEach((o, oi) => {
      const x0 = lw + oi * (days.length * cw + gap);
      txt(svg, x0 + days.length * cw / 2, 12, L.outputs[o].replace(/ \(.*\)/, ""), { "text-anchor": "middle", fill: css("--text-secondary"), "font-size": 11.5, "font-weight": 600 });
      days.forEach((d, di) => txt(svg, x0 + di * cw + cw / 2, 32, `d${d}`, { "text-anchor": "middle", "font-family": css("--mono"), "font-size": 10 }));
    });
    order.forEach((pi, row) => {
      const y = top + row * ch;
      txt(svg, lw - 10, y + ch / 2 + 4, P[pi].label, { "text-anchor": "end", fill: pi === dummyIdx ? css("--text-muted") : css("--text-secondary"), "font-size": 11.5 });
      outs.forEach((o, oi) => {
        const x0 = lw + oi * (days.length * cw + gap);
        days.forEach((d, di) => {
          const v = L.prcc[o][d][pi], s = sig(o, d, pi);
          const r = el("rect", { x: x0 + di * cw + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 3, fill: div(v.r), opacity: s ? 1 : 0.28 }, svg);
          if (s && Math.abs(v.r) >= 0.3) txt(svg, x0 + di * cw + cw / 2, y + ch / 2 + 4, v.r.toFixed(2).replace("0.", "."),
            { "text-anchor": "middle", fill: "#fff", "font-size": 9.5, "font-family": css("--mono"), "pointer-events": "none" });
          r.addEventListener("mousemove", ev => showTip(ev, `<b>${P[pi].label}</b><br><span class="m">${L.outputs[o]}, day ${d}</span><br>PRCC ${v.r >= 0 ? "+" : ""}${v.r.toFixed(3)} · p ${fmtP(v.p)}${s ? "" : ' <span class="m">(n.s.)</span>'}`));
          r.addEventListener("mouseleave", hideTip);
        });
      });
    });
    // colour key
    const key = document.createElement("div");
    key.className = "lg";
    key.innerHTML = `<span><i style="width:60px;height:8px;border-radius:2px;background:linear-gradient(90deg,rgb(${NEG}),rgb(${MID}),rgb(${POS}))"></i>PRCC −0.8 … 0 … +0.8</span><span>Values shown where |PRCC| ≥ 0.3 and significant</span>`;
    c1.appendChild(key);
    host.appendChild(c1);

    // PRCC over time (tumor burden), top 4 + dummy
    const T = L.tumor_time;
    const top4 = order.filter(i => i !== dummyIdx).slice(0, 4);
    const SER = ["#3987e5", "#d95926", "#199e70", "#d9d6cc"], DASH = ["", "6 4", "2 3", "8 3 2 3"];
    const c2 = card("How the drivers of tumor burden change over time",
      "PRCC of each parameter with log tumor burden, day 8 to 40. Top four parameters at day 40, plus the dummy (null reference).");
    const lg = document.createElement("div");
    lg.className = "lg";
    lg.innerHTML = top4.map((pi, k) => `<span><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="${SER[k]}" stroke-width="2" stroke-dasharray="${DASH[k]}"/></svg>${P[pi].label}</span>`).join("") +
      `<span><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="${css("--text-muted")}" stroke-width="1.5" stroke-dasharray="2 2"/></svg>Dummy</span>`;
    c2.appendChild(lg);
    const w = 560, h = 230, ml = 40, mr = 150, mt = 10, mb = 24;
    const s2 = el("svg", { viewBox: `0 0 ${w} ${h}`, class: "plot" }, c2);
    const X = d => ml + (d - 8) / 32 * (w - ml - mr), Y = r => mt + (1 - (r + 1) / 2) * (h - mt - mb);
    [-1, -0.5, 0, 0.5, 1].forEach(v => {
      el("line", { x1: ml, x2: w - mr, y1: Y(v), y2: Y(v), stroke: v === 0 ? "#33405e" : css("--grid") }, s2);
      txt(s2, ml - 6, Y(v) + 4, v.toFixed(1), { "text-anchor": "end", "font-family": css("--mono"), "font-size": 10 });
    });
    [10, 20, 30, 40].forEach(d => txt(s2, X(d), h - 6, d === 40 ? "40 d" : d, { "text-anchor": "middle", "font-family": css("--mono"), "font-size": 10 }));
    const ends = [];
    [...top4, dummyIdx].forEach((pi, k) => {
      const pts = T.days.map((d, j) => [X(d), Y(T.r[j][pi])]);
      const isD = pi === dummyIdx;
      el("path", { d: "M" + pts.map(p => p.join(",")).join("L"), fill: "none", stroke: isD ? css("--text-muted") : SER[k],
        "stroke-width": isD ? 1.5 : 2, "stroke-dasharray": isD ? "2 2" : DASH[k], "stroke-linejoin": "round" }, s2);
      if (!isD) ends.push({ y: pts[pts.length - 1][1], label: P[pi].label, r: T.r[T.r.length - 1][pi] });
    });
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
    ends.forEach(e => txt(s2, w - mr + 6, e.y + 4, `${e.label.length > 23 ? e.label.slice(0, 22) + "…" : e.label}`, { fill: css("--text-secondary"), "font-size": 10.5 }));
    host.appendChild(c2);

    // outcome map in the top two parameters
    const [px, py] = order.filter(i => i !== dummyIdx).slice(0, 2);
    // shade by rank of day-40 tumor size (values bunch near the top, so a linear or log scale looks flat)
    const sorted = L.points.map(pt => pt.final).sort((a, b) => a - b);
    const rank = v => { let lo = 0, hi = sorted.length; while (lo < hi) { const m = (lo + hi) >> 1; sorted[m] < v ? lo = m + 1 : hi = m; } return lo / (sorted.length - 1); };
    const SEQ0 = [92, 52, 30], SEQ1 = [255, 196, 128];  // one hue, dim to bright on the dark surface
    const seqT = t => `rgb(${SEQ0.map((a, i) => Math.round(a + t * (SEQ1[i] - a))).join(",")})`;
    const q = f => sorted[Math.round(f * (sorted.length - 1))];
    const c3 = card("Tumor burden at day 40 by the two strongest parameters",
      `Each dot is one untreated run, colored by live tumor cells at day 40. Outcomes: ${Object.entries(L.outcomes).map(([k, v]) => `${k} ${v}`).join(", ")}.`);
    const lg3 = document.createElement("div");
    lg3.className = "lg";
    lg3.innerHTML = `<span>smallest ${q(0).toLocaleString()}</span><i style="display:inline-block;width:120px;height:8px;border-radius:4px;background:linear-gradient(90deg,${seqT(0)},${seqT(1)})"></i><span>largest ${q(1).toLocaleString()} cells · median ${q(0.5).toLocaleString()} (shaded by rank)</span>`;
    c3.appendChild(lg3);
    const s3 = el("svg", { viewBox: `0 0 ${w} ${h + 16}`, class: "plot", style: "cursor:default" }, c3);
    const kx = P[px], ky = P[py];
    const sc = (p, v) => p.log ? (Math.log(v) - Math.log(p.lo)) / (Math.log(p.hi) - Math.log(p.lo)) : (v - p.lo) / (p.hi - p.lo);
    const X3 = v => ml + 10 + sc(kx, v) * (w - ml - 40), Y3 = v => mt + (1 - sc(ky, v)) * (h - mt - mb - 4);
    el("rect", { x: ml, y: mt - 4, width: w - ml - 20, height: h - mt - mb + 4, fill: "none", stroke: css("--grid") }, s3);
    txt(s3, (w + ml) / 2, h + 10, kx.label + (kx.log ? " (log scale)" : ""), { "text-anchor": "middle", fill: css("--text-secondary") });
    txt(s3, 12, (h - mb) / 2, ky.label, { transform: `rotate(-90 12 ${(h - mb) / 2})`, "text-anchor": "middle", fill: css("--text-secondary") });
    [[kx.lo, X3(kx.lo)], [kx.hi, X3(kx.hi)]].forEach(([v, x]) => txt(s3, x, h - 6, +v.toPrecision(2), { "text-anchor": "middle", "font-family": css("--mono"), "font-size": 10 }));
    [[ky.lo, Y3(ky.lo)], [ky.hi, Y3(ky.hi)]].forEach(([v, y]) => txt(s3, ml - 4, y + 4, +v.toPrecision(2), { "text-anchor": "end", "font-family": css("--mono"), "font-size": 10 }));
    L.points.forEach(pt => {
      const c = el("circle", { cx: X3(pt.x[kx.key]), cy: Y3(pt.x[ky.key]), r: 4, fill: seqT(rank(pt.final)), stroke: css("--surface-1"), "stroke-width": 1.5, opacity: 0.9 }, s3);
      c.addEventListener("mousemove", ev => showTip(ev, `<b>${pt.outcome}</b> · final ${pt.final.toLocaleString()} cells<br>${kx.label}: ${(+pt.x[kx.key]).toPrecision(3)}<br>${ky.label}: ${(+pt.x[ky.key]).toPrecision(3)}`));
      c.addEventListener("mouseleave", hideTip);
    });
    host.appendChild(c3);
  }

  // ---------- Virtual trial ----------
  function trial(C, host) {
    const ev = C.patients.filter(p => p.evaluable);
    const rx = C.response.rx, ctl = C.response.ctl;
    const tiles = document.createElement("div");
    tiles.className = "tiles wide2";
    const tile = (k, v, s) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div>${s ? `<div class="ts">${s}</div>` : ""}</div>`;
    tiles.innerHTML = tile("Patients", C.n, `${C.n_evaluable} evaluable · ${C.n_cleared_before_rx} cleared before day ${C.treat_day}`) +
      tile("Response rate, anti-PD-1", pct(rx.ORR), `CR ${rx.CR} · PR ${rx.PR} · SD ${rx.SD} · PD ${rx.PD}`) +
      tile("Response rate, untreated", pct(ctl.ORR), `CR ${ctl.CR} · PR ${ctl.PR} · SD ${ctl.SD} · PD ${ctl.PD}`) +
      tile("Progression, log-rank", "p " + fmtP(C.km.logrank_p), `events: treated ${C.km.events.rx}, untreated ${C.km.events.ctl}`);
    host.appendChild(tiles);

    // waterfall
    const c1 = card("Waterfall: change in tumor size with anti-PD-1",
      `Each bar is one patient: change in equivalent diameter (√ live cells) from day ${C.treat_day} to day 40. RECIST-like cut-offs: −30% partial response, +20% progression.`);
    c1.classList.add("wide2");
    const lg = document.createElement("div");
    lg.className = "lg";
    lg.innerHTML = Object.keys(RESP).map(k => `<span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${RESP[k]}"></i>${RESP_LBL[k]} (${rx[k]})</span>`).join("");
    c1.appendChild(lg);
    const w = 1100, h = 220, ml = 44, mt = 10, mb = 10;
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, class: "plot", style: "cursor:default" }, c1);
    const data = [...ev].sort((a, b) => b.dchange_rx - a.dchange_rx);
    const cap = 150, Y = v => mt + (cap - Math.max(-100, Math.min(cap, v))) / (cap + 100) * (h - mt - mb);
    [-100, -30, 0, 20, 100].forEach(v => {
      el("line", { x1: ml, x2: w, y1: Y(v), y2: Y(v), stroke: v === 0 ? "#33405e" : css("--grid"), "stroke-dasharray": (v === -30 || v === 20) ? "3 3" : "" }, svg);
      txt(svg, ml - 6, Y(v) + 4, (v > 0 ? "+" : "") + v + "%", { "text-anchor": "end", "font-family": css("--mono"), "font-size": 10 });
    });
    const bw = (w - ml) / data.length;
    data.forEach((p, i) => {
      const v = p.dchange_rx, y0 = Y(0), y1 = Y(v);
      const r = el("rect", { x: ml + i * bw + 0.5, y: Math.min(y0, y1), width: Math.max(1, bw - 1.5), height: Math.max(1, Math.abs(y1 - y0)), fill: RESP[p.resp_rx], rx: Math.min(2, bw / 3) }, svg);
      r.addEventListener("mousemove", e => showTip(e, `<b>Patient ${p.id}</b> · ${RESP_LBL[p.resp_rx]}<br>size change ${v > 0 ? "+" : ""}${v}%${v > cap ? " (clipped)" : ""}<br><span class="m">untreated: ${p.dchange_ctl > 0 ? "+" : ""}${p.dchange_ctl}% (${p.resp_ctl})</span><br><span class="m">inflammation ${p.inflammation.toFixed(2)} · T density ${p.bio.t_density}</span>`));
      r.addEventListener("mouseleave", hideTip);
    });
    host.appendChild(c1);

    // KM
    const c2 = card("Time to progression", `Fraction of patients progression-free (Kaplan–Meier), from the start of treatment (day ${C.treat_day}). Progression = diameter 20% above its smallest value. Log-rank χ² ${C.km.logrank_chi2}, p ${fmtP(C.km.logrank_p)}.`);
    const lg2 = document.createElement("div");
    lg2.className = "lg";
    lg2.innerHTML = `<span><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="#3987e5" stroke-width="2"/></svg>Anti-PD-1</span><span><svg width="22" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="#d95926" stroke-width="2" stroke-dasharray="6 4"/></svg>Untreated</span>`;
    c2.appendChild(lg2);
    const w2 = 560, h2 = 230, l2 = 40, r2 = 90, t2 = 10, b2 = 24;
    const s2 = el("svg", { viewBox: `0 0 ${w2} ${h2}`, class: "plot", style: "cursor:default" }, c2);
    const X = t => l2 + t / C.km.horizon * (w2 - l2 - r2), Y2 = s => t2 + (1 - s) * (h2 - t2 - b2);
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      el("line", { x1: l2, x2: w2 - r2, y1: Y2(v), y2: Y2(v), stroke: css("--grid") }, s2);
      txt(s2, l2 - 6, Y2(v) + 4, pct(v), { "text-anchor": "end", "font-family": css("--mono"), "font-size": 10 });
    });
    for (let d = 0; d <= C.km.horizon; d += 5) txt(s2, X(d), h2 - 6, d === 25 ? "25 d" : d, { "text-anchor": "middle", "font-family": css("--mono"), "font-size": 10 });
    const step = pts => "M" + pts.map((p, i) => i ? `H${X(p[0])}V${Y2(p[1])}` : `${X(p[0])},${Y2(p[1])}`).join("");
    [["rx", "#3987e5", "", "Anti-PD-1"], ["ctl", "#d95926", "6 4", "Untreated"]].forEach(([k, col, dash, lbl]) => {
      const pts = C.km[k];
      el("path", { d: step(pts), fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": dash }, s2);
      const last = pts[pts.length - 1];
      txt(s2, w2 - r2 + 6, Y2(last[1]) + 4, `${lbl} ${pct(last[1])}`, { fill: css("--text-secondary"), "font-size": 10.5 });
    });
    host.appendChild(c2);

    // response by inflammation tertile
    const c3 = card("Response by tumor inflammation", "Patients split into thirds by the latent inflammation score (antigenicity, chemokine, low suppression, earlier priming).");
    const lg3 = document.createElement("div");
    lg3.className = "lg";
    lg3.innerHTML = Object.keys(RESP).map(k => `<span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${RESP[k]}"></i>${k}</span>`).join("");
    c3.appendChild(lg3);
    const s3 = el("svg", { viewBox: `0 0 560 170`, class: "plot", style: "cursor:default" }, c3);
    const bl = 100, bwid = 560 - bl - 70;
    C.by_inflammation.forEach((g, i) => {
      const y = 14 + i * 50;
      txt(s3, bl - 10, y + 15, g.label, { "text-anchor": "end", fill: css("--text-secondary"), "font-size": 12 });
      txt(s3, bl - 10, y + 29, `n=${g.n}`, { "text-anchor": "end", "font-size": 10, "font-family": css("--mono") });
      let x = bl;
      Object.keys(RESP).forEach(k => {
        const wv = g.n ? g[k] / g.n * bwid : 0;
        if (wv > 0) {
          const r = el("rect", { x: x + 1, y, width: Math.max(1, wv - 2), height: 30, fill: RESP[k], rx: 3 }, s3);
          r.addEventListener("mousemove", e => showTip(e, `<b>${g.label}</b> · ${RESP_LBL[k]}<br>${g[k]} of ${g.n} (${pct(g[k] / g.n)})`));
          r.addEventListener("mouseleave", hideTip);
          if (wv > 26) txt(s3, x + wv / 2, y + 19, g[k], { "text-anchor": "middle", fill: "#05070d", "font-size": 11, "font-weight": 700, "pointer-events": "none" });
        }
        x += wv;
      });
      const orr = g.n ? (g.CR + g.PR) / g.n : 0;
      txt(s3, bl + bwid + 8, y + 15, `ORR ${pct(orr)}`, { fill: css("--text-primary"), "font-size": 11, "font-family": css("--mono") });
      txt(s3, bl + bwid + 8, y + 29, `untr. ${pct(g.ctl_ORR)}`, { "font-size": 10, "font-family": css("--mono") });
    });
    host.appendChild(c3);

    // biomarker AUC
    const c4 = card("Which day-14 features predict response?", "Area under the ROC curve for separating responders (CR + PR) from non-responders, measured just before treatment. 0.5 = no information; below 0.5 means high values predict non-response. Bars are 95% bootstrap intervals.");
    const B = C.biomarkers.filter(b => b.auc != null);
    const s4 = el("svg", { viewBox: `0 0 560 ${24 + B.length * 26}`, class: "plot", style: "cursor:default" }, c4);
    const al = 250, aw = 560 - al - 50, AX = a => al + a * aw;
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      el("line", { x1: AX(v), x2: AX(v), y1: 4, y2: 10 + B.length * 26, stroke: v === 0.5 ? "#33405e" : css("--grid"), "stroke-dasharray": v === 0.5 ? "3 3" : "" }, s4);
      txt(s4, AX(v), 22 + B.length * 26, v.toFixed(2), { "text-anchor": "middle", "font-family": css("--mono"), "font-size": 10 });
    });
    B.forEach((b, i) => {
      const y = 16 + i * 26;
      txt(s4, al - 10, y + 4, b.label, { "text-anchor": "end", fill: css("--text-secondary"), "font-size": 11.5 });
      if (b.ci) el("line", { x1: AX(b.ci[0]), x2: AX(b.ci[1]), y1: y, y2: y, stroke: "#5d6b8a", "stroke-width": 2, "stroke-linecap": "round" }, s4);
      const c = el("circle", { cx: AX(b.auc), cy: y, r: 5, fill: "#3fd9e6", stroke: css("--surface-1"), "stroke-width": 2 }, s4);
      txt(s4, AX(1) + 8, y + 4, b.auc.toFixed(2), { fill: css("--text-primary"), "font-family": css("--mono"), "font-size": 11 });
      c.addEventListener("mousemove", e => showTip(e, `<b>${b.label}</b><br>AUC ${b.auc.toFixed(3)}${b.ci ? ` (95% CI ${b.ci[0]}–${b.ci[1]})` : ""}<br><span class="m">median: responders ${(+b.median_resp).toPrecision(3)}, non-responders ${(+b.median_non).toPrecision(3)}</span>`));
      c.addEventListener("mouseleave", hideTip);
    });
    host.appendChild(c4);
  }

  root.innerHTML = "";
  if (S.lhs) {
    const h = document.createElement("h2"); h.className = "sec"; h.textContent = "Global sensitivity analysis";
    root.appendChild(h);
    const g = document.createElement("div"); g.className = "sgrid"; root.appendChild(g);
    sensitivity(S.lhs, g);
  }
  if (S.cohort) {
    const h = document.createElement("h2"); h.className = "sec"; h.textContent = `Virtual anti-PD-1 trial (treatment from day ${S.cohort.treat_day})`;
    root.appendChild(h);
    const g = document.createElement("div"); g.className = "sgrid"; root.appendChild(g);
    trial(S.cohort, g);
  }
})();
