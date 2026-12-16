// In-browser Hodgkin-Huxley demo. Same squid-axon equations and RK4 step as
// src/models/hodgkin_huxley.py and src/simulation/runner.py: voltages in mV,
// time in ms, current in uA/cm^2, conductance in mS/cm^2.
(function () {
  const DURATION = 400;
  const DT = 0.02;
  const GNA = 120;
  const GK = 36;
  const GL = 0.3;
  const ENA = 50;
  const EK = -77;
  const EL = -54.387;

  function vtrap(x, y) {
    if (Math.abs(x / y) < 1e-7) return y * (1 + x / (2 * y));
    return x / (1 - Math.exp(-x / y));
  }

  function rates(V) {
    return {
      am: 0.1 * vtrap(V + 40, 10),
      bm: 4 * Math.exp(-(V + 65) / 18),
      ah: 0.07 * Math.exp(-(V + 65) / 20),
      bh: 1 / (1 + Math.exp(-(V + 35) / 10)),
      an: 0.01 * vtrap(V + 55, 10),
      bn: 0.125 * Math.exp(-(V + 65) / 80),
    };
  }

  function currentAt(time, amp) {
    if (time >= 5 && time <= 200) return amp;
    if (time >= 250 && time <= 350) return -amp;
    return 0;
  }

  function deriv(V, M, H, Nn, I) {
    const r = rates(V);
    const iNa = GNA * M * M * M * H * (V - ENA);
    const iK = GK * Nn * Nn * Nn * Nn * (V - EK);
    const iL = GL * (V - EL);
    return {
      dV: I - (iNa + iK + iL),
      dM: r.am * (1 - M) - r.bm * M,
      dH: r.ah * (1 - H) - r.bh * H,
      dN: r.an * (1 - Nn) - r.bn * Nn,
      ionic: iNa + iK + iL,
      gna: GNA * M * M * M * H,
      gk: GK * Nn * Nn * Nn * Nn,
    };
  }

  function clamp01(x) {
    return x < 0 ? 0 : x > 1 ? 1 : x;
  }

  function simulate(amp) {
    const steps = Math.round(DURATION / DT);
    const N = steps + 1;
    const t = new Float64Array(N);
    const v = new Float64Array(N);
    const inj = new Float64Array(N);
    const ionic = new Float64Array(N);
    const gna = new Float64Array(N);
    const gk = new Float64Array(N);
    const m3h = new Float64Array(N);
    const h = new Float64Array(N);
    const n = new Float64Array(N);

    const r0 = rates(-65);
    let V = -65;
    let M = r0.am / (r0.am + r0.bm);
    let H = r0.ah / (r0.ah + r0.bh);
    let Nn = r0.an / (r0.an + r0.bn);
    let spikes = 0;
    let prev = V;
    let vMin = V;
    let vMax = V;
    let iMin = 0;
    let iMax = 0;
    let gMax = 1;

    for (let i = 0; i < N; i++) {
      const time = i * DT;
      const I = currentAt(time, amp);
      const s = deriv(V, M, H, Nn, I);
      t[i] = time;
      v[i] = V;
      inj[i] = I;
      ionic[i] = s.ionic;
      gna[i] = s.gna;
      gk[i] = s.gk;
      m3h[i] = M * M * M * H;
      h[i] = H;
      n[i] = Nn;
      if (i > 0 && prev < 0 && V >= 0) spikes += 1;
      if (V < vMin) vMin = V;
      if (V > vMax) vMax = V;
      if (s.ionic < iMin) iMin = s.ionic;
      if (s.ionic > iMax) iMax = s.ionic;
      if (s.gna > gMax) gMax = s.gna;
      if (s.gk > gMax) gMax = s.gk;
      prev = V;
      if (i === steps) break;

      const half = 0.5 * DT;
      const k1 = s;
      const a2 = deriv(V + half * k1.dV, M + half * k1.dM, H + half * k1.dH, Nn + half * k1.dN, I);
      const a3 = deriv(V + half * a2.dV, M + half * a2.dM, H + half * a2.dH, Nn + half * a2.dN, I);
      const a4 = deriv(V + DT * a3.dV, M + DT * a3.dM, H + DT * a3.dH, Nn + DT * a3.dN, I);
      V += (DT / 6) * (k1.dV + 2 * a2.dV + 2 * a3.dV + a4.dV);
      M = clamp01(M + (DT / 6) * (k1.dM + 2 * a2.dM + 2 * a3.dM + a4.dM));
      H = clamp01(H + (DT / 6) * (k1.dH + 2 * a2.dH + 2 * a3.dH + a4.dH));
      Nn = clamp01(Nn + (DT / 6) * (k1.dN + 2 * a2.dN + 2 * a3.dN + a4.dN));
      if (!Number.isFinite(V)) break;
    }

    return { t, v, inj, ionic, gna, gk, m3h, h, n, spikes, vMin, vMax, iMin, iMax, gMax, amp };
  }

  if (typeof document === "undefined") {
    globalThis.hhSimulate = simulate;
    return;
  }

  const figure = document.querySelector(".hero-figure");
  const demo = document.getElementById("live-demo");
  const canvas = document.getElementById("hh-canvas");
  const slider = document.getElementById("demo-amp");
  const ampOut = document.getElementById("demo-amp-out");
  const playBtn = document.getElementById("demo-play");
  const status = document.getElementById("demo-status");
  if (!figure || !demo || !canvas || !slider || !canvas.getContext) {
    if (figure) figure.classList.add("is-fallback");
    return;
  }

  const ctx = canvas.getContext("2d");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let trace = simulate(Number(slider.value));
  let shownUntil = reduced ? DURATION : 0;
  let playing = !reduced;
  let lastFrame = 0;
  const DRAW_MS = 2800;

  function pad(min, max, frac) {
    const span = Math.max(max - min, 1e-6);
    return { min: min - span * frac, max: max + span * frac };
  }

  function yMap(plot, value, range) {
    const u = (value - range.min) / (range.max - range.min);
    return plot.b - u * (plot.b - plot.t);
  }

  function xMap(plot, time) {
    return plot.l + (time / DURATION) * (plot.r - plot.l);
  }

  function resize() {
    const cssW = canvas.clientWidth;
    const cssH = canvas.clientHeight;
    if (!cssW || !cssH) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return true;
  }

  function strokeSeries(plot, ys, range, color, width, dash) {
    const until = shownUntil;
    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.l, plot.t, plot.r - plot.l, plot.b - plot.t);
    ctx.clip();
    ctx.beginPath();
    let started = false;
    const n = trace.t.length;
    for (let i = 0; i < n; i++) {
      if (trace.t[i] > until) break;
      const x = xMap(plot, trace.t[i]);
      const y = yMap(plot, ys[i], range);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash || []);
    ctx.stroke();
    ctx.restore();
  }

  function hLine(plot, value, range, color, dash) {
    const y = yMap(plot, value, range);
    if (y < plot.t || y > plot.b) return y;
    ctx.save();
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.setLineDash(dash);
    ctx.moveTo(plot.l, y);
    ctx.lineTo(plot.r, y);
    ctx.stroke();
    ctx.restore();
    return y;
  }

  function label(text, x, y, opt) {
    ctx.save();
    ctx.fillStyle = opt.color || "#334155";
    ctx.font = opt.font || "500 11px 'IBM Plex Sans', sans-serif";
    ctx.textAlign = opt.align || "left";
    ctx.textBaseline = opt.baseline || "middle";
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function drawPanel(area, spec) {
    const plot = {
      l: area.x + 48,
      r: area.x + area.w - (spec.legend ? 118 : 10),
      t: area.y + 18,
      b: area.y + area.h - (spec.timeAxis ? 16 : 6),
    };
    ctx.strokeStyle = "#e5e9f0";
    ctx.lineWidth = 1;
    ctx.strokeRect(plot.l + 0.5, plot.t + 0.5, plot.r - plot.l, plot.b - plot.t);

    label(spec.title, (plot.l + plot.r) / 2, area.y + 9, {
      align: "center",
      baseline: "middle",
      font: "600 12px 'IBM Plex Sans', sans-serif",
      color: "#0f172a",
    });

    const ticks = 3;
    ctx.font = "10px 'IBM Plex Mono', ui-monospace, monospace";
    for (let i = 0; i < ticks; i++) {
      const u = i / (ticks - 1);
      const value = spec.range.max - u * (spec.range.max - spec.range.min);
      const y = plot.t + u * (plot.b - plot.t);
      ctx.strokeStyle = "#f1f5f9";
      ctx.beginPath();
      ctx.moveTo(plot.l, y);
      ctx.lineTo(plot.r, y);
      ctx.stroke();
      label(spec.format(value), plot.l - 6, y, {
        align: "right",
        font: "10px 'IBM Plex Mono', ui-monospace, monospace",
        color: "#64748b",
      });
    }

    if (spec.marks) {
      for (const mark of spec.marks) {
        const y = hLine(plot, mark.value, spec.range, "#94a3b8", [3, 3]);
        label(mark.text, plot.r - 4, Math.min(plot.b - 8, Math.max(plot.t + 8, y - 7)), {
          align: "right",
          font: "10px 'IBM Plex Sans', sans-serif",
          color: "#64748b",
        });
      }
    }

    for (const series of spec.series) {
      strokeSeries(plot, series.data, spec.range, series.color, series.width || 1.4, series.dash);
    }

    if (spec.legend) {
      let ly = plot.t + 4;
      for (const item of spec.legend) {
        ctx.fillStyle = item.color;
        ctx.fillRect(plot.r + 10, ly, 14, 2.5);
        label(item.text, plot.r + 28, ly + 1, {
          font: "10px 'IBM Plex Sans', sans-serif",
          color: "#334155",
        });
        ly += 14;
      }
    }

    if (spec.timeAxis) {
      for (const tick of [0, 100, 200, 300, 400]) {
        label(String(tick), xMap(plot, tick), plot.b + 10, {
          align: "center",
          baseline: "top",
          font: "10px 'IBM Plex Mono', ui-monospace, monospace",
          color: "#64748b",
        });
      }
    }

    if (playing && shownUntil > 0 && shownUntil < DURATION) {
      const x = xMap(plot, shownUntil);
      ctx.save();
      ctx.strokeStyle = "#1d4ed8";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, plot.t);
      ctx.lineTo(x, plot.b);
      ctx.stroke();
      ctx.restore();
    }
  }

  function fmt(value) {
    const abs = Math.abs(value);
    if (abs >= 100) return value.toFixed(0);
    if (abs >= 10) return value.toFixed(0);
    return value.toFixed(1);
  }

  function draw() {
    if (!resize()) return;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);

    const vRange = pad(Math.min(trace.vMin, EK), Math.max(trace.vMax, ENA), 0.08);
    const iInj = pad(Math.min(-trace.amp, -1), Math.max(trace.amp, 1), 0.18);
    const iIon = pad(Math.min(trace.iMin, -1), Math.max(trace.iMax, 1), 0.1);
    const gRange = { min: 0, max: Math.max(40, trace.gMax * 1.08) };

    const gap = 4;
    const count = 5;
    const panelH = (h - 6 - gap * (count - 1)) / count;
    if (!draw.gkMax || draw.gkMax.length !== trace.gk.length) {
      draw.gkMax = new Float64Array(trace.gk.length);
      draw.gkMax.fill(GK);
    }
    const specs = [
      {
        title: "Voltage",
        range: vRange,
        format: (n) => n.toFixed(0),
        marks: [
          { value: ENA, text: "E Na" },
          { value: EK, text: "E K" },
        ],
        series: [{ data: trace.v, color: "#0f172a", width: 1.5 }],
      },
      {
        title: "Injected current",
        range: iInj,
        format: fmt,
        series: [{ data: trace.inj, color: "#0f172a", width: 1.5 }],
      },
      {
        title: "Net ionic current",
        range: iIon,
        format: fmt,
        series: [{ data: trace.ionic, color: "#0f172a", width: 1.35 }],
      },
      {
        title: "Sodium and potassium conductances",
        range: gRange,
        format: fmt,
        legend: [
          { color: "#dc2626", text: "g Na" },
          { color: "#2563eb", text: "g K" },
          { color: "#94a3b8", text: "g K max" },
        ],
        series: [
          { data: trace.gna, color: "#dc2626", width: 1.35 },
          { data: trace.gk, color: "#2563eb", width: 1.35 },
          { data: draw.gkMax, color: "#94a3b8", width: 1, dash: [4, 3] },
        ],
      },
      {
        title: "Ion channel state probability",
        range: { min: 0, max: 1 },
        format: (n) => n.toFixed(1),
        timeAxis: true,
        legend: [
          { color: "#dc2626", text: "Na open" },
          { color: "#16a34a", text: "Na inactivated" },
          { color: "#2563eb", text: "K open" },
        ],
        series: [
          { data: trace.m3h, color: "#dc2626", width: 1.35 },
          { data: trace.h, color: "#16a34a", width: 1.35 },
          { data: trace.n, color: "#2563eb", width: 1.35 },
        ],
      },
    ];

    for (let i = 0; i < count; i++) {
      drawPanel({ x: 0, y: 4 + i * (panelH + gap), w, h: panelH }, specs[i]);
    }
  }

  function setStatus() {
    const n = trace.spikes;
    const text = n === 0
      ? "Subthreshold — no action potentials"
      : n === 1
        ? "1 action potential"
        : n + " action potentials";
    status.textContent = text;
    canvas.setAttribute(
      "aria-label",
      "Live Hodgkin-Huxley simulation at " + Number(slider.value).toFixed(1) + " microamps per square centimeter. " + text + "."
    );
  }

  function setAmp(value) {
    const amp = Number(value);
    ampOut.textContent = amp.toFixed(1);
    trace = simulate(amp);
    draw.gkMax = null;
    setStatus();
    draw();
  }

  function frame(now) {
    if (!lastFrame) lastFrame = now;
    const dt = Math.min(50, now - lastFrame);
    lastFrame = now;
    if (playing && shownUntil < DURATION) {
      shownUntil = Math.min(DURATION, shownUntil + (DURATION / DRAW_MS) * dt);
      draw();
      if (shownUntil >= DURATION) {
        playing = false;
        playBtn.textContent = "Replay";
        playBtn.setAttribute("aria-pressed", "false");
      }
    }
    window.requestAnimationFrame(frame);
  }

  slider.addEventListener("input", () => setAmp(slider.value));
  playBtn.addEventListener("click", () => {
    if (playing) {
      playing = false;
      playBtn.textContent = "Play";
      playBtn.setAttribute("aria-pressed", "false");
      return;
    }
    if (shownUntil >= DURATION) shownUntil = 0;
    playing = true;
    playBtn.textContent = "Pause";
    playBtn.setAttribute("aria-pressed", "true");
    draw();
  });

  try {
    playBtn.textContent = playing ? "Pause" : "Replay";
    playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
    setAmp(slider.value);
    if (typeof fitStage === "function") fitStage();
    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(() => draw());
      observer.observe(canvas);
    }
    window.addEventListener("resize", draw);
    window.requestAnimationFrame(frame);
  } catch (err) {
    figure.classList.add("is-fallback");
    console.error(err);
  }
})();
