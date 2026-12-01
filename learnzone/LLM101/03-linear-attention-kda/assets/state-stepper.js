/* ==========================================================================
   state-stepper.js — watch a linear-attention memory matrix S change as
   (key, value) pairs are written, under different update rules.

   Usage:
     <link rel="stylesheet" href="../assets/state-stepper.css">
     <div id="ss"></div>
     <script src="../assets/state-stepper.js"></script>
     <script>
       StateStepper.mount(document.getElementById("ss"), {
         steps:  [{k:[1,0,0,0], v:[1,0,0,1]}, ...],   // writes, in order
         probes: [{name:"e1", k:[1,0,0,0]}],          // keys to read back
         modes:  ["linear","delta","gated","kda"],    // which buttons to show
         mode:   "linear",                            // initial mode
         beta: 1, alpha: 0.5,                         // beta; scalar gate
         alphaChannels: [0.5,1,1,1]                   // per-channel gate (KDA)
       });
     </script>

   Convention (Kimi Linear, Eq. 1): S is d_k x d_v, rows are key channels.
     linear : S <- S + k v^T
     delta  : S <- (I - beta k k^T) S + beta k v^T
     gated  : S <- (I - beta k k^T) (alpha S) + beta k v^T      (scalar alpha)
     kda    : S <- (I - beta k k^T) Diag(alpha_vec) S + beta k v^T
   Read-out: o = S^T q. A probe's target is the LAST value written with that
   exact key. StateStepper.update(S, k, v, mode, p) is exposed for testing.
   ========================================================================== */
(function () {
  "use strict";

  var LABELS = {
    linear: "Linear (add)", delta: "Delta rule", gated: "Gated delta (scalar α)", kda: "KDA (per-channel α)"
  };

  function h(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function zeros(r, c) { var M = []; for (var i = 0; i < r; i++) { M.push(new Array(c).fill(0)); } return M; }
  function fmt(x) { var s = (Math.round(x * 100) / 100).toString(); return s === "-0" ? "0" : s; }
  function vec(a) { return "[" + a.map(fmt).join(", ") + "]"; }

  // One write. Returns a new matrix; S is not modified.
  function update(S, k, v, mode, p) {
    var dk = S.length, dv = S[0].length;
    var beta = mode === "linear" ? 1 : p.beta;
    var alpha = new Array(dk).fill(1);
    if (mode === "gated") alpha = new Array(dk).fill(p.alpha);
    if (mode === "kda") alpha = p.alphaChannels.slice();
    var D = S.map(function (row, i) { return row.map(function (x) { return alpha[i] * x; }); });
    var kS = new Array(dv).fill(0);                       // k^T (D S)
    if (mode !== "linear") {
      for (var i = 0; i < dk; i++) for (var j = 0; j < dv; j++) kS[j] += k[i] * D[i][j];
    }
    return D.map(function (row, i) {
      return row.map(function (x, j) {
        return x - (mode === "linear" ? 0 : beta * k[i] * kS[j]) + beta * k[i] * v[j];
      });
    });
  }
  function read(S, q) {                                   // o = S^T q
    var dv = S[0].length, o = new Array(dv).fill(0);
    for (var i = 0; i < S.length; i++) for (var j = 0; j < dv; j++) o[j] += q[i] * S[i][j];
    return o;
  }
  function sameVec(a, b) { return a.every(function (x, i) { return Math.abs(x - b[i]) < 0.05; }); }
  function sameKey(a, b) { return a.every(function (x, i) { return x === b[i]; }); }

  function mount(root, opts) {
    var steps = opts.steps, dk = steps[0].k.length, dv = steps[0].v.length;
    var modes = opts.modes || ["linear", "delta", "gated", "kda"];
    var p = {
      beta: opts.beta == null ? 1 : opts.beta,
      alpha: opts.alpha == null ? 0.5 : opts.alpha,
      alphaChannels: opts.alphaChannels || new Array(dk).fill(1)
    };
    var state = { t: opts.start == null ? 0 : opts.start, mode: opts.mode || modes[0] };
    root.classList.add("ss");
    root.innerHTML = "";

    var bar = h("div", "ss-bar");
    var modeWrap = h("div", "ss-mode"); modeWrap.setAttribute("role", "radiogroup");
    var modeBtns = modes.map(function (m) {
      var b = h("button", "ss-btn", LABELS[m]); b.type = "button"; b.setAttribute("role", "radio");
      b.addEventListener("click", function () { state.mode = m; render(); });
      modeWrap.appendChild(b); return b;
    });
    var stepWrap = h("div", "ss-step");
    var prev = h("button", "ss-btn", "◀"); prev.type = "button"; prev.setAttribute("aria-label", "Previous write");
    var next = h("button", "ss-btn", "▶"); next.type = "button"; next.setAttribute("aria-label", "Next write");
    var label = h("span", "ss-steplabel");
    prev.addEventListener("click", function () { if (state.t > 0) { state.t--; render(); } });
    next.addEventListener("click", function () { if (state.t < steps.length) { state.t++; render(); } });
    stepWrap.appendChild(prev); stepWrap.appendChild(label); stepWrap.appendChild(next);
    bar.appendChild(modeWrap); bar.appendChild(stepWrap);

    var caption = h("p", "ss-caption");
    var body = h("div", "ss-body");
    var gridBox = h("div", "ss-grid");
    var probeBox = h("div", "ss-probes");
    body.appendChild(gridBox); body.appendChild(probeBox);
    root.appendChild(bar); root.appendChild(caption); root.appendChild(body);

    function chip(cls, text) { return h("span", "ss-chip " + cls, text); }

    function render() {
      var S = zeros(dk, dv);
      for (var s = 0; s < state.t; s++) S = update(S, steps[s].k, steps[s].v, state.mode, p);
      modeBtns.forEach(function (b, i) {
        var on = modes[i] === state.mode; b.classList.toggle("on", on); b.setAttribute("aria-checked", on ? "true" : "false");
      });
      prev.disabled = state.t === 0; next.disabled = state.t === steps.length;
      label.textContent = "write " + state.t + " / " + steps.length;
      caption.textContent = state.t === 0
        ? "Empty memory: S is all zeros. Press ▶ to write the first pair."
        : "Write " + state.t + ": key " + vec(steps[state.t - 1].k) + "  →  value " + vec(steps[state.t - 1].v);

      var alpha = state.mode === "gated" ? new Array(dk).fill(p.alpha)
                : state.mode === "kda" ? p.alphaChannels : null;
      gridBox.innerHTML = "";
      gridBox.style.gridTemplateColumns = "auto " + (alpha ? "auto " : "") + "repeat(" + dv + ", 3.1rem)";
      gridBox.appendChild(h("span", "ss-corner", "S"));
      if (alpha) gridBox.appendChild(h("span", "ss-corner", "α"));
      for (var j = 0; j < dv; j++) gridBox.appendChild(chip("v", "v" + (j + 1)));
      for (var i = 0; i < dk; i++) {
        gridBox.appendChild(chip("k", "k" + (i + 1)));
        if (alpha) gridBox.appendChild(h("span", "ss-alpha", fmt(alpha[i])));
        for (var c = 0; c < dv; c++) {
          var x = S[i][c], cell = h("span", "ss-cell", fmt(x));
          var pct = Math.min(Math.abs(x) / 2, 1) * 75;
          cell.style.background = "color-mix(in srgb, var(" + (x >= 0 ? "--v" : "--accent") + ") " + pct + "%, transparent)";
          gridBox.appendChild(cell);
        }
      }

      probeBox.innerHTML = "";
      (opts.probes || []).forEach(function (pr) {
        var want = null;
        for (var s = 0; s < state.t; s++) if (sameKey(steps[s].k, pr.k)) want = steps[s].v;
        var got = read(S, pr.k);
        var row = h("div", "ss-probe");
        row.appendChild(h("div", "ss-probe-head", "Read with key " + pr.name));
        row.appendChild(h("div", "ss-probe-line", "got   " + vec(got)));
        row.appendChild(h("div", "ss-probe-line", "want  " + (want ? vec(want) : "(never written)")));
        if (want) {
          var ok = sameVec(got, want);
          row.appendChild(h("div", "ss-verdict " + (ok ? "ok" : "bad"), ok ? "✓ exact" : "✗ wrong"));
        }
        probeBox.appendChild(row);
      });
    }
    render();
  }

  window.StateStepper = { mount: mount, update: update, read: read };
})();
