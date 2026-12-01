/* ==========================================================================
   scaling-calc.js — compute-budget calculator (C ≈ 6·N·D).
   Reusable: any "given compute, split between params and tokens" lesson.

   Usage:
     <link rel="stylesheet" href="../assets/scaling-calc.css">
     <div id="calc"></div>
     <script src="../assets/scaling-calc.js"></script>
     <script>
       ScalingCalc.mount(document.getElementById("calc"), {
         start: { logC: 23.76, logRatio: 1.3 },       // C = 10^logC FLOPs, D/N = 10^logRatio
         presets: [ { name: "Chinchilla (70B, 1.4T)", N: 70e9, D: 1.4e12 } ]  // or { C, ratio }
       });
     </script>

   Maths: C = 6·N·D and D = r·N  =>  N = sqrt(C / (6 r)),  D = r·N.
   Chinchilla-optimal is r ≈ 20 (Hoffmann et al. 2022, Table 3 / 1.4T ÷ 70B).
   ========================================================================== */
(function () {
  "use strict";
  var OPT = 20;

  function si(n) {
    if (n >= 1e12) return (n / 1e12).toFixed(2) + " T";
    if (n >= 1e9) return (n / 1e9).toFixed(1) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
    return Math.round(n).toLocaleString("en-US");
  }
  function sci(c) {
    var e = Math.floor(Math.log10(c)), m = c / Math.pow(10, e);
    return m.toFixed(2) + " × 10<sup>" + e + "</sup>";
  }

  function mount(root, opts) {
    var s = Object.assign({ logC: 23.76, logRatio: Math.log10(OPT) }, opts.start || {});
    var presets = opts.presets || [];
    root.classList.add("sc");
    root.innerHTML = "";

    var bar = document.createElement("div");
    bar.className = "sc-presets";
    root.appendChild(bar);
    presets.forEach(function (p) {
      var b = document.createElement("button");
      b.type = "button"; b.className = "sc-btn"; b.textContent = p.name;
      b.addEventListener("click", function () {
        var C = p.C || 6 * p.N * p.D, r = p.ratio || p.D / p.N;
        s.logC = Math.log10(C); s.logRatio = Math.log10(r); sync(); render();
      });
      bar.appendChild(b);
    });

    function slider(label, min, max, key) {
      var lab = document.createElement("label");
      lab.className = "sc-slider";
      var cap = document.createElement("span");
      var inp = document.createElement("input");
      inp.type = "range"; inp.min = min; inp.max = max; inp.step = "0.01";
      inp.addEventListener("input", function () { s[key] = parseFloat(inp.value); render(); });
      lab.appendChild(cap); lab.appendChild(inp); root.appendChild(lab);
      return { inp: inp, cap: cap, label: label };
    }
    var sC = slider("compute budget C (FLOPs)", 18, 27, "logC");
    var sR = slider("tokens per parameter D/N", 0, 2.6, "logRatio");

    var out = document.createElement("div");
    out.className = "sc-out"; out.setAttribute("aria-live", "polite");
    root.appendChild(out);

    function sync() { sC.inp.value = s.logC; sR.inp.value = s.logRatio; }

    function render() {
      var C = Math.pow(10, s.logC), r = Math.pow(10, s.logRatio);
      var N = Math.sqrt(C / (6 * r)), D = r * N;
      var Nopt = Math.sqrt(C / (6 * OPT));
      sC.cap.innerHTML = sC.label + ": <b>" + sci(C) + "</b>";
      sR.cap.innerHTML = sR.label + ": <b>" + r.toFixed(r < 10 ? 1 : 0) + "</b>";
      var verdict = r < 12 ? "under-trained: too big for this budget"
        : r <= 35 ? "about compute-optimal (Chinchilla ≈ 20)"
        : "over-trained: smaller model, more tokens";
      var cheaper = Nopt / N;
      out.innerHTML =
        '<div class="sc-grid">' +
        '<div><span>parameters N</span><b>' + si(N) + "</b></div>" +
        '<div><span>training tokens D</span><b>' + si(D) + "</b></div>" +
        '<div><span>check: 6·N·D</span><b>' + sci(6 * N * D) + "</b></div></div>" +
        '<p class="sc-note"><b>' + verdict + ".</b> " +
        (Math.abs(cheaper - 1) < 0.05 ? "" :
          "Chinchilla-optimal for the same C would be " + si(Nopt) + " parameters, so this model is " +
          (cheaper > 1 ? cheaper.toFixed(1) + "× smaller" : (1 / cheaper).toFixed(1) + "× bigger") +
          " and costs about " + (cheaper > 1 ? cheaper.toFixed(1) + "× less" : (1 / cheaper).toFixed(1) + "× more") +
          " per generated token (≈ 2N FLOPs).") + "</p>";
    }
    sync(); render();
  }

  window.ScalingCalc = { mount: mount };
})();
