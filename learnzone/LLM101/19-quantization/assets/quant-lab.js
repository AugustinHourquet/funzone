/* ==========================================================================
   quant-lab.js — interactive quantizer for a 32-number vector.
   Reusable: any course about low-precision numbers can mount it.

     <link rel="stylesheet" href="../assets/quant-lab.css">
     <div id="lab"></div>
     <script src="../assets/quant-lab.js"></script>
     <script>
       QuantLab.mount(document.getElementById("lab"), {
         bits: 8,                 // initial bit width: 8 or 4
         groups: [32, 8, 4],      // group sizes offered (32 = per-tensor)
         group: 32,               // initial group size
         scheme: "absmax",        // "absmax" | "zeropoint"
         outlier: 1               // initial outlier multiplier (1 = none)
       });
     </script>

   Grey rings = original values, red dots = after quantize + dequantize.
   Element 5 is the outlier (multiplied by the slider value).
   ========================================================================== */
(function () {
  "use strict";
  var N = 32, OUT = 5;

  function rng(seed) {                       // mulberry32
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function base() {                          // fixed gaussian-ish data
    var r = rng(7), a = [];
    for (var i = 0; i < N; i++) {
      var u = Math.max(r(), 1e-9), v = r();
      a.push(Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v));
    }
    return a;
  }
  var BASE = base();

  function quantGroup(vals, bits, scheme) {  // returns {deq:[], step:number}
    var mn = Math.min.apply(null, vals), mx = Math.max.apply(null, vals);
    var deq, step;
    if (scheme === "absmax") {
      var qmax = Math.pow(2, bits - 1) - 1;
      var amax = Math.max(Math.abs(mn), Math.abs(mx)) || 1e-12;
      step = amax / qmax;
      deq = vals.map(function (x) {
        var q = Math.max(-qmax, Math.min(qmax, Math.round(x / step)));
        return q * step;
      });
    } else {
      var levels = Math.pow(2, bits) - 1;
      step = (mx - mn) / levels || 1e-12;
      var zp = Math.round(-Math.pow(2, bits - 1) - mn / step);
      var lo = -Math.pow(2, bits - 1), hi = Math.pow(2, bits - 1) - 1;
      deq = vals.map(function (x) {
        var q = Math.max(lo, Math.min(hi, Math.round(x / step) + zp));
        return (q - zp) * step;
      });
    }
    return { deq: deq, step: step };
  }

  function mount(root, cfg) {
    cfg = cfg || {};
    var st = { bits: cfg.bits || 8, group: cfg.group || N, scheme: cfg.scheme || "absmax",
               outlier: cfg.outlier || 1, positive: false };
    var groups = cfg.groups || [N, 8, 4];
    root.classList.add("qlab");
    root.innerHTML =
      '<div class="qlab-controls">' +
      '<label>bits <select data-k="bits"><option>8</option><option>4</option></select></label>' +
      '<label>scheme <select data-k="scheme"><option value="absmax">absmax</option><option value="zeropoint">zero-point</option></select></label>' +
      '<label>scale per <select data-k="group">' + groups.map(function (g) {
        return '<option value="' + g + '">' + (g === N ? "tensor (32)" : "group of " + g) + "</option>";
      }).join("") + "</select></label>" +
      '<label>outlier x<span data-o>1</span> <input data-k="outlier" type="range" min="1" max="100" value="1"></label>' +
      '<label><input data-k="positive" type="checkbox"> all-positive data</label></div>' +
      '<svg viewBox="0 0 640 220" role="img" aria-label="Original and dequantized values"></svg>' +
      '<div class="qlab-read"></div>' +
      '<p class="qlab-note">Grey ring: original value. Red dot: value after quantize and dequantize. The amber stem is the outlier element.</p>';
    var svg = root.querySelector("svg"), read = root.querySelector(".qlab-read");
    var sel = {};
    root.querySelectorAll("[data-k]").forEach(function (n) { sel[n.getAttribute("data-k")] = n; });
    sel.bits.value = String(st.bits); sel.scheme.value = st.scheme;
    sel.group.value = String(st.group); sel.outlier.value = String(st.outlier);

    function draw() {
      var data = BASE.map(function (x, i) {
        var v = st.positive ? Math.abs(x) : x;
        return i === OUT ? v * st.outlier : v;
      });
      var deq = [], steps = [];
      for (var s = 0; s < N; s += st.group) {
        var r = quantGroup(data.slice(s, s + st.group), st.bits, st.scheme);
        deq = deq.concat(r.deq); steps.push(r.step);
      }
      var ymax = Math.max.apply(null, data.map(Math.abs).concat([1])) * 1.1;
      var ymin = st.positive ? 0 : -ymax;
      var W = 640, H = 220, pl = 8, pr = 8, pt = 8, pb = 8;
      function X(i) { return pl + (i + 0.5) * (W - pl - pr) / N; }
      function Y(v) { return pt + (ymax - v) * (H - pt - pb) / (ymax - ymin); }
      var out = "";
      for (var g = 0; g < N; g += st.group * 2) {
        if (st.group < N) out += '<rect class="ql-grp" x="' + (pl + g * (W - pl - pr) / N) + '" y="0" width="' + (st.group * (W - pl - pr) / N) + '" height="' + H + '"/>';
      }
      out += '<line class="ql-axis" x1="0" x2="' + W + '" y1="' + Y(0) + '" y2="' + Y(0) + '"/>';
      for (var i = 0; i < N; i++) {
        out += '<line class="ql-err' + (i === OUT ? " ql-out" : "") + '" x1="' + X(i) + '" x2="' + X(i) + '" y1="' + Y(data[i]) + '" y2="' + Y(deq[i]) + '"/>';
        out += '<circle class="ql-orig" cx="' + X(i) + '" cy="' + Y(data[i]) + '" r="5"/>';
        out += '<circle class="ql-deq" cx="' + X(i) + '" cy="' + Y(deq[i]) + '" r="2.8"/>';
      }
      svg.innerHTML = out;
      var se = 0, so = 0;
      for (i = 0; i < N; i++) { var e = (data[i] - deq[i]) * (data[i] - deq[i]); se += e; if (i !== OUT) so += e; }
      var rmse = Math.sqrt(se / N), rmseO = Math.sqrt(so / (N - 1));
      read.innerHTML = "<span>levels: <b>" + Math.pow(2, st.bits) + "</b></span>" +
        "<span>step (first scale): <b>" + steps[0].toFixed(3) + "</b></span>" +
        "<span>RMSE all: <b>" + rmse.toFixed(3) + "</b></span>" +
        "<span>RMSE without the outlier: <b>" + rmseO.toFixed(3) + "</b></span>";
      root.querySelector("[data-o]").textContent = st.outlier;
    }
    Object.keys(sel).forEach(function (k) {
      sel[k].addEventListener("input", function () {
        var v = sel[k].type === "checkbox" ? sel[k].checked : sel[k].value;
        st[k] = (k === "scheme") ? v : (k === "positive" ? v : Number(v));
        draw();
      });
    });
    draw();
  }
  window.QuantLab = { mount: mount };
})();
