/* norm-lab.js: interactive LayerNorm vs RMSNorm.
   NormLab.mount(el, { x: [numbers], eps: 1e-5 })
   Sliders shift the input mean and scale the input; bars show input, LayerNorm, RMSNorm. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  function stats(a, eps) {
    var n = a.length, mu = a.reduce(function (s, v) { return s + v; }, 0) / n;
    var ms = a.reduce(function (s, v) { return s + v * v; }, 0) / n;
    var va = a.reduce(function (s, v) { return s + (v - mu) * (v - mu); }, 0) / n;
    return { mu: mu, rms: Math.sqrt(ms), sd: Math.sqrt(va),
             ln: a.map(function (v) { return (v - mu) / Math.sqrt(va + eps); }),
             rn: a.map(function (v) { return v / Math.sqrt(ms + eps); }) };
  }
  function bars(vals, cls, lim) {
    var w = 320, h = 62, n = vals.length, bw = w / n, s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", "0 0 " + w + " " + h); s.setAttribute("preserveAspectRatio", "none");
    var ax = document.createElementNS(NS, "line");
    ax.setAttribute("class", "nl-axis"); ax.setAttribute("x1", 0); ax.setAttribute("x2", w);
    ax.setAttribute("y1", h / 2); ax.setAttribute("y2", h / 2); s.appendChild(ax);
    vals.forEach(function (v, i) {
      var len = Math.max(-1, Math.min(1, v / lim)) * (h / 2 - 2), r = document.createElementNS(NS, "rect");
      r.setAttribute("class", cls); r.setAttribute("x", i * bw + 3); r.setAttribute("width", bw - 6);
      r.setAttribute("y", len >= 0 ? h / 2 - len : h / 2); r.setAttribute("height", Math.abs(len));
      s.appendChild(r);
    });
    return s;
  }
  function mount(root, cfg) {
    var base = cfg.x, eps = cfg.eps || 1e-5;
    root.classList.add("norm-lab"); root.innerHTML = "";
    function slider(label, min, max, val, step) {
      var l = document.createElement("label"); l.textContent = label;
      var r = document.createElement("input"); r.type = "range"; r.min = min; r.max = max; r.step = step; r.value = val;
      var o = document.createElement("output");
      root_ctl.appendChild(l); root_ctl.appendChild(r); root_ctl.appendChild(o);
      return { r: r, o: o };
    }
    var root_ctl = document.createElement("div"); root_ctl.className = "nl-ctl"; root.appendChild(root_ctl);
    var shift = slider("add to every x", -6, 6, 0, 0.5), scale = slider("multiply x by", 0.1, 5, 1, 0.1);
    var out = document.createElement("div"); root.appendChild(out);
    var st = document.createElement("p"); st.className = "nl-stats"; st.setAttribute("aria-live", "polite"); root.appendChild(st);
    function draw() {
      var sh = +shift.r.value, sc = +scale.r.value;
      shift.o.textContent = sh.toFixed(1); scale.o.textContent = "×" + sc.toFixed(1);
      var a = base.map(function (v) { return v * sc + sh; }), s = stats(a, eps);
      var lim = Math.max(1, Math.max.apply(null, a.map(Math.abs)));
      out.innerHTML = "";
      [["input", a, "nl-in", lim], ["LayerNorm", s.ln, "nl-ln", 3], ["RMSNorm", s.rn, "nl-rms", 3]].forEach(function (t) {
        var row = document.createElement("div"); row.className = "nl-row";
        var lab = document.createElement("span"); lab.className = "nl-lab"; lab.textContent = t[0];
        row.appendChild(lab); row.appendChild(bars(t[1], t[2], t[3])); out.appendChild(row);
      });
      var mean = function (v) { return v.reduce(function (p, q) { return p + q; }, 0) / v.length; };
      var rms = function (v) { return Math.sqrt(mean(v.map(function (q) { return q * q; }))); };
      st.innerHTML = "input: mean <b>" + s.mu.toFixed(2) + "</b>, RMS <b>" + s.rms.toFixed(2) + "</b><br>" +
        "LayerNorm out: mean <b>" + mean(s.ln).toFixed(2) + "</b>, RMS <b>" + rms(s.ln).toFixed(2) + "</b><br>" +
        "RMSNorm out: mean <b>" + mean(s.rn).toFixed(2) + "</b>, RMS <b>" + rms(s.rn).toFixed(2) + "</b>";
    }
    shift.r.addEventListener("input", draw); scale.r.addEventListener("input", draw); draw();
  }
  window.NormLab = { mount: mount };
})();
