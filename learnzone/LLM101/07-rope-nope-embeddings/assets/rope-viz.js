/* ==========================================================================
   rope-viz.js — two small RoPE visualisers (plain DOM + SVG, no dependencies).

   Usage:
     <link rel="stylesheet" href="../assets/rope-viz.css">
     <div id="dials"></div>
     <div id="ranges"></div>
     <script src="../assets/rope-viz.js"></script>
     <script>
       RopeViz.dials(document.getElementById("dials"), { start: { m: 9, n: 4 } });
       RopeViz.ranges(document.getElementById("ranges"), { d: 16, base: 10000, trained: 4096 });
     </script>

   dials:  one dial per rotation pair. The amber arrow is a query rotated by
           m * theta_i, the blue arrow a key rotated by n * theta_i. Shift both
           positions together and the angle BETWEEN the arrows, hence the score,
           does not move.
   leak:   toy showing that a causal mask alone makes uniform attention depend on position.
   ranges: per pair, how many full turns fit in the trained context versus the
           target context, for direct extrapolation, Position Interpolation and
           the NTK-aware base change. Turn counts follow YaRN section 3.2
           (wavelength lambda = 2 pi / theta; r = L / lambda).
   ========================================================================== */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, html) {
    var n = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (html != null) n.innerHTML = html;
    return n;
  }
  function svg(tag, attrs) {
    var n = document.createElementNS(NS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    return n;
  }
  function slider(label, min, max, value, onInput) {
    var wrap = el("label", { class: "rv-slider" });
    var out = el("output", null, String(value));
    var input = el("input", { type: "range", min: min, max: max, value: value });
    input.addEventListener("input", function () { out.textContent = input.value; onInput(+input.value); });
    wrap.appendChild(el("span", null, label));
    wrap.appendChild(input);
    wrap.appendChild(out);
    wrap.set = function (v) { input.value = v; out.textContent = v; };
    return wrap;
  }

  /* ---------------- dials ---------------- */
  function dials(root, opts) {
    opts = opts || {};
    var d = opts.d || 8, base = opts.base || 10000;
    var pairs = d / 2;
    // fixed 2-D pieces of one query and one key (pair i = [x, y])
    var q = opts.q || [[1.0, 0.3], [0.6, 0.8], [-0.5, 0.9], [0.9, -0.4]];
    var k = opts.k || [[0.4, 0.9], [1.0, 0.1], [0.7, 0.5], [-0.3, 1.0]];
    var s = Object.assign({ m: 9, n: 4 }, opts.start || {});
    var theta = [];
    for (var i = 0; i < pairs; i++) theta.push(Math.pow(base, -2 * i / d));

    root.classList.add("rv");
    root.innerHTML = "";
    var controls = el("div", { class: "rv-controls" });
    var sm = slider("query position m", 0, 60, s.m, function (v) { s.m = v; draw(); });
    var sn = slider("key position n", 0, 60, s.n, function (v) { s.n = v; draw(); });
    var b1 = el("button", { type: "button" }, "shift both +1");
    var b10 = el("button", { type: "button" }, "shift both +10");
    function shift(by) {
      s.m = Math.min(60, s.m + by); s.n = Math.min(60, s.n + by);
      sm.set(s.m); sn.set(s.n); draw();
    }
    b1.addEventListener("click", function () { shift(1); });
    b10.addEventListener("click", function () { shift(10); });
    controls.appendChild(sm); controls.appendChild(sn);
    var btns = el("div", { class: "rv-btns" }); btns.appendChild(b1); btns.appendChild(b10);
    controls.appendChild(btns);
    root.appendChild(controls);

    var row = el("div", { class: "rv-dials" });
    var views = [];
    for (var p = 0; p < pairs; p++) {
      var cell = el("div", { class: "rv-dial" });
      var g = svg("svg", { viewBox: "-60 -60 120 120", width: 110, height: 110, role: "img", "aria-label": "rotation pair " + p });
      g.appendChild(svg("circle", { r: 50, class: "rv-ring" }));
      var qa = svg("line", { x1: 0, y1: 0, class: "rv-q" });
      var ka = svg("line", { x1: 0, y1: 0, class: "rv-k" });
      g.appendChild(qa); g.appendChild(ka);
      cell.appendChild(g);
      var cap = el("div", { class: "rv-cap" });
      cell.appendChild(cap);
      row.appendChild(cell);
      views.push({ qa: qa, ka: ka, cap: cap });
    }
    root.appendChild(row);
    var readout = el("p", { class: "rv-readout", "aria-live": "polite" });
    root.appendChild(readout);

    function rot(v, a) { return [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)]; }
    function score(m, n) {
      var tot = 0;
      for (var i = 0; i < pairs; i++) {
        var a = rot(q[i], m * theta[i]), b = rot(k[i], n * theta[i]);
        tot += a[0] * b[0] + a[1] * b[1];
      }
      return tot;
    }
    function draw() {
      for (var i = 0; i < pairs; i++) {
        var a = rot(q[i], s.m * theta[i]), b = rot(k[i], s.n * theta[i]);
        var sc = 40;
        // screen y points up, so flip
        views[i].qa.setAttribute("x2", (a[0] * sc).toFixed(1)); views[i].qa.setAttribute("y2", (-a[1] * sc).toFixed(1));
        views[i].ka.setAttribute("x2", (b[0] * sc).toFixed(1)); views[i].ka.setAttribute("y2", (-b[1] * sc).toFixed(1));
        views[i].cap.innerHTML = "pair " + i + "<br>&theta;<sub>" + i + "</sub> = " + theta[i].toPrecision(2) +
          "<br>turn per token " + (theta[i] * 180 / Math.PI).toFixed(theta[i] > 0.05 ? 1 : 3) + "&deg;";
      }
      var off = s.m - s.n, m0 = Math.max(off, 0), n0 = Math.max(-off, 0);
      readout.innerHTML = "offset <var>m</var> &minus; <var>n</var> = <b>" + off + "</b> &nbsp;&middot;&nbsp; score(" + s.m + ", " + s.n + ") = <b>" +
        score(s.m, s.n).toFixed(4) + "</b> &nbsp;&middot;&nbsp; same offset, shifted to the start: score(" + m0 + ", " + n0 + ") = <b>" + score(m0, n0).toFixed(4) + "</b>";
    }
    draw();
  }

  /* ---------------- ranges ---------------- */
  function ranges(root, opts) {
    opts = opts || {};
    var d = opts.d || 16, base = opts.base || 10000, L = opts.trained || 4096;
    var pairs = d / 2;
    var targets = opts.targets || [4096, 8192, 16384, 32768, 65536];
    var s = { target: opts.target || 16384, method: opts.method || "extrapolate" };

    root.classList.add("rv");
    root.innerHTML = "";
    var controls = el("div", { class: "rv-controls" });
    var tsel = el("label", { class: "rv-slider" });
    tsel.appendChild(el("span", null, "target length L′"));
    var sel = el("select");
    targets.forEach(function (t) {
      var o = el("option", { value: t }, String(t)); if (t === s.target) o.selected = true; sel.appendChild(o);
    });
    sel.addEventListener("change", function () { s.target = +sel.value; draw(); });
    tsel.appendChild(sel);
    controls.appendChild(tsel);
    var mbox = el("div", { class: "rv-btns", role: "group" });
    [["extrapolate", "extrapolate"], ["pi", "Position Interpolation"], ["ntk", "NTK-aware base"]].forEach(function (m) {
      var b = el("button", { type: "button", "data-m": m[0] }, m[1]);
      b.addEventListener("click", function () { s.method = m[0]; draw(); });
      mbox.appendChild(b);
    });
    controls.appendChild(mbox);
    root.appendChild(controls);

    var tableWrap = el("div", { class: "table-wrap" });
    var table = el("table", { class: "rv-table" });
    tableWrap.appendChild(table);
    root.appendChild(tableWrap);
    var note = el("p", { class: "rv-readout", "aria-live": "polite" });
    root.appendChild(note);

    function draw() {
      var sc = s.target / L;
      var newBase = base * Math.pow(sc, d / (d - 2));
      Array.prototype.forEach.call(mbox.children, function (b) {
        b.classList.toggle("on", b.getAttribute("data-m") === s.method);
      });
      var html = "<tr><th>pair</th><th>wavelength (tokens)</th><th>turns in trained L</th><th>turns at L&prime; (max position)</th><th>vs trained</th><th>verdict</th></tr>";
      var worst = 0;
      for (var i = 0; i < pairs; i++) {
        var th = Math.pow(base, -2 * i / d);
        var lam = 2 * Math.PI / th;
        var trained = L * th / (2 * Math.PI);
        var thEff = th;
        if (s.method === "pi") thEff = th / sc;
        if (s.method === "ntk") thEff = Math.pow(newBase, -2 * i / d);
        var tgt = s.target * thEff / (2 * Math.PI);
        var ratio = tgt / trained;
        var verdict, cls;
        if (ratio <= 1.001) { verdict = "inside trained range"; cls = "ok"; }
        else if (trained >= 1) { verdict = "beyond, but wraps (phases seen)"; cls = "wrap"; }
        else { verdict = "unseen angles"; cls = "bad"; worst++; }
        html += "<tr><td>" + i + "</td><td>" + (lam < 100 ? lam.toFixed(1) : Math.round(lam).toLocaleString("en-US")) + "</td><td>" +
          (trained < 10 ? trained.toFixed(2) : Math.round(trained).toLocaleString("en-US")) + "</td><td>" +
          (tgt < 10 ? tgt.toFixed(2) : Math.round(tgt).toLocaleString("en-US")) + "</td><td>&times;" + ratio.toFixed(2) +
          "</td><td class=\"rv-" + cls + "\">" + verdict + "</td></tr>";
      }
      table.innerHTML = html;
      note.innerHTML = "Scale <var>s</var> = " + sc.toFixed(2).replace(/\.00$/, "") + ". " +
        (s.method === "ntk" ? "New base <var>b</var>&prime; = " + Math.round(newBase).toLocaleString("en-US") + ". " : "") +
        "<b>" + worst + "</b> of " + pairs + " pairs see angles they never saw in training.";
    }
    draw();
  }


  /* ---------------- leak ---------------- */
  // Toy: every token is identical, attention is uniform, no positional encoding.
  // The first token is a <bos> marker whose value carries a 1 in a special slot.
  // Output slot of token t = share of attention on <bos>.
  function leak(root, opts) {
    opts = opts || {};
    var s = { n: opts.n || 8, causal: true };
    root.classList.add("rv");
    root.innerHTML = "";
    var controls = el("div", { class: "rv-controls" });
    controls.appendChild(slider("sequence length", 2, 12, s.n, function (v) { s.n = v; draw(); }));
    var bx = el("div", { class: "rv-btns", role: "group" });
    [["causal", "causal mask"], ["bidir", "no mask (bidirectional)"]].forEach(function (m) {
      var b = el("button", { type: "button", "data-m": m[0] }, m[1]);
      b.addEventListener("click", function () { s.causal = m[0] === "causal"; draw(); });
      bx.appendChild(b);
    });
    controls.appendChild(bx);
    root.appendChild(controls);
    var out = el("div", { class: "rv-bars" });
    root.appendChild(out);
    var note = el("p", { class: "rv-readout", "aria-live": "polite" });
    root.appendChild(note);
    function draw() {
      Array.prototype.forEach.call(bx.children, function (b) {
        b.classList.toggle("on", (b.getAttribute("data-m") === "causal") === s.causal);
      });
      var html = "";
      for (var t = 1; t <= s.n; t++) {
        var share = s.causal ? 1 / t : 1 / s.n;
        html += '<div class="rv-bar-row"><span class="rv-bar-label">token ' + t + '</span><span class="rv-bar-track"><span class="rv-bar-fill" style="width:' +
          (share * 100).toFixed(1) + '%"></span></span><span class="rv-bar-val">' + share.toFixed(3) + "</span></div>";
      }
      out.innerHTML = html;
      note.innerHTML = s.causal
        ? "Each row sees a different number of tokens, so the share on <code>&lt;bos&gt;</code> is 1/<var>t</var>: the output now encodes position."
        : "Every row sees all " + s.n + " tokens, so every output is identical: position is invisible.";
    }
    draw();
  }

  window.RopeViz = { dials: dials, ranges: ranges, leak: leak };
})();
