/* ==========================================================================
   rlhf-widgets.js: two small interactive widgets for the RLHF course.
     <link rel="stylesheet" href="../assets/rlhf-widgets.css">
     <div id="a"></div><div id="b"></div>
     <script src="../assets/rlhf-widgets.js"></script>
     <script>
       BTLoss.mount(document.getElementById("a"));   // Bradley-Terry loss explorer
       PPOClip.mount(document.getElementById("b"));  // PPO clipped-objective explorer
     </script>
   Needs ../../assets/course.css for the colour variables.
   ========================================================================== */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  function h(tag, attrs, html) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (html != null) n.innerHTML = html;
    return n;
  }
  function slider(root, label, min, max, step, val, onInput) {
    var row = h("div", { class: "row" });
    var id = "rw" + Math.random().toString(36).slice(2, 8);
    var lab = h("label", { for: id }, label);
    var inp = h("input", { id: id, type: "range", min: min, max: max, step: step, value: val });
    var out = h("output", { for: id });
    function sync() { out.textContent = (+inp.value).toFixed(step < 0.1 ? 2 : 1); onInput(+inp.value); }
    inp.addEventListener("input", sync);
    row.appendChild(lab); row.appendChild(inp); row.appendChild(out);
    root.appendChild(row);
    return { set: function (v) { inp.value = v; sync(); }, get: function () { return +inp.value; }, sync: sync };
  }
  function stat(label) {
    var s = h("div", { class: "stat" }, "<b></b><span>" + label + "</span>");
    return { node: s, set: function (t) { s.firstChild.textContent = t; } };
  }
  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  /* ---------- Bradley-Terry loss explorer ---------- */
  var BTLoss = {
    mount: function (root, opts) {
      opts = opts || {};
      root.classList.add("rw");
      var rc, rr;
      var sDelta = stat("Δ = r_chosen − r_rejected"), sP = stat("P(chosen wins) = σ(Δ)"),
          sLoss = stat("loss = −log σ(Δ)"), sPush = stat("gradient size 1 − σ(Δ)");
      var bar = h("div", { class: "bar" }, "<i></i>");
      var verdict = h("p", { class: "verdict", "aria-live": "polite" });
      function update() {
        var d = rc.get() - rr.get(), p = sigmoid(d);
        sDelta.set(d.toFixed(2)); sP.set((100 * p).toFixed(1) + "%");
        sLoss.set(Math.log(1 + Math.exp(-d)).toFixed(3)); sPush.set((1 - p).toFixed(3));
        bar.firstChild.style.width = (100 * (1 - p)) + "%";
        verdict.textContent = d < -0.05 ? "Wrong order: loss is large and the gradient is close to its maximum of 1. Big push."
          : d < 0.05 ? "A tie: loss = log 2 ≈ 0.693. The model has no opinion yet."
          : d < 3 ? "Right order, small margin: still pushing, but more gently."
          : "Comfortably right: loss and gradient are almost zero, so this pair stops mattering.";
      }
      rc = slider(root, "r_chosen", -4, 4, 0.1, opts.chosen != null ? opts.chosen : 0.5, update);
      rr = slider(root, "r_rejected", -4, 4, 0.1, opts.rejected != null ? opts.rejected : 0.5, update);
      var grid = h("div", { class: "readout" });
      [sDelta, sP, sLoss, sPush].forEach(function (s) { grid.appendChild(s.node); });
      root.appendChild(grid); root.appendChild(bar); root.appendChild(verdict);
      rr.sync(); rc.sync();
    }
  };

  /* ---------- PPO clipped objective explorer ---------- */
  var PPOClip = {
    mount: function (root, opts) {
      opts = opts || {};
      root.classList.add("rw");
      var A = 1, ratio, eps;
      var seg = h("div", { class: "row" }, "<label>advantage A</label><span class='seg'></span><span></span>");
      var segBox = seg.querySelector(".seg"), btns = [];
      [[1, "A = +1"], [-1, "A = −1"]].forEach(function (o) {
        var b = h("button", { type: "button", "aria-pressed": o[0] === 1 ? "true" : "false" }, o[1]);
        b.addEventListener("click", function () {
          A = o[0]; btns.forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); }); update();
        });
        btns.push(b); segBox.appendChild(b);
      });
      root.appendChild(seg);

      var W = 320, H = 150, X0 = 30, X1 = 310, Y0 = 130, Y1 = 15, RMAX = 2;
      var svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", "0 0 " + W + " " + H);
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", "Plot of the PPO objective term against the probability ratio");
      var gAxis = document.createElementNS(NS, "g"), pGhost = document.createElementNS(NS, "path"),
          pLive = document.createElementNS(NS, "path"), dot = document.createElementNS(NS, "circle"),
          lab = document.createElementNS(NS, "text");
      pGhost.setAttribute("class", "ghost"); pLive.setAttribute("class", "live");
      dot.setAttribute("class", "dot"); dot.setAttribute("r", 5);
      svg.appendChild(gAxis); svg.appendChild(pGhost); svg.appendChild(pLive); svg.appendChild(dot); svg.appendChild(lab);

      var sGhost = stat("unclipped r·A"), sClip = stat("clipped clip(r)·A"), sMin = stat("objective = min of the two"), sGrad = stat("gradient");
      function fx(r) { return X0 + (r / RMAX) * (X1 - X0); }
      function fy(v) { return Y0 - ((v + 2) / 4) * (Y0 - Y1); }
      function term(r) { var c = Math.min(Math.max(r, 1 - eps.get()), 1 + eps.get()); return Math.min(r * A, c * A); }
      function path(fn) {
        var d = ""; for (var i = 0; i <= 80; i++) { var r = RMAX * i / 80; d += (i ? "L" : "M") + fx(r).toFixed(1) + " " + fy(fn(r)).toFixed(1); } return d;
      }
      function update() {
        var r = ratio.get(), e = eps.get(), un = r * A, cl = Math.min(Math.max(r, 1 - e), 1 + e) * A, m = Math.min(un, cl);
        // the gradient flows only through the term that attains the min and is not flat
        var dead = (A > 0 && r > 1 + e) || (A < 0 && r < 1 - e);
        sGhost.set(un.toFixed(2)); sClip.set(cl.toFixed(2)); sMin.set(m.toFixed(2));
        sGrad.set(dead ? "zero (clipped)" : "alive");
        gAxis.innerHTML = "";
        [[X0, Y0, X1, Y0], [fx(1), Y1, fx(1), Y0], [fx(1 - e), Y1, fx(1 - e), Y0], [fx(1 + e), Y1, fx(1 + e), Y0]].forEach(function (l, i) {
          var ln = document.createElementNS(NS, "line");
          ln.setAttribute("x1", l[0]); ln.setAttribute("y1", l[1]); ln.setAttribute("x2", l[2]); ln.setAttribute("y2", l[3]);
          ln.setAttribute("class", "axis"); if (i > 1) ln.setAttribute("stroke-dasharray", "3 3"); gAxis.appendChild(ln);
        });
        pGhost.setAttribute("d", path(function (x) { return x * A; }));
        pLive.setAttribute("d", path(term));
        dot.setAttribute("cx", fx(r)); dot.setAttribute("cy", fy(m));
        lab.setAttribute("x", X0); lab.setAttribute("y", H - 4);
        lab.textContent = "ratio r = 0 … 2   (dashed: 1−ε and 1+ε; grey: unclipped r·A; red: PPO term)";
      }
      ratio = slider(root, "ratio r = π_new/π_old", 0, 2, 0.05, opts.ratio != null ? opts.ratio : 1.4, update);
      eps = slider(root, "clip range ε", 0.05, 0.4, 0.05, 0.2, update);
      root.appendChild(svg);
      var grid = h("div", { class: "readout" });
      [sGhost, sClip, sMin, sGrad].forEach(function (s) { grid.appendChild(s.node); });
      root.appendChild(grid);
      eps.sync(); ratio.sync();
    }
  };

  window.BTLoss = BTLoss;
  window.PPOClip = PPOClip;
})();
