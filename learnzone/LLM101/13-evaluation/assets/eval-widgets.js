/* ==========================================================================
   eval-widgets.js: three small interactive explainers for the evaluation course.
   Reusable by any topic that needs them. Style: eval-widgets.css.

     EvalWidgets.tokenizerPpl(root)  same total log-prob, different token counts
     EvalWidgets.passAtK(root)       n, c sliders -> unbiased pass@k vs naive
     EvalWidgets.ciBand(root)        accuracy + sample size -> 95% CI, overlap of two models
   ========================================================================== */
(function () {
  "use strict";

  function el(tag, attrs, html) {
    var n = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (html != null) n.innerHTML = html;
    return n;
  }

  function slider(root, label, min, max, value, step, fmt, onChange) {
    var row = el("div", { class: "ew-row" });
    var lab = el("label", null, label);
    var inp = el("input", { type: "range", min: min, max: max, value: value, step: step || 1 });
    var out = el("output");
    row.appendChild(lab); row.appendChild(inp); row.appendChild(out);
    root.appendChild(row);
    var api = {
      input: inp,
      get: function () { return Number(inp.value); },
      set: function (v) { inp.value = v; },
      refresh: function () { out.textContent = fmt ? fmt(Number(inp.value)) : inp.value; }
    };
    inp.addEventListener("input", function () { api.refresh(); onChange(); });
    api.refresh();
    return api;
  }

  /* ---- 1. Same text, same total probability, different tokenisations ---- */
  function tokenizerPpl(root) {
    root.classList.add("ew");
    var TOTAL_BITS = 12, WORDS = 3;
    var text = el("div", { class: "ew-tok" });
    var n = slider(root, "tokens in text", 3, 24, 6, 1, null, draw);
    var big = el("p", null);
    var note = el("p", { class: "ew-note" });
    root.insertBefore(text, root.firstChild);
    root.appendChild(big); root.appendChild(note);
    function draw() {
      var t = n.get();
      text.innerHTML = "";
      for (var i = 0; i < t; i++) text.appendChild(el("span", null, "tok" + (i + 1)));
      var pplTok = Math.pow(2, TOTAL_BITS / t);
      var pplWord = Math.pow(2, TOTAL_BITS / WORDS);
      big.innerHTML = 'Perplexity per token: <span class="ew-big">' + pplTok.toFixed(2) +
        '</span><br>Perplexity per word: <span class="ew-big">' + pplWord.toFixed(2) + "</span>";
      note.textContent = "Assumption: the model gives the whole 3-word text a total log-probability of -" + TOTAL_BITS +
        " bits (probability 2^-" + TOTAL_BITS + "). Only the number of tokens we divide by changes. Per-token perplexity = 2^(" +
        TOTAL_BITS + " / " + t + "). Finer tokenisation looks “better”; per-word stays fixed.";
    }
    draw();
  }

  /* ---- 2. pass@k ---- */
  function logChoose(n, k) { // ln C(n,k) via sum of logs (n small enough)
    if (k < 0 || k > n) return -Infinity;
    var s = 0;
    for (var i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
    return s;
  }
  function passAtK(n, c, k) {
    if (n - c < k) return 1;
    return 1 - Math.exp(logChoose(n - c, k) - logChoose(n, k));
  }

  function passAtKWidget(root) {
    root.classList.add("ew");
    var N = 20;
    var c = slider(root, "c passed (of n=" + N + ")", 0, N, 4, 1, null, draw);
    var bars = el("div", { class: "ew-bars" });
    var note = el("p", { class: "ew-note" });
    root.appendChild(bars); root.appendChild(note);
    function draw() {
      var cc = c.get(), ks = [1, 2, 5, 10, 20], html = "";
      ks.forEach(function (k) {
        var v = passAtK(N, cc, k);
        html += '<div class="ew-bar"><span>pass@' + k + '</span><span class="track"><span class="fill" style="display:block;width:' +
          (v * 100) + '%"></span></span><span>' + v.toFixed(3) + "</span></div>";
      });
      bars.innerHTML = html;
      var p = cc / N, naive = 1 - Math.pow(1 - p, 5);
      note.innerHTML = "n = " + N + " samples, c = " + cc + " passed, so pass@1 = c/n = " + p.toFixed(2) +
        ". pass@k only goes up with k. At k = 5 the unbiased estimator gives " + passAtK(N, cc, 5).toFixed(3) +
        "; the plug-in 1-(1-c/n)<sup>k</sup> gives " + naive.toFixed(3) + ".";
    }
    draw();
  }

  /* ---- 3. Confidence interval band for two models ---- */
  function ciBand(root) {
    root.classList.add("ew");
    var NS = [50, 100, 200, 500, 1000, 5000];
    var a = slider(root, "model A accuracy", 40, 95, 70, 1, function (v) { return v + "%"; }, draw);
    var b = slider(root, "model B accuracy", 40, 95, 73, 1, function (v) { return v + "%"; }, draw);
    var n = slider(root, "eval items n", 0, NS.length - 1, 1, 1, function (v) { return NS[v]; }, draw);
    var axis = el("div", { class: "ew-axis" });
    var txt = el("p", null);
    var note = el("p", { class: "ew-note" });
    root.appendChild(axis); root.appendChild(txt); root.appendChild(note);
    function ci(p, N) { var se = Math.sqrt(p * (1 - p) / N); return [Math.max(0, p - 1.96 * se), Math.min(1, p + 1.96 * se)]; }
    function draw() {
      var N = NS[n.get()], pa = a.get() / 100, pb = b.get() / 100;
      var ca = ci(pa, N), cb = ci(pb, N);
      function seg(cls, c, top) {
        return '<span class="int ' + cls + '" style="left:' + (c[0] * 100) + "%;width:" + Math.max(0.5, (c[1] - c[0]) * 100) +
          "%;top:" + top + 'rem"></span>';
      }
      axis.style.height = "2.2rem";
      axis.innerHTML = seg("a", ca, 0.15) + seg("b", cb, 1.05);
      var overlap = Math.max(ca[0], cb[0]) <= Math.min(ca[1], cb[1]);
      txt.innerHTML = "A: " + (pa * 100).toFixed(0) + "% &plusmn; " + ((ca[1] - ca[0]) * 50).toFixed(1) + " pts (blue). B: " +
        (pb * 100).toFixed(0) + "% &plusmn; " + ((cb[1] - cb[0]) * 50).toFixed(1) + " pts (amber). The intervals " +
        (overlap ? "<b>overlap</b>: you cannot call a winner from these bars alone." : "<b>do not overlap</b>: the gap is larger than the noise.");
      note.innerHTML = "CI = p &plusmn; 1.96 &middot; &radic;(p(1&minus;p)/n), the normal-approximation interval. Quadrupling n only halves the width. " +
        "Overlapping bars are a conservative test; comparing the two models question by question (a paired difference) is sharper.";
    }
    draw();
  }

  window.EvalWidgets = { tokenizerPpl: tokenizerPpl, passAtK: passAtKWidget, ciBand: ciBand };
})();
