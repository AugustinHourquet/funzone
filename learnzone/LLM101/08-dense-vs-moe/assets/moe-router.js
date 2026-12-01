/* ==========================================================================
   moe-router.js: two small interactive widgets for the MoE lessons.

   MoeRouter.mount(el, { logits: [8 numbers], k: 2 })
     Drag router logits; see which top-k experts are chosen and their gate
     weights = softmax over the k selected logits.

   MoeRouter.mountBalance(el, { n: 4, counts: [..n], probs: [..n] })
     Drag how many tokens each expert receives (f) and how much router
     probability it gets (P); shows the Switch loss  N * sum_i f_i * P_i.

   Needs ../assets/moe-router.css and the shared course.css variables.
   ========================================================================== */
(function () {
  "use strict";
  function softmax(a) {
    var m = Math.max.apply(null, a), e = a.map(function (x) { return Math.exp(x - m); });
    var s = e.reduce(function (p, c) { return p + c; }, 0);
    return e.map(function (x) { return x / s; });
  }
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function f2(x) { return x.toFixed(2); }

  function mount(root, cfg) {
    var logits = cfg.logits.slice(), k = cfg.k || 2, n = logits.length;
    root.classList.add("moe"); root.innerHTML = "";
    var head = el("div", "moe-head", "top-k = ");
    var sel = el("select");
    [1, 2, 3, 4].forEach(function (v) { var o = el("option", null, String(v)); o.value = v; if (v === k) o.selected = true; sel.appendChild(o); });
    head.appendChild(sel);
    head.appendChild(el("span", null, "grey bar: softmax over all " + n + " · red bar: gate weight"));
    root.appendChild(head);
    var rows = [], vals = [], bars = [], gates = [];
    logits.forEach(function (l, i) {
      var r = el("div", "moe-bar-row");
      r.appendChild(el("span", null, "E" + (i + 1)));
      var s = el("input"); s.type = "range"; s.min = -3; s.max = 3; s.step = 0.1; s.value = l;
      s.addEventListener("input", function () { logits[i] = parseFloat(s.value); update(); });
      r.appendChild(s);
      var t = el("div", "moe-track"), fa = el("div", "moe-fill"), fg = el("div", "moe-fill gate");
      fa.style.height = "50%"; fg.style.top = "50%";
      t.appendChild(fa); t.appendChild(fg); r.appendChild(t);
      var v = el("span"); r.appendChild(v);
      root.appendChild(r); rows.push(r); vals.push(v); bars.push(fa); gates.push(fg);
    });
    var out = el("div", "moe-out"); root.appendChild(out);
    sel.addEventListener("change", function () { k = parseInt(sel.value, 10); update(); });
    function update() {
      var all = softmax(logits);
      var order = logits.map(function (_, i) { return i; }).sort(function (a, b) { return logits[b] - logits[a]; });
      var top = order.slice(0, k);
      var g = softmax(top.map(function (i) { return logits[i]; }));
      var kept = top.reduce(function (p, i) { return p + all[i]; }, 0);
      var desc = [];
      rows.forEach(function (r, i) {
        var pos = top.indexOf(i);
        r.classList.toggle("off", pos < 0);
        bars[i].style.width = (all[i] * 100) + "%";
        gates[i].style.width = (pos >= 0 ? g[pos] * 100 : 0) + "%";
        vals[i].textContent = pos >= 0 ? f2(g[pos]) : "0";
      });
      top.forEach(function (i, p) { desc.push("E" + (i + 1) + " × " + f2(g[p])); });
      out.innerHTML = "<b>y = " + desc.join(" + ") + "</b> (outputs of those experts)<br>" +
        "Experts run: <b>" + k + " of " + n + "</b> (" + Math.round(100 * k / n) + "% of expert compute). " +
        "Softmax over all " + n + " then renormalising the " + k + " kept (kept mass " + f2(kept) + ") gives the same weights.";
    }
    update();
  }

  function mountBalance(root, cfg) {
    var n = cfg.n || 4, c = cfg.counts.slice(), p = cfg.probs.slice();
    root.classList.add("moe"); root.innerHTML = "";
    var head = el("div", "moe-head");
    var presets = { "uniform": [25, 25, 25, 25], "mild skew": [40, 30, 20, 10], "collapse": [94, 2, 2, 2] };
    Object.keys(presets).forEach(function (name) {
      var b = el("button", null, name);
      b.addEventListener("click", function () { c = presets[name].slice(); p = presets[name].slice(); sync(); update(); });
      head.appendChild(b);
    });
    head.appendChild(el("span", null, "sliders are raw amounts; the widget normalises them"));
    root.appendChild(head);
    root.appendChild(el("div", "moe-cols", "<span></span><span>tokens sent (→ f)</span><span>router prob (→ P)</span><span>f·P</span>"));
    var sc = [], sp = [], fp = [];
    for (var i = 0; i < n; i++) (function (i) {
      var r = el("div", "moe-bal-row");
      r.appendChild(el("span", null, "E" + (i + 1)));
      var a = el("input"); a.type = "range"; a.min = 0; a.max = 100; a.value = c[i];
      a.addEventListener("input", function () { c[i] = parseFloat(a.value); update(); });
      var b = el("input"); b.type = "range"; b.min = 0; b.max = 100; b.value = p[i];
      b.addEventListener("input", function () { p[i] = parseFloat(b.value); update(); });
      var v = el("span");
      r.appendChild(a); r.appendChild(b); r.appendChild(v);
      root.appendChild(r); sc.push(a); sp.push(b); fp.push(v);
    })(i);
    var out = el("div", "moe-out"); root.appendChild(out);
    function sync() { for (var i = 0; i < n; i++) { sc[i].value = c[i]; sp[i].value = p[i]; } }
    function update() {
      var sc_ = c.reduce(function (x, y) { return x + y; }, 0) || 1, sp_ = p.reduce(function (x, y) { return x + y; }, 0) || 1;
      var loss = 0;
      for (var i = 0; i < n; i++) { var f = c[i] / sc_, P = p[i] / sp_; fp[i].textContent = (f * P).toFixed(3); loss += f * P; }
      loss *= n;
      out.innerHTML = "Switch loss (α = 1): <span class=\"moe-loss\">" + loss.toFixed(2) + "</span> " +
        "&nbsp; N · Σ f<sub>i</sub> P<sub>i</sub>, with N = " + n + ". Uniform gives 1.00, total collapse gives " + n + ".00.";
    }
    update();
  }
  window.MoeRouter = { mount: mount, mountBalance: mountBalance };
})();
