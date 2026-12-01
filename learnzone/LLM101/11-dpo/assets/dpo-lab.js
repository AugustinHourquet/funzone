/* ==========================================================================
   dpo-lab.js — three small DPO widgets. Link ../assets/dpo-lab.css too.
     DpoLab.derive(el, [{title, html}, ...])   step-by-step reveal (Back / Next)
     DpoLab.margin(el, {beta: 0.1})            sliders: beta, chosen & rejected log-ratio
                                               -> margin, loss, gradient weight sigma(-margin)
     DpoLab.batch(el, {beta: 0.1, pairs: [{name, dw, dl}, ...]})
                                               bars of sigma(-margin) per pair + beta slider
   dw / dl = log pi_theta(y) - log pi_ref(y) for chosen / rejected (sequence level).
   ========================================================================== */
(function () {
  "use strict";
  function sig(x) { return 1 / (1 + Math.exp(-x)); }
  function el(tag, cls, html) { var n = document.createElement(tag); if (cls) n.className = cls; if (html != null) n.innerHTML = html; return n; }
  var uid = 0;
  function slider(parent, label, min, max, step, val, fmt, onchange) {
    var id = "dl" + (++uid), row = el("div", "row");
    row.innerHTML = '<label for="' + id + '">' + label + '</label><input id="' + id + '" type="range" min="' + min + '" max="' + max + '" step="' + step + '" value="' + val + '"><output></output>';
    var inp = row.querySelector("input"), out = row.querySelector("output");
    function upd() { out.textContent = fmt(+inp.value); onchange(+inp.value); }
    inp.addEventListener("input", upd); parent.appendChild(row);
    return { set: function (v) { inp.value = v; out.textContent = fmt(v); }, get: function () { return +inp.value; }, init: function () { out.textContent = fmt(+inp.value); } };
  }

  function derive(root, steps) {
    var box = el("div", "dpo-lab"), list = el("div", "steps"), ctl = el("div", "ctl");
    var back = el("button", null, "← Back"), next = el("button", null, "Next step →"), i = 1;
    ctl.appendChild(back); ctl.appendChild(next); box.appendChild(list); box.appendChild(ctl); root.appendChild(box);
    function render() {
      list.innerHTML = "";
      steps.slice(0, i).forEach(function (s, k) {
        var d = el("div", null, "<h4>" + (k + 1) + ". " + s.title + "</h4>" + s.html); list.appendChild(d);
      });
      back.disabled = i <= 1; next.disabled = i >= steps.length;
      next.textContent = i >= steps.length ? "Done" : "Next step →";
    }
    back.onclick = function () { if (i > 1) { i--; render(); } };
    next.onclick = function () { if (i < steps.length) { i++; render(); } };
    render();
  }

  function margin(root, opts) {
    opts = opts || {};
    var box = el("div", "dpo-lab"), s = {};
    var rd = el("div", "readout"), note = el("div", "note");
    function f1(v) { return (v > 0 ? "+" : "") + v.toFixed(1); }
    function calc() {
      var b = s.b.get(), dw = s.w.get(), dl = s.l.get(), m = b * (dw - dl);
      var loss = Math.log(1 + Math.exp(-m)), w = sig(-m);
      rd.innerHTML = "margin <b>" + m.toFixed(2) + "</b> &nbsp; loss <b>" + loss.toFixed(3) + "</b> &nbsp; weight σ(−margin) <b>" + w.toFixed(3) + "</b>";
      var t = "";
      if (Math.abs(m) < 1e-9) t = "Policy equals reference on this pair: margin 0, loss = log 2 = 0.693, weight 0.5.";
      else if (m < 0) t = "Wrong order: the implicit reward prefers the rejected answer. Loss is high and the weight is above 0.5, so this pair is pushed hard.";
      else if (dw < 0) t = "Margin is positive, yet the chosen answer became <em>less</em> likely than under the reference. DPO only cares about the gap, not the level.";
      else t = "Already ranked correctly: the weight shrinks towards 0, so this pair barely updates the model any more.";
      note.innerHTML = t;
    }
    s.b = slider(box, "β (strength)", 0.01, 1, 0.01, opts.beta || 0.1, function (v) { return v.toFixed(2); }, calc);
    s.w = slider(box, "Δ chosen = log π − log π_ref", -10, 10, 0.5, opts.dw || 0, f1, calc);
    s.l = slider(box, "Δ rejected", -10, 10, 0.5, opts.dl || 0, f1, calc);
    box.appendChild(rd); box.appendChild(note); root.appendChild(box);
    s.b.init(); s.w.init(); s.l.init(); calc();
  }

  function batch(root, opts) {
    var box = el("div", "dpo-lab"), rows = [], s = {};
    var note = el("div", "note");
    function calc() {
      var b = s.b.get(), ws = opts.pairs.map(function (p) { return sig(-b * (p.dw - p.dl)); });
      var mx = Math.max.apply(null, ws);
      rows.forEach(function (r, i) {
        r.bar.style.width = (ws[i] * 100).toFixed(1) + "%"; r.out.textContent = ws[i].toFixed(2);
        r.row.className = "brow" + (ws[i] === mx ? " top" : "");
      });
      var top = ws.indexOf(mx);
      note.innerHTML = "Biggest update: <b>" + opts.pairs[top].name + "</b> (weight " + mx.toFixed(2) + "). The weights are always in (0, 1); the update on log π(chosen) is −β·weight and on log π(rejected) is +β·weight.";
    }
    s.b = slider(box, "β (strength)", 0.01, 1, 0.01, opts.beta || 0.1, function (v) { return v.toFixed(2); }, calc);
    opts.pairs.forEach(function (p) {
      var row = el("div", "brow", '<span class="nm">' + p.name + '</span><div class="bar"><i></i></div><output></output>');
      box.appendChild(row); rows.push({ row: row, bar: row.querySelector("i"), out: row.querySelector("output") });
    });
    box.appendChild(note); root.appendChild(box); s.b.init(); calc();
  }

  window.DpoLab = { derive: derive, margin: margin, batch: batch };
})();
