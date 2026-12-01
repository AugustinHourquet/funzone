/* ==========================================================================
   tp-split.js: two small widgets for the tensor-parallel course.

   TPSplit.mount(el, {n: 2, mode: "column"|"row"})
     Splits a tiny 2x4 @ 4x4 matmul across n simulated devices and shows what
     each device holds, computes, and what has to be communicated.

   TPComm.mount(el, {})
     Communication calculator: size of one tensor-parallel all-reduce and the
     per-GPU ring traffic per layer / per model.

   Needs: course.css (variables) and tp-split.css.
   ========================================================================== */
(function () {
  "use strict";

  function h(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function matmul(A, B) {
    return A.map(function (row) {
      return B[0].map(function (_, j) {
        return row.reduce(function (s, a, k) { return s + a * B[k][j]; }, 0);
      });
    });
  }
  function add(A, B) { return A.map(function (r, i) { return r.map(function (v, j) { return v + B[i][j]; }); }); }
  function cols(M, a, b) { return M.map(function (r) { return r.slice(a, b); }); }
  function rows(M, a, b) { return M.slice(a, b); }

  function grid(M, cellClass) {
    var g = h("div", "tp-grid");
    g.style.gridTemplateColumns = "repeat(" + M[0].length + ", auto)";
    M.forEach(function (r, i) {
      r.forEach(function (v, j) {
        var c = cellClass ? cellClass(i, j) : "";
        g.appendChild(h("div", "tp-cell " + c, String(v)));
      });
    });
    return g;
  }
  function block(title, node) {
    var b = h("div", "tp-block");
    b.appendChild(h("div", "tp-title", title));
    b.appendChild(node);
    return b;
  }
  function btnGroup(label, options, current, onPick) {
    var wrap = h("span");
    wrap.appendChild(h("label", null, label));
    options.forEach(function (o) {
      var b = h("button", "tp-btn", o.label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(o.value === current));
      b.addEventListener("click", function () { onPick(o.value); });
      wrap.appendChild(b);
    });
    return wrap;
  }

  // ---------------------------------------------------------------- TPSplit
  var X = [[1, 2, 0, 1], [0, 1, 3, 1]];                                   // (2, 4)
  var W = [[1, 0, 2, 1], [0, 1, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]];        // (4, 4)

  var TPSplit = {
    mount: function (root, cfg) {
      var state = { n: (cfg && cfg.n) || 2, mode: (cfg && cfg.mode) || "column" };
      function render() {
        root.innerHTML = "";
        root.classList.add("tp-widget");
        var ctl = h("div", "tp-controls");
        ctl.appendChild(btnGroup("split W by", [{ label: "columns", value: "column" }, { label: "rows", value: "row" }],
          state.mode, function (v) { state.mode = v; render(); }));
        ctl.appendChild(btnGroup("devices", [{ label: "2", value: 2 }, { label: "4", value: 4 }],
          state.n, function (v) { state.n = v; render(); }));
        root.appendChild(ctl);

        var n = state.n, step = 4 / n, col = state.mode === "column";
        var xCls = function (i, j) { return col ? "" : "tp-d" + Math.floor(j / step); };
        var wCls = function (i, j) { return "tp-d" + Math.floor((col ? j : i) / step); };
        var r1 = h("div", "tp-row");
        r1.appendChild(block("X  (2×4)  " + (col ? "copied to every device" : "split by columns"), grid(X, xCls)));
        r1.appendChild(block("W  (4×4)  " + (col ? "split by columns" : "split by rows"), grid(W, wCls)));
        root.appendChild(r1);

        var r2 = h("div", "tp-row");
        var parts = [];
        for (var d = 0; d < n; d++) {
          var a = d * step, b = (d + 1) * step;
          var part = col ? matmul(X, cols(W, a, b)) : matmul(cols(X, a, b), rows(W, a, b));
          parts.push(part);
          var shape = part.length + "×" + part[0].length;
          r2.appendChild(block("device " + d + " computes " + shape, grid(part, function () { return "tp-d" + d; })));
        }
        root.appendChild(r2);

        var Y = matmul(X, W), out, note;
        if (col) {
          out = parts.reduce(function (acc, p) { return acc.map(function (r, i) { return r.concat(p[i]); }); },
            parts[0].map(function () { return []; }));
          note = "Each device owns a slice of the output columns. <b>Concatenate</b>: no summing, no all-reduce needed, and a following elementwise op (GeLU) can run on the slice as is.";
        } else {
          out = parts.reduce(add);
          note = "Every device holds a <b>full-size partial sum</b> (2×4). The true output is their sum, which needs an <b>all-reduce</b> of 2×4 = 8 numbers.";
        }
        var ok = JSON.stringify(out) === JSON.stringify(Y);
        var r3 = h("div", "tp-row");
        r3.appendChild(block(col ? "Y = concat of slices" : "Y = sum of partials", grid(out)));
        var verdict = h("div", "tp-note", note + "<br><span class=\"tp-ok\">" + (ok ? "equals X·W ✓" : "MISMATCH") + "</span>");
        r3.appendChild(verdict);
        root.appendChild(r3);
      }
      render();
    }
  };

  // ----------------------------------------------------------------- TPComm
  function fmt(bytes) {
    var u = ["B", "KiB", "MiB", "GiB", "TiB"], i = 0;
    while (bytes >= 1024 && i < u.length - 1) { bytes /= 1024; i++; }
    return (bytes >= 100 ? bytes.toFixed(0) : bytes.toFixed(1)) + " " + u[i];
  }
  var PRESETS = {
    train:   { label: "Train step", b: 1, s: 4096, passes: "fwd+bwd" },
    prefill: { label: "Prefill 4k", b: 1, s: 4096, passes: "fwd" },
    decode:  { label: "Decode step", b: 1, s: 1, passes: "fwd" }
  };
  var TPComm = {
    mount: function (root) {
      root.classList.add("tp-widget");
      var st = { b: 1, s: 4096, hid: 4096, t: 8, bytes: 2, L: 32, passes: "fwd+bwd" };
      function num(label, key, w) {
        var l = h("label", null, label);
        var i = h("input"); i.type = "number"; i.min = 1; i.value = st[key];
        if (w) i.style.width = w;
        i.addEventListener("input", function () { st[key] = Math.max(1, +i.value || 1); calc(); });
        l.appendChild(i); return l;
      }
      var ctl = h("div", "tp-controls");
      var pre = h("span"); pre.appendChild(h("label", null, "preset"));
      Object.keys(PRESETS).forEach(function (k) {
        var b = h("button", "tp-btn", PRESETS[k].label); b.type = "button";
        b.addEventListener("click", function () {
          st.b = PRESETS[k].b; st.s = PRESETS[k].s; st.passes = PRESETS[k].passes;
          inputs.b.value = st.b; inputs.s.value = st.s; calc();
        });
        pre.appendChild(b);
      });
      ctl.appendChild(pre); root.appendChild(ctl);
      var c2 = h("div", "tp-controls"), inputs = {};
      [["batch b", "b", "4.5rem"], ["seq s", "s", "5rem"], ["hidden h", "hid", "5rem"], ["layers", "L", "4rem"]].forEach(function (a) {
        var l = num(a[0], a[1], a[2]); inputs[a[1]] = l.querySelector("input"); c2.appendChild(l);
      });
      var sel = h("label", null, "TP degree t");
      var tsel = h("select");
      [2, 4, 8, 16].forEach(function (v) { var o = h("option", null, String(v)); o.value = v; if (v === st.t) o.selected = true; tsel.appendChild(o); });
      tsel.addEventListener("change", function () { st.t = +tsel.value; calc(); });
      sel.appendChild(tsel); c2.appendChild(sel);
      var bsel = h("label", null, "bytes/number"); var bs = h("select");
      [["2 (fp16/bf16)", 2], ["4 (fp32)", 4], ["1 (fp8)", 1]].forEach(function (a) { var o = h("option", null, a[0]); o.value = a[1]; if (a[1] === 2) o.selected = true; bs.appendChild(o); });
      bs.addEventListener("change", function () { st.bytes = +bs.value; calc(); });
      bsel.appendChild(bs); c2.appendChild(bsel);
      root.appendChild(c2);
      var out = h("table", "tp-out"); root.appendChild(out);
      var note = h("p", "tp-note"); root.appendChild(note);
      function calc() {
        var msg = st.b * st.s * st.hid * st.bytes;                 // one all-reduce tensor
        var ring = 2 * (st.t - 1) / st.t * msg;                    // per-GPU traffic, ring all-reduce
        var per = st.passes === "fwd" ? 2 : 4;                     // all-reduces per layer
        out.innerHTML =
          "<tr><td>Tensor per all-reduce (b·s·h·bytes)</td><td>" + fmt(msg) + "</td></tr>" +
          "<tr><td>Ring traffic per GPU per all-reduce, 2(t−1)/t × size</td><td>" + fmt(ring) + "</td></tr>" +
          "<tr><td>All-reduces per layer (" + st.passes + ")</td><td>" + per + "</td></tr>" +
          "<tr><td>Per GPU per layer</td><td>" + fmt(per * ring) + "</td></tr>" +
          "<tr><td>Per GPU, whole model (" + st.L + " layers)</td><td>" + fmt(per * ring * st.L) + "</td></tr>";
        note.innerHTML = "Counts only the attention and MLP all-reduces of a plain Megatron layer. Embedding, loss and sequence parallelism are ignored.";
      }
      calc();
    }
  };

  window.TPSplit = TPSplit;
  window.TPComm = TPComm;
})();
