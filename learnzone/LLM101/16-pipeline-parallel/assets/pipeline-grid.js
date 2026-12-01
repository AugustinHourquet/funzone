/* ==========================================================================
   pipeline-grid.js — interactive pipeline-parallel schedule visualiser.

   Usage:
     <link rel="stylesheet" href="../assets/pipeline-grid.css">
     <div id="pp"></div>
     <script src="../assets/pipeline-grid.js"></script>
     <script>
       PipelineGrid.mount(document.getElementById("pp"), {
         p: 4, m: 4,                       // stages (devices), micro-batches
         schedule: "gpipe",                // "naive" | "gpipe" | "1f1b"
         schedules: ["naive", "gpipe"],    // which buttons to offer
         maxP: 8, maxM: 16                 // slider limits
       });
     </script>

   Model (same as the Python exercises):
     - one cell = one time slot; a forward and a backward each take 1 slot
       (the bubble FRACTION is the same if backward takes 2 slots)
     - a stage runs the ops of its own list in order, as soon as the op it
       depends on has finished on the neighbouring stage
     - F(i,s) needs F(i,s-1); B(i,s) needs B(i,s+1); B(i,last) needs F(i,last)
     - "in flight" at a stage = forwards done minus backwards done
       (activations that must still be stored)
   Encoding: +(i+1) = forward of micro-batch i, -(i+1) = backward, 0 = idle.
   Exposes PipelineGrid.build(schedule, p, m) -> {grid, stats} for reuse.
   ========================================================================== */
(function () {
  "use strict";

  function orders(schedule, p, m) {
    var out = [], s, i;
    for (s = 0; s < p; s++) {
      var ops = [];
      if (schedule === "1f1b") {
        var warm = Math.min(p - s - 1, m), f = 0, b = 0;
        for (i = 0; i < warm; i++) ops.push(++f);
        while (f < m) { ops.push(++f); ops.push(-(++b)); }
        while (b < m) ops.push(-(++b));
      } else {
        for (i = 1; i <= m; i++) ops.push(i);
        for (i = 1; i <= m; i++) ops.push(-i);
      }
      out.push(ops);
    }
    return out;
  }

  function simulate(ord, p, m) {
    var doneF = [], doneB = [], pos = [], rows = [], s, t = 0, left = 2 * p * m;
    for (s = 0; s < p; s++) { doneF.push({}); doneB.push({}); pos.push(0); rows.push([]); }
    while (left > 0 && t < 10000) {
      var pick = [];
      for (s = 0; s < p; s++) {
        var op = ord[s][pos[s]], ok = false;
        if (op !== undefined) {
          var i = Math.abs(op);
          if (op > 0) ok = s === 0 || doneF[s - 1][i] !== undefined;
          else ok = s === p - 1 ? doneF[s][i] !== undefined : doneB[s + 1][i] !== undefined;
        }
        pick.push(ok ? op : 0);
      }
      for (s = 0; s < p; s++) {
        rows[s].push(pick[s]);
        if (pick[s] > 0) doneF[s][pick[s]] = t;
        if (pick[s] < 0) doneB[s][-pick[s]] = t;
        if (pick[s] !== 0) { pos[s]++; left--; }
      }
      t++;
    }
    return rows;
  }

  function build(schedule, p, m) {
    if (schedule === "naive") m = 1;
    var grid = simulate(orders(schedule, p, m), p, m);
    var T = grid[0].length, busy = 0, peak = [], inflight = [], s, t;
    for (s = 0; s < p; s++) {
      var cur = 0, pk = 0, row = [];
      for (t = 0; t < T; t++) {
        var v = grid[s][t];
        if (v > 0) cur++;
        if (v !== 0) busy++;
        row.push(cur);          // in flight after slot t's forward, before its backward
        if (v < 0) cur--;
        pk = Math.max(pk, row[t]);
      }
      peak.push(pk); inflight.push(row);
    }
    return { grid: grid, p: p, m: m, T: T, busy: busy, total: p * T,
             bubble: 1 - busy / (p * T), peak: peak, inflight: inflight };
  }

  function h(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  var LABEL = { naive: "Naive (m = 1)", gpipe: "GPipe", "1f1b": "1F1B" };

  function mount(root, opts) {
    var maxP = opts.maxP || 8, maxM = opts.maxM || 16;
    var offered = opts.schedules || ["naive", "gpipe"];
    var st = { p: opts.p || 4, m: opts.m || 4, sched: opts.schedule || offered[0], cursor: -1 };
    root.classList.add("pp");

    var bar = h("div", "pp-bar");
    var modeBox = h("div", "pp-mode");
    var btns = {};
    offered.forEach(function (k) {
      var b = h("button", "pp-btn", LABEL[k]); b.type = "button";
      b.onclick = function () { st.sched = k; render(); };
      btns[k] = b; modeBox.appendChild(b);
    });
    if (offered.length > 1) bar.appendChild(modeBox);

    function slider(label, key, max) {
      var w = h("label", "pp-slider");
      var out = h("b", null, "");
      var r = h("input"); r.type = "range"; r.min = 2; r.max = max; r.value = st[key];
      if (key === "m") r.min = 1;
      r.oninput = function () { st[key] = +r.value; st.cursor = -1; render(); };
      w.appendChild(document.createTextNode(label + " = ")); w.appendChild(out); w.appendChild(r);
      w._out = out; w._r = r;
      return w;
    }
    var sp = slider("stages p", "p", maxP), sm = slider("micro-batches m", "m", maxM);
    bar.appendChild(sp); bar.appendChild(sm);
    root.appendChild(bar);

    var scroll = h("div", "pp-scroll"), gridEl = h("div", "pp-grid");
    scroll.appendChild(gridEl); root.appendChild(scroll);

    var curWrap = h("label", "pp-cursor", "time cursor ");
    var cur = h("input"); cur.type = "range"; cur.min = -1; cur.value = -1;
    cur.oninput = function () { st.cursor = +cur.value; render(); };
    curWrap.appendChild(cur);
    root.appendChild(curWrap);

    var stats = h("p", "pp-stats"); stats.setAttribute("aria-live", "polite");
    root.appendChild(stats);

    function render() {
      var r = build(st.sched, st.p, st.m), p = r.p, T = r.T, s, t;
      Object.keys(btns).forEach(function (k) { btns[k].classList.toggle("on", k === st.sched); });
      sm.style.display = st.sched === "naive" ? "none" : "";
      sp._out.textContent = st.p; sp._r.value = st.p;
      sm._out.textContent = st.m; sm._r.value = st.m;
      cur.max = T - 1; if (st.cursor > T - 1) st.cursor = T - 1; cur.value = st.cursor;
      gridEl.innerHTML = "";
      gridEl.style.gridTemplateColumns = "3.6rem repeat(" + T + ", minmax(1.45rem, 1fr)) 5.2rem";
      gridEl.appendChild(h("div", "pp-corner", "time →"));
      for (t = 0; t < T; t++) gridEl.appendChild(h("div", "pp-tick", String(t + 1)));
      gridEl.appendChild(h("div", "pp-corner", st.cursor >= 0 ? "in flight" : "peak"));
      for (s = 0; s < p; s++) {
        gridEl.appendChild(h("div", "pp-rowhead", "GPU " + (s + 1)));
        for (t = 0; t < T; t++) {
          var v = r.grid[s][t], c = h("div", "pp-cell");
          if (v === 0) { c.classList.add("idle"); }
          else {
            var mb = Math.abs(v);
            c.classList.add(v > 0 ? "fwd" : "bwd");
            c.style.setProperty("--h", String(((mb - 1) * 47 + 20) % 360));
            c.dataset.mb = mb;
            c.textContent = (v > 0 ? "F" : "B") + mb;
            c.title = (v > 0 ? "forward" : "backward") + " of micro-batch " + mb;
          }
          if (t === st.cursor) c.classList.add("cur");
          gridEl.appendChild(c);
        }
        var val = st.cursor >= 0 ? r.inflight[s][st.cursor] : r.peak[s];
        var tail = h("div", "pp-peak", String(val));
        gridEl.appendChild(tail);
      }
      var pct = function (x) { return (100 * x).toFixed(1) + "%"; };
      var idle = r.total - r.busy;
      stats.innerHTML = "<b>" + T + "</b> time slots × " + p + " GPUs = " + r.total + " cells; <b>" + idle +
        "</b> idle. Bubble fraction = " + idle + "/" + r.total + " = <b>" + pct(r.bubble) + "</b>. " +
        "Formula (<var>p</var>−1)/(<var>m</var>+<var>p</var>−1) = " + (p - 1) + "/" + (r.m + p - 1) + " = " +
        pct((p - 1) / (r.m + p - 1)) + ". Peak activations stored on one GPU: <b>" + Math.max.apply(null, r.peak) +
        "</b> micro-batches.";
    }

    gridEl.addEventListener("mouseover", function (e) {
      var mb = e.target.dataset && e.target.dataset.mb;
      gridEl.querySelectorAll(".pp-cell").forEach(function (c) {
        c.classList.toggle("dim", !!mb && c.dataset.mb !== mb);
      });
    });
    gridEl.addEventListener("mouseleave", function () {
      gridEl.querySelectorAll(".dim").forEach(function (c) { c.classList.remove("dim"); });
    });
    render();
  }

  window.PipelineGrid = { mount: mount, build: build };
})();
