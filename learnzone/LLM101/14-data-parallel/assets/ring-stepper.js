/* ==========================================================================
   ring-stepper.js: step-through ring all-reduce (reduce-scatter + all-gather).
   Reusable: any lesson on collectives (all-reduce, FSDP, tensor parallelism).

   Usage:
     <link rel="stylesheet" href="../assets/ring-stepper.css">
     <div id="ring"></div>
     <script src="../assets/ring-stepper.js"></script>
     <script>RingStepper.mount(document.getElementById("ring"), { n: 4 });</script>

   Worker i holds N chunks. Cell text lists which workers' contributions
   (A, B, C, ...) have been summed into that chunk on that worker.
   Worker i sends to worker (i + 1) % N.
   ========================================================================== */
(function () {
  "use strict";

  function build(n) {
    var L = "ABCDEFGHIJKLMNOP";
    var cur = [];
    for (var i = 0; i < n; i++) { cur.push([]); for (var c = 0; c < n; c++) cur[i].push([L[i]]); }
    var snap = function () { return cur.map(function (r) { return r.map(function (x) { return x.slice(); }); }); };
    var steps = [{ phase: "Start", text: "Every worker holds its own N chunks (cell = whose data is in it). Goal: every worker ends with every chunk summed over all workers.", grid: snap(), send: [], recv: [], sent: 0 }];
    var sent = 0, s, i, c;
    for (s = 0; s < n - 1; s++) {
      var msgs = [];
      for (i = 0; i < n; i++) msgs.push({ from: i, to: (i + 1) % n, ch: ((i - s) % n + n) % n });
      msgs.forEach(function (m) { m.data = cur[m.from][m.ch].slice(); });
      msgs.forEach(function (m) { cur[m.to][m.ch] = cur[m.to][m.ch].concat(m.data).sort(); });
      sent += 1;
      steps.push({ phase: "Reduce-scatter " + (s + 1) + "/" + (n - 1), text: "Each worker i sends chunk (i − " + s + ") mod " + n + " to worker i+1, which adds it to its own copy. Dashed = sent, outlined = received and summed.", grid: snap(), send: msgs.map(function (m) { return [m.from, m.ch]; }), recv: msgs.map(function (m) { return [m.to, m.ch]; }), sent: sent });
    }
    for (s = 0; s < n - 1; s++) {
      var g = [];
      for (i = 0; i < n; i++) g.push({ from: i, to: (i + 1) % n, ch: (((i + 1 - s) % n) + n) % n });
      g.forEach(function (m) { m.data = cur[m.from][m.ch].slice(); });
      g.forEach(function (m) { cur[m.to][m.ch] = m.data; });
      sent += 1;
      steps.push({ phase: "All-gather " + (s + 1) + "/" + (n - 1), text: "Each worker i sends a finished chunk (i + 1 − " + s + ") mod " + n + " to worker i+1, which overwrites its copy. No adding now, just copying.", grid: snap(), send: g.map(function (m) { return [m.from, m.ch]; }), recv: g.map(function (m) { return [m.to, m.ch]; }), sent: sent });
    }
    return steps;
  }

  function mount(root, cfg) {
    var n = (cfg && cfg.n) || 4;
    var steps = build(n), idx = 0;
    root.classList.add("ring");
    root.innerHTML = "";
    function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
    var controls = el("div", "ring-controls");
    var prev = el("button", null, "◀ back"), next = el("button", null, "next ▶"), reset = el("button", null, "reset");
    var phase = el("span", "ring-phase");
    controls.append(prev, next, reset, phase);
    var cap = el("p", "ring-caption");
    var grid = el("div", "ring-grid");
    grid.style.gridTemplateColumns = "4.2rem repeat(" + n + ", 1fr)";
    var tally = el("p", "ring-tally");
    root.append(controls, cap, grid, tally);

    function has(list, i, c) { return list.some(function (p) { return p[0] === i && p[1] === c; }); }
    function render() {
      var st = steps[idx];
      phase.textContent = st.phase;
      cap.textContent = st.text;
      grid.innerHTML = "";
      grid.append(el("div", "ring-head", ""));
      for (var c = 0; c < n; c++) grid.append(el("div", "ring-head", "chunk " + c));
      for (var i = 0; i < n; i++) {
        grid.append(el("div", "ring-w", "worker " + i));
        for (c = 0; c < n; c++) {
          var cell = st.grid[i][c];
          var cls = "ring-cell" + (cell.length === n ? " done" : cell.length > 1 ? " partial" : "");
          if (has(st.recv, i, c)) cls += " recv";
          grid.append(el("div", cls, cell.join("")));
        }
      }
      // mark senders after build (dashed border) using previous state positions
      if (st.send.length) {
        var cells = grid.querySelectorAll(".ring-cell");
        st.send.forEach(function (p) { /* sender chunk keeps its value; show dashed on sender cell */ cells[p[0] * n + p[1]].classList.add("send"); });
      }
      tally.textContent = "Chunks sent per worker so far: " + st.sent + " of " + (2 * (n - 1)) + "  (each chunk is 1/" + n + " of the buffer, so " + st.sent + "/" + n + " of the buffer; total 2(N−1)/N = " + (2 * (n - 1)) + "/" + n + ")";
      prev.disabled = idx === 0; next.disabled = idx === steps.length - 1;
    }
    prev.onclick = function () { if (idx > 0) { idx--; render(); } };
    next.onclick = function () { if (idx < steps.length - 1) { idx++; render(); } };
    reset.onclick = function () { idx = 0; render(); };
    render();
  }

  window.RingStepper = { mount: mount, build: build };
})();
