/* ==========================================================================
   decode-grid.js — step through autoregressive decoding, with or without a
   KV cache, and see which attention work is repeated.

   Usage:
     <link rel="stylesheet" href="../assets/decode-grid.css">
     <div id="grid"></div>
     <script src="../assets/decode-grid.js"></script>
     <script>
       DecodeGrid.mount(document.getElementById("grid"), {
         tokens: ["The", "cat", "sat", "on", "the", "mat"],
         mode: "nocache",           // or "cache"
         prefill: 3                 // optional: first 3 tokens are the prompt,
       });                          // processed in one parallel prefill step
     </script>

   Model: at step t the sequence holds t tokens and the model computes the
   output for the last one (which predicts token t+1).
     - rows    = queries   (token i asking "what should I attend to?")
     - columns = keys/values (token j being attended to)
     - cells above the diagonal are hidden by the causal mask
   ========================================================================== */
(function () {
  "use strict";

  function h(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function mount(root, opts) {
    var tokens = opts.tokens;
    var N = tokens.length;
    var minT = Math.max(1, opts.prefill || 1);       // first step shown
    var state = { t: Math.max(opts.start || minT, minT), mode: opts.mode || "nocache" };
    root.classList.add("dg");
    root.innerHTML = "";

    // ---- controls ----
    var bar = h("div", "dg-bar");
    var modeWrap = h("div", "dg-mode");
    modeWrap.setAttribute("role", "radiogroup");
    var modes = [["nocache", "No cache"], ["cache", "KV cache"]];
    var modeBtns = modes.map(function (m) {
      var b = h("button", "dg-btn", m[1]);
      b.type = "button";
      b.setAttribute("role", "radio");
      b.addEventListener("click", function () { state.mode = m[0]; render(); });
      modeWrap.appendChild(b);
      return b;
    });
    var stepWrap = h("div", "dg-step");
    var prev = h("button", "dg-btn", "◀"); prev.type = "button"; prev.setAttribute("aria-label", "Previous step");
    var next = h("button", "dg-btn", "▶"); next.type = "button"; next.setAttribute("aria-label", "Next step");
    var stepLabel = h("span", "dg-steplabel");
    prev.addEventListener("click", function () { if (state.t > minT) { state.t--; render(); } });
    next.addEventListener("click", function () { if (state.t < N) { state.t++; render(); } });
    stepWrap.appendChild(prev); stepWrap.appendChild(stepLabel); stepWrap.appendChild(next);
    bar.appendChild(modeWrap); bar.appendChild(stepWrap);
    root.appendChild(bar);

    // ---- grid ----
    var grid = h("div", "dg-grid");
    grid.style.gridTemplateColumns = "auto repeat(" + N + ", minmax(0, 1fr))";
    root.appendChild(grid);

    // ---- counters + narration ----
    var stats = h("div", "dg-stats");
    root.appendChild(stats);
    var narration = h("p", "dg-narration");
    narration.setAttribute("aria-live", "polite");
    root.appendChild(narration);

    var legend = h("div", "dg-legend");
    legend.innerHTML =
      '<span><i class="sw sw-now"></i>computed this step</span>' +
      '<span><i class="sw sw-cached"></i>read from cache</span>' +
      '<span><i class="sw sw-old"></i>computed earlier, never needed again</span>' +
      '<span><i class="sw sw-mask"></i>hidden by causal mask</span>';
    root.appendChild(legend);

    function render() {
      var t = state.t;
      var isPrefill = state.mode === "cache" && minT > 1 && t === minT;
      // during the prefill step every prompt row is computed, exactly like "no cache"
      var cache = state.mode === "cache" && !isPrefill;
      modeBtns.forEach(function (b, i) {
        var on = modes[i][0] === state.mode;
        b.classList.toggle("on", on);
        b.setAttribute("aria-checked", on ? "true" : "false");
      });
      prev.disabled = t <= minT;
      next.disabled = t >= N;
      if (state.mode === "cache" && minT > 1) {
        stepLabel.textContent = isPrefill ? "prefill" : "decode " + (t - minT);
      } else {
        stepLabel.textContent = "step " + t + " / " + N;
      }

      grid.innerHTML = "";
      // header row: corner + one column per token, with its K/V chip
      var corner = h("div", "dg-corner", "q ↓  k,v →");
      grid.appendChild(corner);
      for (var j = 1; j <= N; j++) {
        var col = h("div", "dg-colhead");
        col.appendChild(h("span", "dg-tok", tokens[j - 1]));
        var kv = h("span", "dg-chip kv", "k,v");
        if (j > t) kv.classList.add("absent");
        else if (!cache || j === t) kv.classList.add("now");
        else kv.classList.add("cached");
        col.appendChild(kv);
        if (j > t) col.classList.add("future");
        grid.appendChild(col);
      }
      // body rows
      for (var i = 1; i <= N; i++) {
        var rowHead = h("div", "dg-rowhead");
        var qchip = h("span", "dg-chip qc", "q");
        rowHead.appendChild(qchip);
        rowHead.appendChild(h("span", "dg-tok", tokens[i - 1]));
        if (i > t) { rowHead.classList.add("future"); qchip.classList.add("absent"); }
        else if (cache && i < t) qchip.classList.add("old");
        else qchip.classList.add("now");
        grid.appendChild(rowHead);

        for (var c = 1; c <= N; c++) {
          var cell = h("div", "dg-cell");
          if (i > t || c > t) cell.classList.add("future");
          else if (c > i) cell.classList.add("mask");
          else if (!cache || i === t) cell.classList.add(cache && c < t ? "now-cached" : "now");
          else cell.classList.add("old");
          if (i === t && c <= t) cell.classList.add("current-row");
          grid.appendChild(cell);
        }
      }

      // counters
      var kvThisStep = cache ? 1 : t;
      var scoresThisStep = cache ? t : (t * (t + 1)) / 2;
      // no-cache total: steps minT..t each re-project the whole prefix
      var kvTotalNo = (t * (t + 1) - (minT - 1) * minT) / 2, kvTotalCache = t;
      var cacheModeTotal = state.mode === "cache";
      stats.innerHTML =
        '<div><span class="n">' + kvThisStep + '</span><span class="l">k,v projections this step</span></div>' +
        '<div><span class="n">' + scoresThisStep + '</span><span class="l">attention scores this step</span></div>' +
        '<div><span class="n">' + (cacheModeTotal ? kvTotalCache : kvTotalNo) + '</span><span class="l">k,v projections so far' +
        ' <em>(' + (cacheModeTotal ? "no cache would be " + kvTotalNo : "with a cache: " + kvTotalCache) + ")</em></span></div>";

      var nextTok = t < N ? "“" + tokens[t] + "”" : "the next token";
      if (isPrefill) {
        narration.innerHTML = "<b>Prefill:</b> all " + t + " prompt tokens go through in one parallel pass. Every row is computed, the causal mask (hatched) stops each prompt token from seeing later ones, and all " + t +
          " k,v pairs are written to the cache. Only the bottom row’s output is needed: it predicts the first new token, " + nextTok + ".";
        return;
      }
      narration.innerHTML = cache
        ? "Step " + t + ": only <b>“" + tokens[t - 1] + "”</b> is new. Project its q, k, v once, append k,v to the cache, and score its query against all " + t +
          " cached keys. Rows above it were finished at earlier steps and are never read again. The output predicts " + nextTok + "."
        : "Step " + t + ": without a cache the model re-runs the whole sequence, re-projecting all " + t + " tokens and recomputing every row, even though only the bottom row (<b>“" +
          tokens[t - 1] + "”</b>) is used to predict " + nextTok + ".";
    }

    render();
    return { setStep: function (s) { state.t = Math.max(1, Math.min(N, s)); render(); },
             setMode: function (m) { state.mode = m; render(); } };
  }

  window.DecodeGrid = { mount: mount };
})();
