/* ==========================================================================
   rag-viz.js: two small widgets for the RAG course. Pair with rag-viz.css.

   Chunker.mount(root, {
     words: ["a","b",...],      // the text, one string per word
     size: 12, overlap: 3,      // initial slider values
     key: [14, 21]              // optional: word range [from, to) holding "the answer"
   })
   Shows one row per chunk (blue = new words, amber = words repeated from the
   previous chunk) and whether any single chunk contains the whole key span.

   Fusion.mount(root, {
     lists: { "BM25": ["A","B","C"], "Dense": ["B","C","D"] },   // best first
     k: 60                       // initial RRF constant
   })
   Shows the input rankings and the fused ranking with scores 1/(k + rank).
   ========================================================================== */
(function () {
  "use strict";

  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function slider(label, min, max, value, onInput) {
    var wrap = el("label"), out = el("b", null, String(value));
    var input = document.createElement("input");
    input.type = "range"; input.min = min; input.max = max; input.value = value;
    input.addEventListener("input", function () { out.textContent = input.value; onInput(+input.value); });
    wrap.appendChild(document.createTextNode(label + " "));
    wrap.appendChild(input); wrap.appendChild(out);
    return { wrap: wrap, input: input, out: out };
  }

  /* ---------------- Chunker ---------------- */
  function chunkRanges(n, size, overlap) {
    var stride = Math.max(1, size - overlap), out = [];
    for (var s = 0; s < n; s += stride) {
      out.push([s, Math.min(s + size, n)]);
      if (s + size >= n) break;
    }
    return out;
  }

  var Chunker = {
    mount: function (root, cfg) {
      var words = cfg.words, n = words.length, key = cfg.key || null;
      var size = cfg.size || 12, overlap = cfg.overlap || 0;
      root.classList.add("rv"); root.innerHTML = "";

      var controls = el("div", "rv-controls");
      var sSize = slider("chunk size", 4, 30, size, function (v) { size = v; fixOverlap(); draw(); });
      var sOv = slider("overlap", 0, 12, overlap, function (v) { overlap = v; fixOverlap(); draw(); });
      controls.appendChild(sSize.wrap); controls.appendChild(sOv.wrap);
      var rows = el("div", "rv-rows"), legend = el("div", "rv-legend"), stats = el("div", "rv-stats"), text = el("div", "rv-text");
      legend.innerHTML = '<i style="background:var(--k)"></i>new words<i style="background:var(--q)"></i>repeated from previous chunk' +
        (key ? '<i style="outline:1.5px solid var(--accent);background:var(--rule)"></i>the sentence holding the answer' : "");
      [controls, rows, legend, stats, text].forEach(function (x) { root.appendChild(x); });

      function fixOverlap() {            // overlap must stay below size
        if (overlap >= size) { overlap = size - 1; sOv.input.value = overlap; sOv.out.textContent = overlap; }
      }
      function draw() {
        var ranges = chunkRanges(n, size, overlap), stored = 0, whole = false;
        rows.innerHTML = "";
        ranges.forEach(function (r, i) {
          stored += r[1] - r[0];
          if (key && r[0] <= key[0] && r[1] >= key[1]) whole = true;
          var row = el("div", "rv-row"), cells = el("div", "rv-cells");
          row.appendChild(el("span", "lab", "chunk " + (i + 1)));
          for (var w = 0; w < n; w++) {
            var c = el("span", "rv-cell");
            if (w >= r[0] && w < r[1]) c.classList.add(i > 0 && w < ranges[i - 1][1] ? "ov" : "in");
            if (key && w >= key[0] && w < key[1]) c.classList.add("key");
            c.title = words[w];
            cells.appendChild(c);
          }
          row.appendChild(cells); rows.appendChild(row);
        });
        var msg = key ? (whole ? '<span class="good">answer sentence intact in one chunk</span>'
                               : '<span class="bad">answer sentence split across chunks</span>') : "";
        stats.innerHTML = ranges.length + " chunks · " + stored + " words stored for " + n + " words of text (" +
          (stored / n).toFixed(2) + "× storage)" + (msg ? " · " + msg : "");
        text.innerHTML = words.map(function (w, i) {
          return '<span class="w' + (key && i >= key[0] && i < key[1] ? " key" : "") + '">' + w + "</span>";
        }).join(" ");
      }
      draw();
    }
  };

  /* ---------------- Fusion ---------------- */
  var Fusion = {
    mount: function (root, cfg) {
      var names = Object.keys(cfg.lists), k = cfg.k == null ? 60 : cfg.k;
      root.classList.add("rv"); root.innerHTML = "";
      var controls = el("div", "rv-controls");
      var sK = slider("k", 0, 100, k, function (v) { k = v; draw(); });
      controls.appendChild(sK.wrap);
      var cols = el("div", "rv-cols"), stats = el("div", "rv-stats");
      root.appendChild(controls); root.appendChild(cols); root.appendChild(stats);

      function draw() {
        var scores = {};
        names.forEach(function (nm) {
          cfg.lists[nm].forEach(function (id, i) { scores[id] = (scores[id] || 0) + 1 / (k + i + 1); });
        });
        var fused = Object.keys(scores).map(function (id) { return [id, scores[id]]; })
          .sort(function (a, b) { return b[1] - a[1] || (a[0] < b[0] ? -1 : 1); });
        cols.innerHTML = "";
        names.forEach(function (nm) {
          var col = el("div", "rv-col", "<h4>" + nm + "</h4>");
          cfg.lists[nm].forEach(function (id, i) { col.appendChild(el("div", "rv-item", "<span>" + id + '</span><span class="n">rank ' + (i + 1) + "</span>")); });
          cols.appendChild(col);
        });
        var out = el("div", "rv-col", "<h4>Fused (RRF)</h4>"), max = fused[0][1];
        fused.forEach(function (p, i) {
          out.appendChild(el("div", "rv-item" + (i === 0 ? " top" : ""), "<span>" + p[0] + '</span><span class="n">' + p[1].toFixed(4) + "</span>"));
          var bar = el("div", "rv-bar"); bar.style.width = (p[1] / max * 100) + "%"; out.appendChild(bar);
        });
        cols.appendChild(out);
        stats.textContent = "score(d) = Σ 1 / (k + rank(d)) over the lists, with k = " + k +
          (k === 60 ? " (the constant from Cormack et al.)" : "");
      }
      draw();
    }
  };

  window.Chunker = Chunker;
  window.Fusion = Fusion;
})();
