/* ==========================================================================
   attn-cache.js — two small interactive widgets for attention-variant lessons.
   Reusable by any lesson about KV-cache size vs attention design.

   KVHeads.mount(el, { heads: 8, headDim: 128, layers: 32 })
     Buttons for the number of K/V heads (each divisor of `heads`). Shows which
     query heads share which K/V head, and the per-token cache vs MHA.

   CacheCompare.mount(el, { nh:128, dh:128, layers:60, groups:8, dc:512, dhr:64, bytes:2 })
     Editable config; bars for per-token KV-cache elements of MHA, GQA, MQA, MLA
     using the formulas from the DeepSeek-V2 paper (Table 1):
       MHA 2·nh·dh·l   GQA 2·ng·dh·l   MQA 2·dh·l   MLA (dc + dhr)·l
   ========================================================================== */
(function () {
  "use strict";
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function fmt(n) { return Math.round(n).toLocaleString("en-US"); }
  function fmtBytes(b) {
    if (b < 1024 * 1024) return (b / 1024).toFixed(1) + " KiB";
    return (b / 1048576).toFixed(2) + " MiB";
  }

  var KVHeads = {
    mount: function (root, o) {
      var H = o.heads || 8, dh = o.headDim || 128, L = o.layers || 32, bytes = o.bytes || 2;
      var g = H;
      root.classList.add("ac");
      root.innerHTML = "";
      var bar = el("div", "ac-bar");
      var groups = el("div", "ac-groups");
      var read = el("p", "ac-read");
      root.appendChild(bar); root.appendChild(groups); root.appendChild(read);
      var divisors = [];
      for (var i = H; i >= 1; i--) if (H % i === 0) divisors.push(i);
      var btns = divisors.map(function (d) {
        var b = el("button", "ac-btn", "K/V heads = " + d + (d === H ? " (MHA)" : d === 1 ? " (MQA)" : " (GQA)"));
        b.type = "button";
        b.addEventListener("click", function () { g = d; render(); });
        bar.appendChild(b);
        return b;
      });
      function render() {
        var rep = H / g;
        groups.innerHTML = "";
        for (var j = 0; j < g; j++) {
          var box = el("div", "ac-group");
          var qrow = el("div", "ac-row");
          for (var r = 0; r < rep; r++) qrow.appendChild(el("span", "ac-chip q", "q" + (j * rep + r + 1)));
          var kv = el("div", "ac-row");
          kv.appendChild(el("span", "ac-chip k", "k" + (j + 1)));
          kv.appendChild(el("span", "ac-chip v", "v" + (j + 1)));
          box.appendChild(qrow); box.appendChild(kv);
          groups.appendChild(box);
        }
        btns.forEach(function (b, i) { b.setAttribute("aria-pressed", String(divisors[i] === g)); });
        var elems = 2 * g * dh * L, mha = 2 * H * dh * L;
        read.innerHTML = H + " query heads, <b>" + g + "</b> K/V head" + (g > 1 ? "s" : "") + " → each K/V head serves <b>" + rep + "</b> query head" + (rep > 1 ? "s" : "") + ".<br>" +
          "cache per token = 2 × " + g + " × " + dh + " × " + L + " layers = <b>" + fmt(elems) + "</b> numbers = <b>" + fmtBytes(elems * bytes) + "</b> (" + bytes + " B each)<br>" +
          "vs MHA: <b>" + (100 * g / H).toFixed(g === H ? 0 : 1) + "%</b> of the cache (" + (H / g) + "× smaller)";
      }
      render();
    }
  };

  var CacheCompare = {
    mount: function (root, o) {
      var s = Object.assign({ nh: 128, dh: 128, layers: 60, groups: 8, dc: 512, dhr: 64, bytes: 2 }, o || {});
      root.classList.add("ac");
      root.innerHTML = "";
      var form = el("div", "ac-form");
      var out = el("div", "ac-cmp");
      var read = el("p", "ac-read");
      root.appendChild(form); root.appendChild(out); root.appendChild(read);
      [["nh", "query heads n_h"], ["dh", "head dim d_h"], ["layers", "layers l"], ["groups", "GQA groups n_g"], ["dc", "MLA latent d_c"], ["dhr", "RoPE key d_h^R"]]
        .forEach(function (f) {
          var lab = el("label", null, "<span>" + f[1] + "</span>");
          var inp = el("input");
          inp.type = "number"; inp.min = "1"; inp.step = "1"; inp.value = s[f[0]];
          inp.addEventListener("input", function () {
            var v = parseInt(inp.value, 10);
            if (v > 0) { s[f[0]] = v; render(); }
          });
          lab.appendChild(inp); form.appendChild(lab);
        });
      function render() {
        var rows = [
          ["MHA", 2 * s.nh * s.dh * s.layers, ""],
          ["GQA (" + s.groups + ")", 2 * s.groups * s.dh * s.layers, ""],
          ["MQA", 2 * s.dh * s.layers, ""],
          ["MLA", (s.dc + s.dhr) * s.layers, "mla"]
        ];
        var max = rows[0][1];
        rows.forEach(function (r) { max = Math.max(max, r[1]); });
        out.innerHTML = "";
        rows.forEach(function (r) {
          out.appendChild(el("span", "ac-name", r[0]));
          var track = el("div", "ac-track");
          var fill = el("div", "ac-fill " + r[2]);
          fill.style.width = "calc(" + (100 * r[1] / max).toFixed(2) + "% - 7rem)";
          track.appendChild(fill);
          track.appendChild(el("span", "ac-val", fmt(r[1]) + " · " + fmtBytes(r[1] * s.bytes)));
          out.appendChild(track);
        });
        read.innerHTML = "numbers cached <b>per token</b> (all layers), and bytes at " + s.bytes + " B each. MLA = (d_c + d_h^R) × l. MLA is <b>" +
          (rows[0][1] / rows[3][1]).toFixed(1) + "×</b> smaller than MHA and <b>" + (rows[1][1] / rows[3][1]).toFixed(1) + "×</b> smaller than GQA-" + s.groups + ".";
      }
      render();
    }
  };

  window.KVHeads = KVHeads;
  window.CacheCompare = CacheCompare;
})();
