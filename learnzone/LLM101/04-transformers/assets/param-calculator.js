/* ==========================================================================
   param-calculator.js: parameters per block, total parameters, training FLOPs (6ND) and
   decode FLOPs per token (2N) for a decoder-only transformer config. Mirrors
   exercises/l0002_param_flop_calculator.py.

   Usage:
     <link rel="stylesheet" href="../assets/param-calculator.css">
     <div id="pc"></div>
     <script src="../assets/param-calculator.js"></script>
     <script>ParamCalculator.mount(document.getElementById("pc"), { preset: "gpt2" });</script>
   ========================================================================== */
(function () {
  "use strict";
  var PRESETS = {
    gpt2: { label: "GPT-2 small", vocab: 50257, n_ctx: 1024, d_model: 768, n_layer: 12, n_head: 12, n_kv_head: 12, d_ff: 3072, bias: true, tied: true, learned_pos: true, gated: false, rms: false, tokens: 10 },
    llama2: { label: "Llama 2 7B", vocab: 32000, n_ctx: 4096, d_model: 4096, n_layer: 32, n_head: 32, n_kv_head: 32, d_ff: 11008, bias: false, tied: false, learned_pos: false, gated: true, rms: true, tokens: 2000 }
  };
  var NUM = ["d_model", "n_layer", "n_head", "n_kv_head", "d_ff", "vocab", "n_ctx", "tokens"];
  var LABEL = { tokens: "train tokens (billions)" };
  var CHK = [["bias", "biases"], ["tied", "tied unembedding"], ["learned_pos", "learned positions"], ["gated", "gated MLP (3 mats)"], ["rms", "RMSNorm"]];

  function count(c) {
    var d = c.d_model, hd = Math.floor(d / c.n_head), kv = c.n_kv_head * hd, b = c.bias;
    var attn = 2 * d * d + 2 * d * kv + (b ? 2 * d + 2 * kv : 0);
    var nm = c.gated ? 3 : 2;
    var mlp = nm * d * c.d_ff + (b ? (nm - 1) * c.d_ff + d : 0);
    var norm = c.rms ? d : 2 * d;
    var per = attn + mlp + 2 * norm;
    var emb = c.vocab * d + (c.learned_pos ? c.n_ctx * d : 0) + (c.tied ? 0 : c.vocab * d);
    var blocks = c.n_layer * per;
    return { attn: c.n_layer * attn, mlp: c.n_layer * mlp, norms: c.n_layer * 2 * norm + norm, emb: emb, per: per, blocks: blocks, total: emb + blocks + norm };
  }
  function fmt(x) { return Math.round(x).toLocaleString("en-US"); }
  function sci(x) { var e = Math.floor(Math.log10(x)); return (x / Math.pow(10, e)).toFixed(2) + " × 10<sup>" + e + "</sup>"; }
  function human(x) { return x >= 1e9 ? (x / 1e9).toFixed(2) + " B" : (x / 1e6).toFixed(1) + " M"; }

  function mount(root, opts) {
    var c = JSON.parse(JSON.stringify(PRESETS[opts.preset || "gpt2"]));
    root.classList.add("pc");
    var pre = document.createElement("div"); pre.className = "pc-presets";
    var grid = document.createElement("div"); grid.className = "pc-grid";
    var out = document.createElement("div");
    root.appendChild(pre); root.appendChild(grid); root.appendChild(out);
    var inputs = {}, pbtn = {};

    Object.keys(PRESETS).forEach(function (k) {
      var bt = document.createElement("button"); bt.textContent = PRESETS[k].label;
      bt.addEventListener("click", function () { c = JSON.parse(JSON.stringify(PRESETS[k])); sync(k); });
      pbtn[k] = bt; pre.appendChild(bt);
    });
    NUM.forEach(function (k) {
      var lab = document.createElement("label"); lab.appendChild(document.createTextNode(LABEL[k] || k));
      var i = document.createElement("input"); i.type = "number"; i.min = 1;
      i.addEventListener("input", function () { var v = parseFloat(i.value); if (v > 0) { c[k] = v; draw(); clearPreset(); } });
      inputs[k] = i; lab.appendChild(i); grid.appendChild(lab);
    });
    CHK.forEach(function (p) {
      var lab = document.createElement("label"); lab.className = "chk";
      var i = document.createElement("input"); i.type = "checkbox";
      i.addEventListener("change", function () { c[p[0]] = i.checked; draw(); clearPreset(); });
      inputs[p[0]] = i; lab.appendChild(i); lab.appendChild(document.createTextNode(p[1])); grid.appendChild(lab);
    });
    function clearPreset() { Object.keys(pbtn).forEach(function (k) { pbtn[k].classList.remove("on"); }); }
    function sync(k) {
      NUM.forEach(function (n) { inputs[n].value = c[n]; });
      CHK.forEach(function (p) { inputs[p[0]].checked = c[p[0]]; });
      draw(); clearPreset(); if (k) pbtn[k].classList.add("on");
    }
    function draw() {
      var r = count(c), D = c.tokens * 1e9, d = c.d_model;
      var rule = 12 * c.n_layer * d * d;
      var warn = d % c.n_head !== 0 || c.n_head % c.n_kv_head !== 0 ? '<p style="color:var(--bad)">d_model must divide by n_head, and n_head by n_kv_head.</p>' : "";
      function pct(x) { return (100 * x / r.total).toFixed(1) + "%"; }
      out.innerHTML = warn +
        '<div class="pc-bar"><span class="e" style="width:' + pct(r.emb) + '"></span><span class="a" style="width:' + pct(r.attn) + '"></span><span class="m" style="width:' + pct(r.mlp) + '"></span><span class="n" style="width:' + pct(r.norms) + '"></span></div>' +
        '<div class="pc-legend">grey embeddings ' + pct(r.emb) + ' · amber attention ' + pct(r.attn) + ' · green MLP ' + pct(r.mlp) + ' · blue norms ' + pct(r.norms) + '</div>' +
        '<div class="pc-out">' +
        '<span>Parameters per block</span><span class="val">' + fmt(r.per) + '</span>' +
        '<span>Embedding parameters</span><span class="val">' + fmt(r.emb) + '</span>' +
        '<span class="big">Total parameters N</span><span class="val big">' + fmt(r.total) + ' (' + human(r.total) + ')</span>' +
        '<span>12 · L · d² (rule of thumb for the blocks)</span><span class="val">' + fmt(rule) + ' (' + (100 * (rule - r.blocks) / r.blocks).toFixed(1) + '% vs actual)</span>' +
        '<span>Training FLOPs, 6 N D</span><span class="val">' + sci(6 * r.total * D) + '</span>' +
        '<span>Decode FLOPs per token, 2 N</span><span class="val">' + sci(2 * r.total) + '</span>' +
        '</div>';
    }
    sync(opts.preset || "gpt2");
  }
  window.ParamCalculator = { mount: mount, count: count };
})();
