/* ==========================================================================
   kv-calculator.js — interactive KV-cache memory calculator.

   Usage:
     <link rel="stylesheet" href="../assets/kv-calculator.css">
     <div id="calc"></div>
     <script src="../assets/kv-calculator.js"></script>
     <script>
       KVCalc.mount(document.getElementById("calc"), {
         presets: [
           { name: "Llama 2 7B", layers: 32, kvHeads: 32, headDim: 128,
             note: "MHA · ~14 GB FP16 weights", weightsGB: 14 }
         ],
         start: { seqLen: 4096, batch: 1, bytes: 2 }
       });
     </script>

   Formula (per NVIDIA's "Mastering LLM Techniques: Inference Optimization",
   generalised to K/V heads for GQA/MQA):
     bytes = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_elem
             × seq_len × batch
   ========================================================================== */
(function () {
  "use strict";

  function fmtBytes(b) {
    var gb = b / 1e9, gib = b / Math.pow(2, 30);
    if (b < 1e6) return (b / 1e3).toFixed(1) + " KB";
    if (b < 1e9) return (b / 1e6).toFixed(1) + " MB";
    return gb.toFixed(2) + " GB  (" + gib.toFixed(2) + " GiB)";
  }
  function fmtInt(n) { return n.toLocaleString("en-US"); }

  function mount(root, opts) {
    var presets = opts.presets || [];
    var s = Object.assign({ layers: 32, kvHeads: 32, headDim: 128, seqLen: 4096, batch: 1, bytes: 2 },
      presets[0] || {}, opts.start || {});
    var activePreset = presets[0] || null;
    root.classList.add("kvc");
    root.innerHTML = "";

    var presetBar = document.createElement("div");
    presetBar.className = "kvc-presets";
    root.appendChild(presetBar);
    var presetBtns = presets.map(function (p) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "dg-btn";
      b.textContent = p.name;
      b.addEventListener("click", function () {
        s.layers = p.layers; s.kvHeads = p.kvHeads; s.headDim = p.headDim;
        activePreset = p; sync(); render();
      });
      presetBar.appendChild(b);
      return b;
    });

    var fields = [
      ["layers", "layers"], ["kvHeads", "K/V heads"], ["headDim", "head dim"],
      ["seqLen", "sequence length"], ["batch", "batch size"]
    ];
    var form = document.createElement("div");
    form.className = "kvc-form";
    var inputs = {};
    fields.forEach(function (f) {
      var lab = document.createElement("label");
      lab.innerHTML = "<span>" + f[1] + "</span>";
      var inp = document.createElement("input");
      inp.type = "number"; inp.min = "1"; inp.step = "1"; inp.inputMode = "numeric";
      inp.addEventListener("input", function () {
        var v = parseInt(inp.value, 10);
        if (v > 0) { s[f[0]] = v; if (f[0] === "layers" || f[0] === "kvHeads" || f[0] === "headDim") activePreset = null; render(); }
      });
      lab.appendChild(inp); form.appendChild(lab); inputs[f[0]] = inp;
    });
    var dlab = document.createElement("label");
    dlab.innerHTML = "<span>precision</span>";
    var sel = document.createElement("select");
    [["2", "FP16 · 2 B"], ["1", "FP8 · 1 B"], ["4", "FP32 · 4 B"]].forEach(function (o) {
      var op = document.createElement("option"); op.value = o[0]; op.textContent = o[1]; sel.appendChild(op);
    });
    sel.addEventListener("change", function () { s.bytes = parseInt(sel.value, 10); render(); });
    dlab.appendChild(sel); form.appendChild(dlab);
    root.appendChild(form);

    var out = document.createElement("div");
    out.className = "kvc-out";
    out.setAttribute("aria-live", "polite");
    root.appendChild(out);

    function sync() {
      fields.forEach(function (f) { inputs[f[0]].value = s[f[0]]; });
      sel.value = String(s.bytes);
    }

    function render() {
      presetBtns.forEach(function (b, i) { b.classList.toggle("on", presets[i] === activePreset); });
      var perToken = 2 * s.layers * s.kvHeads * s.headDim * s.bytes;
      var total = perToken * s.seqLen * s.batch;
      var html =
        '<p class="kvc-formula">2 × ' + s.layers + " layers × " + s.kvHeads + " K/V heads × " + s.headDim +
        " head dim × " + s.bytes + " B = <b>" + fmtBytes(perToken) + " per token</b></p>" +
        '<p class="kvc-formula">× ' + fmtInt(s.seqLen) + " tokens × batch " + s.batch + " =</p>" +
        '<p class="kvc-total">' + fmtBytes(total) + "</p>";
      if (activePreset && activePreset.weightsGB) {
        var ratio = total / (activePreset.weightsGB * 1e9);
        html += '<p class="kvc-note">That is <b>' + (ratio < 1 ? (ratio * 100).toFixed(0) + "% of" : ratio.toFixed(1) + "×") +
          "</b> the ~" + activePreset.weightsGB + " GB of weights.</p>";
      }
      if (activePreset && activePreset.note) html += '<p class="kvc-note">' + activePreset.note + "</p>";
      out.innerHTML = html;
    }

    sync(); render();
  }

  window.KVCalc = { mount: mount };
})();
