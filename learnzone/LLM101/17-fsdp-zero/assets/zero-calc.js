/* ==========================================================================
   zero-calc.js — ZeRO per-GPU model-state memory calculator + FSDP stepper.
   Reusable; needs zero-calc.css and course.css.

   Calculator:
     ZeroCalc.mount(el, { params: 7.5, gpus: 64, stage: 3, k: 12 });
       params in billions; stage 0 = plain DP, 1, 2, 3.
   Formulas (ZeRO paper, Sec. 3.1 and 5; K = optimizer bytes per parameter):
     DP : 2Ψ + 2Ψ + KΨ          stage 1: 2Ψ + 2Ψ + KΨ/N
     st2: 2Ψ + (2Ψ + KΨ)/N     stage 3: (2Ψ + 2Ψ + KΨ)/N
   Activations are NOT included (ZeRO-DP does not shard them).

   Stepper (one training step of an L-layer model, ZeRO-3 / FSDP full shard):
     ZeroCalc.stepper(el, { layers: 4 });
   ========================================================================== */
(function () {
  "use strict";

  function perGPU(psi, n, stage, k) {
    // returns bytes for params, grads, optimizer states (psi in parameters)
    var p = 2 * psi, g = 2 * psi, o = k * psi;
    if (stage >= 1) o /= n;
    if (stage >= 2) g /= n;
    if (stage >= 3) p /= n;
    return { p: p, g: g, o: o, total: p + g + o };
  }
  function gb(b) { return b / 1e9; }
  function fmt(x) { return x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2); }
  var NAMES = ["Plain DP", "ZeRO-1", "ZeRO-2", "ZeRO-3 / FSDP"];
  var SUB = ["replicate all", "shard optimizer states", "+ shard gradients", "+ shard parameters"];

  function mount(root, opts) {
    var s = Object.assign({ params: 7.5, gpus: 64, stage: 3, k: 12 }, opts || {});
    root.classList.add("zc");
    root.innerHTML = "";
    var form = document.createElement("div");
    form.className = "zc-form";
    var inputs = {};
    [["params", "parameters (billions)", "0.1"], ["gpus", "GPUs (N)", "1"], ["k", "optimizer bytes / param (K)", "1"]].forEach(function (f) {
      var lab = document.createElement("label");
      lab.innerHTML = "<span>" + f[1] + "</span>";
      var inp = document.createElement("input");
      inp.type = "number"; inp.min = f[2]; inp.step = f[2]; inp.value = s[f[0]];
      inp.addEventListener("input", function () {
        var v = parseFloat(inp.value);
        if (v > 0) { s[f[0]] = f[0] === "params" ? v : Math.round(v); render(); }
      });
      lab.appendChild(inp); form.appendChild(lab); inputs[f[0]] = inp;
    });
    root.appendChild(form);
    var tabs = document.createElement("div");
    tabs.className = "zc-tabs";
    var btns = NAMES.map(function (n, i) {
      var b = document.createElement("button");
      b.type = "button"; b.className = "zc-btn"; b.textContent = n;
      b.addEventListener("click", function () { s.stage = i; render(); });
      tabs.appendChild(b); return b;
    });
    root.appendChild(tabs);
    var out = document.createElement("div");
    out.setAttribute("aria-live", "polite");
    root.appendChild(out);

    function bar(m, max) {
      var w = function (x) { return (100 * x / max).toFixed(2) + "%"; };
      return '<div class="zc-bar"><i class="zc-p" style="width:' + w(m.p) + '"></i><i class="zc-g" style="width:' + w(m.g) +
        '"></i><i class="zc-o" style="width:' + w(m.o) + '"></i></div>';
    }
    function render() {
      var psi = s.params * 1e9, n = Math.max(1, s.gpus);
      btns.forEach(function (b, i) { b.classList.toggle("on", i === s.stage); });
      var base = perGPU(psi, n, 0, s.k);
      var cur = perGPU(psi, n, s.stage, s.k);
      var h = '<p class="zc-total">' + fmt(gb(cur.total)) + ' GB <small>per GPU, model states only</small></p>' +
        '<p class="zc-legend"><i class="zc-p"></i>params ' + fmt(gb(cur.p)) + ' GB <i class="zc-g"></i>grads ' + fmt(gb(cur.g)) +
        ' GB <i class="zc-o"></i>optimizer ' + fmt(gb(cur.o)) + ' GB</p>';
      h += '<table class="zc-table"><tr><th>Stage</th><th>Shards</th><th>GB / GPU</th><th>vs DP</th><th></th></tr>';
      for (var i = 0; i < 4; i++) {
        var m = perGPU(psi, n, i, s.k);
        h += '<tr class="' + (i === s.stage ? "on" : "") + '"><td>' + NAMES[i] + "</td><td>" + SUB[i] + "</td><td>" + fmt(gb(m.total)) +
          "</td><td>" + (base.total / m.total).toFixed(1) + "×</td><td class=\"zc-barcell\">" + bar(m, base.total) + "</td></tr>";
      }
      h += "</table>";
      h += '<p class="zc-note">Activations, temporary buffers and fragmentation are extra and are not sharded by ZeRO-DP. 1 GB = 10<sup>9</sup> bytes, as in the paper.</p>';
      out.innerHTML = h;
    }
    render();
  }

  // ---- ZeRO-3 / FSDP step-through ----------------------------------------
  function stepper(root, opts) {
    var L = (opts && opts.layers) || 4;
    var steps = [];
    for (var l = 1; l <= L; l++) steps.push({ phase: "forward", layer: l, live: [l], ops: ["all-gather layer " + l, "compute forward " + l, "free full layer " + l], ag: 1, rs: 0 });
    for (l = L; l >= 1; l--) steps.push({ phase: "backward", layer: l, live: [l], ops: ["all-gather layer " + l, "compute grads " + l, "reduce-scatter grads " + l, "free full layer " + l], ag: 1, rs: 1 });
    var i = -1;
    root.classList.add("zc");
    function render() {
      var ag = 0, rs = 0;
      for (var j = 0; j <= i; j++) { ag += steps[j].ag; rs += steps[j].rs; }
      var st = steps[i];
      var boxes = "";
      for (var l = 1; l <= L; l++) {
        var live = st && st.live.indexOf(l) >= 0;
        boxes += '<div class="zs-layer' + (live ? " live" : "") + '"><b>layer ' + l + "</b><span>" + (live ? "full (gathered)" : "1/N shard") + "</span></div>";
      }
      var vol = (ag + rs) / L;
      root.innerHTML = '<div class="zc-tabs"><button type="button" class="zc-btn" id="zs-b">◀</button><button type="button" class="zc-btn" id="zs-f">▶</button>' +
        '<button type="button" class="zc-btn" id="zs-r">reset</button><span class="zc-step">' + (st ? st.phase + " · layer " + st.layer : "before step") + "</span></div>" +
        '<div class="zs-row">' + boxes + "</div>" +
        '<p class="zc-legend">' + (st ? st.ops.join(" → ") : "Every rank holds only its 1/N shard of every layer.") + "</p>" +
        '<p class="zc-note">All-gathers so far: <b>' + ag + "</b> · reduce-scatters: <b>" + rs + "</b> · volume: <b>" + vol.toFixed(2) +
        "Ψ</b> of 3Ψ (each layer's collective moves Ψ/" + L + ")</p>";
      root.querySelector("#zs-f").disabled = i >= steps.length - 1;
      root.querySelector("#zs-b").disabled = i < 0;
      root.querySelector("#zs-f").onclick = function () { i++; render(); };
      root.querySelector("#zs-b").onclick = function () { i--; render(); };
      root.querySelector("#zs-r").onclick = function () { i = -1; render(); };
    }
    render();
  }

  window.ZeroCalc = { mount: mount, stepper: stepper, perGPU: perGPU };
})();
