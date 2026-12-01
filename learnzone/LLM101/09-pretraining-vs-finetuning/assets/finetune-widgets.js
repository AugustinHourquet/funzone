/* ==========================================================================
   finetune-widgets.js — two small widgets for fine-tuning lessons.

   FT.mountMask(root, { prompt: [...tokens], response: [...tokens] })
     Click "all tokens" / "response only" to see which positions carry loss.
     Label for position t is token t+1 (next-token shift), so the first
     response token is predicted from the last prompt token.

   FT.mountLoRA(root, { presets: [{ name, dIn, dOut, r }], start: {...} })
     Trainable-parameter counter: full d_out×d_in vs LoRA r·(d_in+d_out),
     times (adapted matrices per layer × layers).

   Link ../assets/finetune-widgets.css. Relies on course.css tokens.
   ========================================================================== */
(function () {
  "use strict";
  function btn(label, fn) {
    var b = document.createElement("button");
    b.type = "button"; b.className = "ft-btn"; b.textContent = label;
    b.addEventListener("click", fn); return b;
  }
  function fmt(n) { return Math.round(n).toLocaleString("en-US"); }

  function mountMask(root, o) {
    root.classList.add("ft");
    var toks = o.prompt.map(function (t) { return { t: t, resp: false }; })
      .concat(o.response.map(function (t) { return { t: t, resp: true }; }));
    var mode = "all";
    var bar = document.createElement("div"); bar.className = "ft-bar";
    var bAll = btn("loss on all tokens", function () { mode = "all"; render(); });
    var bRes = btn("loss on response only", function () { mode = "resp"; render(); });
    bar.appendChild(bAll); bar.appendChild(bRes); root.appendChild(bar);
    var row = document.createElement("div"); row.className = "ft-toks"; root.appendChild(row);
    var note = document.createElement("p"); note.className = "ft-note"; note.setAttribute("aria-live", "polite");
    root.appendChild(note);
    function render() {
      bAll.classList.toggle("on", mode === "all"); bRes.classList.toggle("on", mode === "resp");
      row.innerHTML = "";
      var counted = 0;
      toks.forEach(function (k, i) {
        // position i is "scored" if its TARGET (token i+1) counts; last token has no target.
        var hasTarget = i < toks.length - 1;
        var targetCounts = hasTarget && (mode === "all" || toks[i + 1].resp);
        if (targetCounts) counted++;
        var s = document.createElement("span");
        s.className = "ft-tok" + (k.resp ? " resp" : " prompt") + (targetCounts ? " live" : " dead");
        s.innerHTML = '<i>' + k.t + '</i><u>' + (hasTarget ? (targetCounts ? "loss" : "-100") : "—") + "</u>";
        row.appendChild(s);
      });
      note.innerHTML = "Positions contributing to the loss: <b>" + counted + "</b> of " + (toks.length - 1) +
        ". Under “response only” the model is never graded on reproducing the user’s words, only on answering them.";
    }
    render();
  }

  function mountLoRA(root, o) {
    var s = Object.assign({ dIn: 4096, dOut: 4096, r: 8, mats: 2, layers: 32 }, (o.presets && o.presets[0]) || {}, o.start || {});
    root.classList.add("ft");
    if (o.presets && o.presets.length) {
      var bar = document.createElement("div"); bar.className = "ft-bar";
      o.presets.forEach(function (p) {
        bar.appendChild(btn(p.name, function () { Object.assign(s, p); sync(); render(); }));
      });
      root.appendChild(bar);
    }
    var fields = [["dIn", "d_in (k)"], ["dOut", "d_out (d)"], ["r", "rank r"], ["mats", "matrices / layer"], ["layers", "layers"]];
    var form = document.createElement("div"); form.className = "ft-form"; var inputs = {};
    fields.forEach(function (f) {
      var lab = document.createElement("label"); lab.innerHTML = "<span>" + f[1] + "</span>";
      var inp = document.createElement("input"); inp.type = "number"; inp.min = "1"; inp.step = "1";
      inp.addEventListener("input", function () { var v = parseInt(inp.value, 10); if (v > 0) { s[f[0]] = v; render(); } });
      lab.appendChild(inp); form.appendChild(lab); inputs[f[0]] = inp;
    });
    root.appendChild(form);
    var out = document.createElement("div"); out.className = "ft-out"; out.setAttribute("aria-live", "polite");
    root.appendChild(out);
    function sync() { fields.forEach(function (f) { inputs[f[0]].value = s[f[0]]; }); }
    function render() {
      var copies = s.mats * s.layers;
      var full = s.dIn * s.dOut, lora = s.r * (s.dIn + s.dOut);
      out.innerHTML =
        '<p class="ft-formula">one matrix: full <b>' + fmt(s.dOut) + " × " + fmt(s.dIn) + " = " + fmt(full) +
        '</b> weights &nbsp;|&nbsp; LoRA <b>' + s.r + " × (" + fmt(s.dIn) + " + " + fmt(s.dOut) + ") = " + fmt(lora) + "</b></p>" +
        '<p class="ft-formula">× ' + s.mats + " matrices × " + s.layers + " layers = " + copies + " adapted matrices</p>" +
        '<p class="ft-total">' + fmt(lora * copies) + " trainable parameters</p>" +
        '<p class="ft-note">' + (100 * lora / full).toFixed(2) + "% of the " + fmt(full * copies) +
        " weights they sit next to (" + (full / lora).toFixed(0) + "× fewer).</p>";
    }
    sync(); render();
  }

  window.FT = { mountMask: mountMask, mountLoRA: mountLoRA };
})();
