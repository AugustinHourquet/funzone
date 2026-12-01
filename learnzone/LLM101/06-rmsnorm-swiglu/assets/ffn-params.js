/* ffn-params.js: FFN parameter calculator (no biases).
   FfnParams.mount(el, { d: 4096, presets: [{name, d}] })
   Rows: standard FFN (2 matrices, hidden 4d); SwiGLU with the same hidden 4d (3 matrices);
   SwiGLU with hidden (2/3)*4d. */
(function () {
  "use strict";
  function fmt(n) { return n.toLocaleString("en-US"); }
  function mount(root, cfg) {
    root.classList.add("ffn-params"); root.innerHTML = "";
    var ctl = document.createElement("div"); ctl.className = "fp-ctl";
    var l = document.createElement("label"); l.textContent = "model width d";
    var r = document.createElement("input"); r.type = "range"; r.min = 6; r.max = 14; r.step = 1;
    r.value = Math.round(Math.log2(cfg.d || 4096));
    var o = document.createElement("output");
    ctl.appendChild(l); ctl.appendChild(r); ctl.appendChild(o); root.appendChild(ctl);
    var t = document.createElement("div"); t.setAttribute("aria-live", "polite"); root.appendChild(t);
    function draw() {
      var d = Math.pow(2, +r.value), h = 4 * d, h23 = Math.floor(2 * h / 3);
      var std = 2 * d * h, naive = 3 * d * h, adj = 3 * d * h23;
      o.textContent = fmt(d);
      t.innerHTML = '<div class="table-wrap"><table><tr><th>FFN</th><th class="n">hidden</th><th class="n">matrices</th><th class="n">params</th><th class="n">vs standard</th></tr>' +
        '<tr><td>ReLU / GELU</td><td class="n">' + fmt(h) + '</td><td class="n">2</td><td class="n">' + fmt(std) + '</td><td class="n">1.000×</td></tr>' +
        '<tr><td>SwiGLU, hidden 4d</td><td class="n">' + fmt(h) + '</td><td class="n">3</td><td class="n">' + fmt(naive) + '</td><td class="n">' + (naive / std).toFixed(3) + '×</td></tr>' +
        '<tr class="hl"><td>SwiGLU, hidden ⅔·4d</td><td class="n">' + fmt(h23) + '</td><td class="n">3</td><td class="n">' + fmt(adj) + '</td><td class="n">' + (adj / std).toFixed(4) + '×</td></tr></table></div>';
    }
    r.addEventListener("input", draw); draw();
  }
  window.FfnParams = { mount: mount };
})();
