/* ==========================================================================
   online-softmax.js — step through softmax over blocks with a running max
   and running sum, rescaling as the max grows (Milakov & Gimelshein 2018;
   Dao et al. 2022, Section 3.1).

     <link rel="stylesheet" href="../assets/online-softmax.css">
     <div id="osm"></div>
     <script src="../assets/online-softmax.js"></script>
     <script>OnlineSoftmax.mount(document.getElementById("osm"),
        { blocks: [[1, 2], [4, 0], [3, 7]] });</script>

   Each block is a list of scores. State after each block:
     m = max so far,  l = sum of exp(x - m) so far,
     rescale factor = exp(m_old - m_new).
   ========================================================================== */
(function () {
  "use strict";
  function f(x) { return Number.isFinite(x) ? x.toFixed(3) : "&minus;&infin;"; }
  function mount(root, cfg) {
    var blocks = cfg.blocks, step = 0;
    var states = [{ m: -Infinity, l: 0, c: 1, bm: null }];
    blocks.forEach(function (b) {
      var p = states[states.length - 1], bm = Math.max.apply(null, b);
      var m = Math.max(p.m, bm), c = Number.isFinite(p.m) ? Math.exp(p.m - m) : 0;
      var bl = b.reduce(function (a, x) { return a + Math.exp(x - bm); }, 0);
      states.push({ m: m, l: p.l * c + bl * Math.exp(bm - m), c: c, bm: bm });
    });
    var all = [].concat.apply([], blocks);
    var gm = Math.max.apply(null, all);
    var gl = all.reduce(function (a, x) { return a + Math.exp(x - gm); }, 0);
    root.classList.add("osm");
    function draw() {
      var s = states[step], p = states[Math.max(0, step - 1)];
      var msg = "Press Next block. We have seen no scores yet: m = &minus;&infin;, l = 0.";
      if (step > 0) {
        msg = step === 1
          ? "First block: nothing to correct yet (previous sum is 0). Set m to this block's max and l to the sum of exp(x &minus; m)."
          : s.m > p.m
          ? "New max (" + f(p.m) + " &rarr; " + f(s.m) + "). Everything accumulated so far was measured against the old max, so multiply l by exp(m_old &minus; m_new) = " + f(s.c) + " before adding this block."
          : "Max did not grow, so the old sum needs no correction (factor " + f(s.c) + "). Just add this block's terms.";
      }
      if (step === blocks.length) msg += " Done: l equals the full-row sum " + f(gl) + " (computed in one go, max " + f(gm) + "), without ever holding the whole row.";
      root.innerHTML =
        '<div class="osm-scores">' + blocks.map(function (b, i) {
          return '<div class="osm-blk ' + (i < step ? (i === step - 1 ? "cur" : "done") : "") + '"><span class="l">block ' + (i + 1) + "</span>" + b.join(", ") + "</div>";
        }).join("") + "</div>" +
        "<table><tr><td>running max m</td><td>" + f(s.m) + "</td></tr>" +
        "<tr><td>rescale factor</td><td>" + (step ? f(s.c) : "&ndash;") + "</td></tr>" +
        "<tr><td>running sum l</td><td>" + f(s.l) + "</td></tr></table>" +
        '<div class="osm-btns"><button data-a="next"' + (step >= blocks.length ? " disabled" : "") + '>Next block &rarr;</button><button data-a="reset">Reset</button></div>' +
        '<p class="osm-msg">' + msg + "</p>";
      root.querySelector('[data-a="next"]').onclick = function () { step++; draw(); };
      root.querySelector('[data-a="reset"]').onclick = function () { step = 0; draw(); };
    }
    draw();
  }
  window.OnlineSoftmax = { mount: mount };
})();
