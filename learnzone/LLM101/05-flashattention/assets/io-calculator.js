/* ==========================================================================
   io-calculator.js — HBM traffic: naive attention vs FlashAttention-style tiling.
   Reusable for any "count the bytes moved" lesson.

     <link rel="stylesheet" href="../assets/io-calculator.css">
     <div id="ioc"></div>
     <script src="../assets/io-calculator.js"></script>
     <script>IOCalc.mount(document.getElementById("ioc"), { n: 1024, d: 64, bc: 200 });</script>

   Counting model (one head, forward pass, FP16, no mask, element counts):
     naive : 4Nd + 4N^2
             read Q,K (2Nd) + write S (N^2) + read S, write P (2N^2)
             + read P,V (N^2 + Nd) + write O (Nd)
     tiled : 2Nd + Tc * (3Nd + 4N),   Tc = ceil(N / Bc)
             K,V read once (2Nd); per K/V tile re-read Q, O (2Nd), write O (Nd),
             read+write row stats m,l (4N)
   This is a teaching model of Algorithm 0 / Algorithm 1 in Dao et al. 2022,
   not a measurement.
   ========================================================================== */
(function () {
  "use strict";
  function naive(n, d) { return 4 * n * d + 4 * n * n; }
  function tiled(n, d, bc) { return 2 * n * d + Math.ceil(n / bc) * (3 * n * d + 4 * n); }
  function fmt(b) {
    if (b < 1e6) return (b / 1e3).toFixed(1) + " KB";
    if (b < 1e9) return (b / 1e6).toFixed(1) + " MB";
    return (b / 1e9).toFixed(2) + " GB";
  }
  function sel(label, id, values, cur) {
    return '<label>' + label + '<select data-k="' + id + '">' + values.map(function (v) {
      return '<option value="' + v + '"' + (v === cur ? " selected" : "") + ">" + v + "</option>";
    }).join("") + "</select></label>";
  }
  function mount(root, cfg) {
    var s = { n: cfg.n || 1024, d: cfg.d || 64, bc: cfg.bc || 200 };
    root.classList.add("ioc");
    function draw() {
      var bytes = 2, a = naive(s.n, s.d) * bytes, b = tiled(s.n, s.d, s.bc) * bytes;
      var smat = s.n * s.n * bytes, tc = Math.ceil(s.n / s.bc);
      root.innerHTML =
        '<div class="ioc-controls">' +
          sel("sequence N", "n", [512, 1024, 2048, 4096, 8192, 16384], s.n) +
          sel("head dim d", "d", [64, 128], s.d) +
          sel("K/V tile Bc", "bc", [32, 64, 128, 200, 256, 512], s.bc) +
        "</div>" +
        '<div class="ioc-row ioc-naive"><span>naive</span><span><div class="ioc-bar" style="width:100%"></div></span><span class="ioc-val">' + fmt(a) + "</span></div>" +
        '<div class="ioc-row ioc-tiled"><span>tiled</span><span><div class="ioc-bar" style="width:' + Math.max(0.5, 100 * b / a) + '%"></div></span><span class="ioc-val">' + fmt(b) + "</span></div>" +
        '<p class="ioc-note">HBM traffic per head, forward pass, FP16. <b>' + (a / b).toFixed(1) + '&times; less</b> with tiling. ' +
        "The N&times;N score matrix alone is <b>" + fmt(smat) + "</b>; naive attention moves it four times. " +
        "Q is re-read <b>" + tc + "</b> times (once per K/V tile): bigger tiles, fewer passes.</p>";
      root.querySelectorAll("select").forEach(function (e) {
        e.addEventListener("change", function () { s[e.dataset.k] = +e.value; draw(); });
      });
    }
    draw();
  }
  window.IOCalc = { mount: mount };
})();
