/* kl-estimators.js: sample from q, estimate KL(q||p) with k1, k2, k3 (Schulman),
   repeat many times, compare bias and spread against the exact value.
   Usage:  KLEstimators.mount(document.getElementById("lab"));  */
(function () {
  "use strict";
  var PRESETS = {
    close: { name: "close: KL ≈ 0.046", q: [0.4, 0.3, 0.2, 0.1], p: [0.3, 0.3, 0.2, 0.2] },
    far: { name: "far: KL ≈ 0.92", q: [0.6, 0.25, 0.1, 0.05], p: [0.1, 0.2, 0.3, 0.4] }
  };
  function rng(seed) {  // mulberry32
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function exact(q, p) { return q.reduce(function (s, qi, i) { return s + qi * Math.log(qi / p[i]); }, 0); }
  function f(x, d) { return (x >= 0 ? "+" : "") + x.toFixed(d); }

  function run(q, p, n, trials, rand) {
    var cum = [], c = 0, t, s, j, u, lr, r, a1, a2, a3, out = [[], [], []];
    q.forEach(function (v) { c += v; cum.push(c); });
    for (t = 0; t < trials; t++) {
      a1 = a2 = a3 = 0;
      for (s = 0; s < n; s++) {
        u = rand(); j = 0; while (j < cum.length - 1 && u > cum[j]) j++;
        lr = Math.log(p[j] / q[j]); r = Math.exp(lr);
        a1 += -lr; a2 += 0.5 * lr * lr; a3 += (r - 1) - lr;
      }
      out[0].push(a1 / n); out[1].push(a2 / n); out[2].push(a3 / n);
    }
    return out;
  }
  function stats(a) {
    var m = a.reduce(function (x, y) { return x + y; }, 0) / a.length;
    var v = a.reduce(function (x, y) { return x + (y - m) * (y - m); }, 0) / a.length;
    var neg = a.filter(function (x) { return x < 0; }).length / a.length;
    return { m: m, sd: Math.sqrt(v), neg: neg };
  }

  function mount(root) {
    root.classList.add("klest");
    root.innerHTML =
      '<div class="row"><label>pair <select data-k="pre"><option value="close">' + PRESETS.close.name + '</option><option value="far">' + PRESETS.far.name + '</option></select></label>' +
      '<label>samples per estimate n = <b data-o="n">20</b> <input type="range" min="1" max="200" value="20" data-k="n"></label>' +
      '<button data-b="go">Make 2,000 estimates</button></div>' +
      '<p class="dists"></p><div data-t></div>';
    var seed = 1;
    function dists() {
      var P = PRESETS[root.querySelector('[data-k="pre"]').value];
      root.querySelector(".dists").innerHTML =
        "q (we sample from it) = [" + P.q.join(", ") + "]<br>p (compared against) = [" + P.p.join(", ") + "]<br>exact KL(q‖p) = " + exact(P.q, P.p).toFixed(4) + " nats";
      return P;
    }
    function go() {
      var P = dists(), n = parseInt(root.querySelector('[data-k="n"]').value, 10), ex = exact(P.q, P.p);
      var res = run(P.q, P.p, n, 2000, rng(seed++));
      var rows = ["k1 = −log r", "k2 = (log r)²/2", "k3 = (r−1) − log r"].map(function (nm, i) {
        var s = stats(res[i]);
        return "<tr><td>" + nm + '</td><td class="num">' + s.m.toFixed(4) + '</td><td class="num">' + f((s.m - ex) / ex, 3) +
          '</td><td class="num">' + (s.sd / ex).toFixed(2) + '</td><td class="num">' + (100 * s.neg).toFixed(0) + "%</td></tr>";
      }).join("");
      root.querySelector("[data-t]").innerHTML =
        '<table><tr><th>estimator</th><th>mean</th><th>bias / true</th><th>std / true</th><th>estimates &lt; 0</th></tr>' + rows + "</table>";
    }
    root.querySelector('[data-k="n"]').addEventListener("input", function (e) { root.querySelector('[data-o="n"]').textContent = e.target.value; });
    root.querySelector('[data-k="pre"]').addEventListener("change", function () { dists(); root.querySelector("[data-t]").innerHTML = ""; });
    root.querySelector('[data-b="go"]').addEventListener("click", go);
    dists();
  }
  window.KLEstimators = { mount: mount };
})();
