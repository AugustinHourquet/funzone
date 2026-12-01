/* kl-fit.js: drag a single Gaussian Q over a two-bump target P and watch both KLs.
   Usage:  KLFit.mount(document.getElementById("fit"));
   Reusable for any topic that needs a "mode covering vs mode seeking" demo. */
(function () {
  "use strict";
  var N = 121, XS = [], i;
  for (i = 0; i < N; i++) XS.push(-6 + (12 * i) / (N - 1));

  function gauss(mu, sd) {
    var w = XS.map(function (x) { return Math.exp(-0.5 * Math.pow((x - mu) / sd, 2)) + 1e-12; });
    var s = w.reduce(function (a, b) { return a + b; }, 0);
    return w.map(function (v) { return v / s; });
  }
  var A = gauss(-2, 0.5), B = gauss(2, 0.5);
  var P = A.map(function (a, j) { return 0.5 * a + 0.5 * B[j]; });

  function kl(a, b) {
    var s = 0;
    for (var j = 0; j < a.length; j++) if (a[j] > 0) s += a[j] * Math.log(a[j] / b[j]);
    return s;
  }
  function best(forward) {
    var bm = 0, bs = 1, bd = Infinity, mu, sd, q, d;
    for (mu = -4; mu <= 4.001; mu += 0.1) {
      for (sd = 0.3; sd <= 4.001; sd += 0.1) {
        q = gauss(mu, sd);
        d = forward ? kl(P, q) : kl(q, P);
        if (d < bd - 1e-12) { bd = d; bm = mu; bs = sd; }
      }
    }
    return { mu: bm, sd: bs };
  }
  function f2(x) { return x.toFixed(2); }

  function mount(root) {
    var W = 600, H = 200, pad = 14, st = { mu: 0, sd: 1 };
    var pmax = Math.max.apply(null, P) * 1.15, bw = (W - 2 * pad) / N;
    root.classList.add("klfit");
    var bars = "";
    P.forEach(function (v, j) {
      var h = (v / pmax) * (H - 2 * pad);
      bars += '<rect class="bar" x="' + (pad + j * bw + 0.5) + '" y="' + (H - pad - h) + '" width="' + (bw - 1) + '" height="' + h + '"/>';
    });
    root.innerHTML =
      '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Bimodal target P as grey bars, single Gaussian Q as a red curve">' +
      bars + '<line class="axis" x1="' + pad + '" x2="' + (W - pad) + '" y1="' + (H - pad) + '" y2="' + (H - pad) + '"/>' +
      '<polyline class="fit" points=""/></svg>' +
      '<p class="legend">Grey bars: target P (two bumps, at −2 and +2). Red curve: your single Gaussian Q.</p>' +
      '<div class="controls"><label>mean μ</label><input type="range" min="-4" max="4" step="0.1" value="0" data-k="mu"><span data-o="mu"></span>' +
      '<label>std σ</label><input type="range" min="0.3" max="4" step="0.05" value="1" data-k="sd"><span data-o="sd"></span></div>' +
      '<div class="btns"><button data-b="f">Best forward fit: min KL(P‖Q)</button><button data-b="r">Best reverse fit: min KL(Q‖P)</button></div>' +
      '<div class="read"><div data-r="f">forward KL(P‖Q)<br><b></b></div><div data-r="r">reverse KL(Q‖P)<br><b></b></div></div>';
    var line = root.querySelector(".fit");
    var ins = root.querySelectorAll("input[type=range]");

    function draw() {
      var q = gauss(st.mu, st.sd), pts = [];
      q.forEach(function (v, j) {
        var h = (v / pmax) * (H - 2 * pad);
        pts.push((pad + (j + 0.5) * bw).toFixed(1) + "," + Math.max(2, H - pad - h).toFixed(1));
      });
      line.setAttribute("points", pts.join(" "));
      root.querySelector('[data-o="mu"]').textContent = f2(st.mu);
      root.querySelector('[data-o="sd"]').textContent = f2(st.sd);
      var f = kl(P, q), r = kl(q, P);
      root.querySelector('[data-r="f"] b').textContent = f2(f) + " nats";
      root.querySelector('[data-r="r"] b').textContent = f2(r) + " nats";
      root.querySelector('[data-r="f"]').className = f < r ? "low" : "";
      root.querySelector('[data-r="r"]').className = r < f ? "low" : "";
    }
    function sync() { ins[0].value = st.mu; ins[1].value = st.sd; draw(); }
    Array.prototype.forEach.call(ins, function (el) {
      el.addEventListener("input", function () { st[el.dataset.k] = parseFloat(el.value); draw(); });
    });
    root.querySelector('[data-b="f"]').addEventListener("click", function () { st = best(true); sync(); });
    root.querySelector('[data-b="r"]').addEventListener("click", function () { st = best(false); sync(); });
    draw();
  }
  window.KLFit = { mount: mount };
})();
