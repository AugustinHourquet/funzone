/* ==========================================================================
   bpe-stepper.js — step through byte-level BPE training on a short string.

   Usage:
     <link rel="stylesheet" href="../assets/bpe-widgets.css">
     <div id="bpe"></div>
     <script src="../assets/bpe-stepper.js"></script>
     <script>
       BpeStepper.mount(document.getElementById("bpe"), {
         text: "the cat sat on the mat. the cat ate the rat.",
         maxMerges: 12      // optional, default 12
       });
     </script>

   Same algorithm as minbpe's BasicTokenizer.train: start from the UTF-8 bytes
   (ids 0..255), count adjacent pairs, merge the most frequent into id 256+i.
   Ties go to the pair seen first (Map keeps insertion order), which matches
   the Python exercise. The text box is editable.
   ========================================================================== */
(function () {
  "use strict";

  function h(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  function stats(ids) {
    var m = new Map();
    for (var i = 0; i < ids.length - 1; i++) {
      var k = ids[i] + "," + ids[i + 1];
      m.set(k, (m.get(k) || 0) + 1);
    }
    return m;
  }
  function merge(ids, a, b, nid) {
    var out = [];
    for (var i = 0; i < ids.length; i++) {
      if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(nid); i++; }
      else out.push(ids[i]);
    }
    return out;
  }

  function show(bytes) {
    var s;
    try { s = new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(bytes)); }
    catch (e) { s = null; }
    if (s === null || /[\u0000-\u001f\u007f]/.test(s.replace(/[\n\t]/g, ""))) {
      return bytes.map(function (b) { return "\\x" + (b < 16 ? "0" : "") + b.toString(16); }).join("");
    }
    return s.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥");
  }

  function train(text, maxMerges) {
    var ids = Array.from(new TextEncoder().encode(text));
    var vocab = {};
    for (var i = 0; i < 256; i++) vocab[i] = [i];
    var hist = [{ ids: ids, pair: null }];
    var merges = [];
    for (var m = 0; m < maxMerges; m++) {
      var cur = hist[hist.length - 1].ids;
      if (cur.length < 2) break;
      var st = stats(cur), best = null, bc = 0;
      st.forEach(function (c, k) { if (c > bc) { bc = c; best = k; } });
      var ab = best.split(",").map(Number), nid = 256 + m;
      vocab[nid] = vocab[ab[0]].concat(vocab[ab[1]]);
      var rows = Array.from(st.entries()).sort(function (x, y) { return y[1] - x[1]; });
      hist[hist.length - 1].pair = { a: ab[0], b: ab[1], count: bc, nid: nid, top: rows.slice(0, 5) };
      merges.push({ a: ab[0], b: ab[1], nid: nid });
      hist.push({ ids: merge(cur, ab[0], ab[1], nid), pair: null });
    }
    return { hist: hist, vocab: vocab, merges: merges, nBytes: hist[0].ids.length };
  }

  function mount(root, opts) {
    var maxMerges = opts.maxMerges || 12;
    var state = { step: 0, text: opts.text, run: null };
    root.classList.add("bs");
    root.innerHTML = "";

    var input = h("input", "bs-input");
    input.type = "text"; input.value = state.text; input.setAttribute("aria-label", "Text to tokenize");
    var bar = h("div", "bs-bar");
    var back = h("button", "bs-btn", "◀ back");
    var next = h("button", "bs-btn on", "merge ▶");
    var reset = h("button", "bs-btn", "reset");
    var label = h("span", "bs-label");
    bar.append(back, next, reset, label);
    var statsEl = h("p", "bs-stats");
    var seq = h("div", "bs-seq");
    var cols = h("div", "bs-cols");
    var left = h("div"), right = h("div");
    cols.append(left, right);
    root.append(input, bar, statsEl, seq, cols);

    function render() {
      var run = state.run, s = state.step, cur = run.hist[s], total = run.merges.length;
      var vocab = run.vocab;
      label.textContent = "merge " + s + " / " + total;
      back.disabled = s === 0; next.disabled = s >= total;

      var ratio = run.nBytes / cur.ids.length;
      statsEl.innerHTML = "";
      [["tokens", cur.ids.length], ["vocab", "256 + " + s + " = " + (256 + s)],
       ["bytes per token", ratio.toFixed(2)]].forEach(function (p) {
        var sp = h("span"); sp.innerHTML = p[0] + " <b></b>"; sp.querySelector("b").textContent = p[1]; statsEl.append(sp);
      });

      var mark = {};
      if (cur.pair) {
        for (var i = 0; i < cur.ids.length - 1; i++) {
          if (cur.ids[i] === cur.pair.a && cur.ids[i + 1] === cur.pair.b) { mark[i] = mark[i + 1] = true; i++; }
        }
      }
      var newest = s > 0 ? 255 + s : -1;
      seq.innerHTML = "";
      cur.ids.forEach(function (id, i) {
        var c = h("span", "bs-chip" + (mark[i] ? " next" : id === newest ? " new" : ""));
        c.textContent = show(vocab[id]);
        c.append(Object.assign(h("small"), { textContent: id }));
        seq.append(c);
      });

      left.innerHTML = ""; right.innerHTML = "";
      left.append(h("h4", null, cur.pair ? "pair counts (top 5)" : "no more merges"));
      if (cur.pair) {
        var t = h("table");
        cur.pair.top.forEach(function (r, i) {
          var ab = r[0].split(",").map(Number), tr = h("tr", i === 0 ? "top" : "");
          [show(vocab[ab[0]]) + " + " + show(vocab[ab[1]]), "×" + r[1]].forEach(function (x) { tr.append(h("td", null, x)); });
          t.append(tr);
        });
        left.append(t);
        left.append(h("p", "bp-note", "highlighted: most frequent, so it becomes token " + cur.pair.nid));
      }
      right.append(h("h4", null, "merges learned (the tokenizer)"));
      var t2 = h("table");
      run.merges.slice(0, s).forEach(function (m) {
        var tr = h("tr");
        [String(m.nid), show(vocab[m.a]) + " + " + show(vocab[m.b]), "→ " + show(vocab[m.nid])].forEach(function (x) { tr.append(h("td", null, x)); });
        t2.append(tr);
      });
      right.append(t2);
    }

    function rebuild() { state.run = train(state.text, maxMerges); state.step = 0; render(); }
    next.onclick = function () { if (state.step < state.run.merges.length) { state.step++; render(); } };
    back.onclick = function () { if (state.step > 0) { state.step--; render(); } };
    reset.onclick = function () { state.step = 0; render(); };
    input.oninput = function () { state.text = input.value; rebuild(); };
    rebuild();
  }

  window.BpeStepper = { mount: mount };
})();
