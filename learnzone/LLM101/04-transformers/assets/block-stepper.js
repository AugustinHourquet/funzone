/* ==========================================================================
   block-stepper.js: click through a decoder-only transformer, one stage at a time,
   with the tensor shape after each stage. Shapes follow the inputs (T, d, V, heads).
   The residual stream is the vertical spine; "+" marks the two residual adds.

   Usage:
     <link rel="stylesheet" href="../assets/block-stepper.css">
     <div id="bs"></div>
     <script src="../assets/block-stepper.js"></script>
     <script>BlockStepper.mount(document.getElementById("bs"), { T: 6, d: 768, V: 50257, heads: 12, L: 12 });</script>
   ========================================================================== */
(function () {
  "use strict";
  function el(tag, cls, html) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function mount(root, cfg) {
    var s = { T: cfg.T || 6, d: cfg.d || 768, V: cfg.V || 50257, heads: cfg.heads || 12, L: cfg.L || 12 };
    root.classList.add("bs");
    var controls = el("div", "bs-controls");
    var inputs = {};
    [["T", "T (tokens)"], ["d", "d_model"], ["heads", "heads"], ["V", "vocab"]].forEach(function (f) {
      var lab = el("label", null, f[1] + " ");
      var inp = el("input"); inp.type = "number"; inp.min = 1; inp.value = s[f[0]];
      inp.addEventListener("input", function () {
        var v = parseInt(inp.value, 10); if (v > 0) { s[f[0]] = v; render(); }
      });
      inputs[f[0]] = inp; lab.appendChild(inp); controls.appendChild(lab);
    });
    var btns = el("span", "bs-buttons");
    var prev = el("button", null, "◀ prev"), next = el("button", null, "next ▶");
    btns.appendChild(prev); btns.appendChild(next); controls.appendChild(btns);
    root.appendChild(controls);
    var list = el("ul", "bs-list"); root.appendChild(list);
    var cur = 0, rows = [];

    function steps() {
      var T = s.T, d = s.d, h = s.heads, hd = Math.floor(d / h), V = s.V, ff = 4 * d;
      var bad = d % h !== 0 ? " (d_model must divide by heads)" : "";
      return [
        { n: "Token ids", sh: "(T,) = (" + T + ")", note: "Integers in [0, V). Position i holds the id of token i." },
        { n: "Token embedding + position", sh: "(T, d) = (" + T + ", " + d + ")", note: "Look up row <code>wte[id]</code> for each token and add a position vector. This is the start of the <b>residual stream</b>: one d-vector per token, and every later stage reads from it and writes back to it." },
        { grp: "Repeat × L = " + s.L + " blocks (pre-norm)" },
        { n: "Norm", sh: "(T, d) = (" + T + ", " + d + ")", note: "Normalise each token's d-vector independently. The normalised copy goes into the sublayer; the raw stream is untouched." },
        { n: "Causal self-attention", sh: "q,k,v: (T, d) → heads (" + h + ", " + T + ", " + hd + ")" + bad, note: "Scores are (heads, T, T) = (" + h + ", " + T + ", " + T + "), future positions masked to −∞ before softmax. The only stage where tokens exchange information." },
        { n: "Residual add", sh: "x + attn(norm(x)) : (T, d)", add: 1, note: "Output of attention is added to the stream, not substituted for it." },
        { n: "Norm", sh: "(T, d) = (" + T + ", " + d + ")", note: "A second, separate norm with its own parameters." },
        { n: "MLP", sh: "(T, d) → (T, " + ff + ") → (T, d)", note: "Up-project to 4d, nonlinearity, project back. Acts on each token alone: no mixing across positions." },
        { n: "Residual add", sh: "x + mlp(norm(x)) : (T, d)", add: 1, note: "Second write to the stream. The next block starts from this." },
        { grp: null },
        { n: "Final norm", sh: "(T, d) = (" + T + ", " + d + ")", note: "One more norm after the last block (pre-norm models need it because the stream itself is never normalised inside the loop)." },
        { n: "Unembedding", sh: "(T, V) = (" + T + ", " + V + ")", note: "Multiply by a (d, V) matrix. Often the transpose of the token embedding (weight tying). One row of logits per position; at generation time only the last row is used." },
        { n: "Logits → softmax", sh: "(T, V) probabilities", note: "Row i is the model's distribution for token i+1, given tokens 1..i." }
      ];
    }
    function render() {
      list.innerHTML = ""; rows = [];
      var grp = null;
      steps().forEach(function (st) {
        if (st.grp !== undefined) {
          if (st.grp) { grp = el("li", "bs-group"); grp.appendChild(el("p", "bs-group-label", st.grp)); var inner = el("ul"); inner.style.cssText = "list-style:none;margin:0;padding:0 0 0 1.1rem;border-left:3px solid var(--rule)"; grp.appendChild(inner); list.appendChild(grp); grp = inner; }
          else grp = null;
          return;
        }
        var row = el("li", "bs-row" + (st.add ? " add" : ""));
        row.appendChild(el("span", "name", st.n));
        row.appendChild(el("span", "shape", st.sh));
        row.appendChild(el("span", "note", st.note));
        var idx = rows.length; rows.push(row);
        row.addEventListener("click", function () { cur = idx; mark(); });
        (grp || list).appendChild(row);
      });
      mark();
    }
    function mark() { rows.forEach(function (r, i) { r.classList.toggle("on", i === cur); }); }
    prev.addEventListener("click", function () { cur = Math.max(0, cur - 1); mark(); });
    next.addEventListener("click", function () { cur = Math.min(rows.length - 1, cur + 1); mark(); });
    render();
  }
  window.BlockStepper = { mount: mount };
})();
