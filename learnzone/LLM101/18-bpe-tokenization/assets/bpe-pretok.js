/* ==========================================================================
   bpe-pretok.js — see how the GPT-2 / GPT-4 regex splits text into chunks
   BEFORE BPE runs (merges never cross a chunk boundary), plus a UTF-8
   bytes-vs-characters count.

   Usage:
     <link rel="stylesheet" href="../assets/bpe-widgets.css">
     <div id="pretok"></div>
     <script src="../assets/bpe-pretok.js"></script>
     <script>
       BpePretok.mount(document.getElementById("pretok"),
         { text: "Hello world, I have 12345 apples." });
     </script>

   Patterns are the minbpe/tiktoken strings ported to JavaScript: possessive
   quantifiers (++, ?+) are written as plain + and ?, and the GPT-4 inline
   (?i:...) becomes the "i" flag. Edge cases may differ from the originals.
   ========================================================================== */
(function () {
  "use strict";
  var PATTERNS = {
    "GPT-2": new RegExp("'(?:[sdmt]|ll|ve|re)| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+", "gu"),
    "GPT-4": new RegExp("'(?:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+", "giu")
  };

  function h(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function vis(s) { return s.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥"); }

  function mount(root, opts) {
    var state = { which: "GPT-2", text: opts.text };
    root.classList.add("bp");
    root.innerHTML = "";
    var input = h("input", "bp-input");
    input.type = "text"; input.value = state.text; input.setAttribute("aria-label", "Text to split");
    var bar = h("div", "bp-bar");
    var btns = {};
    Object.keys(PATTERNS).forEach(function (k) {
      var b = h("button", "bp-btn", k + " pattern");
      b.onclick = function () { state.which = k; render(); };
      btns[k] = b; bar.append(b);
    });
    var chunks = h("div", "bp-chunks"), note = h("p", "bp-note");
    root.append(input, bar, chunks, note);

    function render() {
      Object.keys(btns).forEach(function (k) { btns[k].className = "bp-btn" + (k === state.which ? " on" : ""); });
      var parts = state.text.match(PATTERNS[state.which]) || [];
      chunks.innerHTML = "";
      parts.forEach(function (p) { chunks.append(h("span", "bp-chunk", vis(p))); });
      var chars = Array.from(state.text).length, bytes = new TextEncoder().encode(state.text).length;
      note.textContent = parts.length + " chunks · " + chars + " characters · " + bytes +
        " UTF-8 bytes (a byte-level tokenizer starts from these bytes, so " + (bytes > chars ? "this text starts " + (bytes / chars).toFixed(2) + "× longer than its character count" : "1 byte per character here") + ")";
    }
    input.oninput = function () { state.text = input.value; render(); };
    render();
  }
  window.BpePretok = { mount: mount };
})();
