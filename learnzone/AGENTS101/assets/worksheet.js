/* ==========================================================================
   worksheet.js — the 5-minute written exercise. A short template to fill,
   saved in the browser, with a "Copy as Markdown" button so the learner can
   paste it to the agent for feedback.

   Usage:
     <link rel="stylesheet" href="../assets/components.css">
     <div id="sheet-1"></div>
     <script src="../assets/worksheet.js"></script>
     <script>
       Worksheet.mount(document.getElementById("sheet-1"), {
         id: "lesson-0002-pov-charter",       // storage key
         title: "PoV charter",                // heading of the copied Markdown
         fields: [
           { key: "problem", label: "Problem", hint: "One sentence.", rows: 2 }
         ]
       });
     </script>
   Follow the widget with a <details class="recall"> holding a model answer.
   ========================================================================== */
(function () {
  "use strict";

  function storageGet(key) {
    try { return window.localStorage.getItem(key); } catch (e) { return null; }
  }
  function storageSet(key, value) {
    try { window.localStorage.setItem(key, value); } catch (e) { /* ignore */ }
  }
  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text != null) node.textContent = text;
    return node;
  }

  function mount(root, config) {
    var fields = config.fields || [];
    var storeKey = "worksheet:" + (config.id || "default");
    var saved = {};
    try { saved = JSON.parse(storageGet(storeKey) || "{}") || {}; } catch (e) { saved = {}; }

    root.classList.add("worksheet");
    root.innerHTML = "";
    var areas = {};
    var status = el("span", { class: "worksheet-status", "aria-live": "polite" });

    fields.forEach(function (f) {
      var id = storeKey.replace(/[^a-z0-9]/gi, "-") + "-" + f.key;
      var wrap = el("div", { class: "worksheet-field" });
      wrap.appendChild(el("label", { for: id }, f.label));
      if (f.hint) wrap.appendChild(el("span", { class: "hint" }, f.hint));
      var area = el("textarea", { id: id, rows: String(f.rows || 2) });
      area.value = saved[f.key] || "";
      area.addEventListener("input", function () {
        saved[f.key] = area.value;
        storageSet(storeKey, JSON.stringify(saved));
        status.textContent = "saved in this browser";
      });
      areas[f.key] = area;
      wrap.appendChild(area);
      root.appendChild(wrap);
    });

    function markdown() {
      var lines = ["## " + (config.title || "Worksheet"), ""];
      fields.forEach(function (f) {
        lines.push("**" + f.label + "**");
        lines.push(areas[f.key].value.trim() || "_(empty)_");
        lines.push("");
      });
      return lines.join("\n");
    }

    var controls = el("div", { class: "worksheet-controls" });
    var copy = el("button", { type: "button" }, "Copy as Markdown");
    copy.addEventListener("click", function () {
      var text = markdown();
      function done() { status.textContent = "copied: paste it to your teacher for feedback"; }
      function fallback() {
        var tmp = el("textarea");
        tmp.value = text;
        document.body.appendChild(tmp);
        tmp.select();
        try { document.execCommand("copy"); done(); }
        catch (e) { status.textContent = "copy failed: select the text manually"; }
        document.body.removeChild(tmp);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, fallback);
      } else { fallback(); }
    });
    var clear = el("button", { type: "button" }, "Clear");
    clear.addEventListener("click", function () {
      fields.forEach(function (f) { areas[f.key].value = ""; });
      saved = {};
      storageSet(storeKey, "{}");
      status.textContent = "cleared";
    });
    controls.appendChild(copy);
    controls.appendChild(clear);
    controls.appendChild(status);
    root.appendChild(controls);
  }

  window.Worksheet = { mount: mount };
})();
