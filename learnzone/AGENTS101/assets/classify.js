/* ==========================================================================
   classify.js — sort items into categories, with immediate feedback.

   Usage:
     <link rel="stylesheet" href="../assets/components.css">
     <div id="classify-1"></div>
     <script src="../assets/classify.js"></script>
     <script>
       Classify.mount(document.getElementById("classify-1"), {
         id: "lesson-0001-classify",          // remembers the best score
         categories: [ { key: "script", label: "Script" }, ... ],
         items: [
           { text: "Use case (HTML ok)", answer: "script",
             explain: "Why (HTML ok)" }
         ]
       });
     </script>
   Every item shows the same category buttons in the same order, so the
   layout gives no clue about the answer.
   ========================================================================== */
(function () {
  "use strict";

  function storageGet(key) {
    try { return window.localStorage.getItem(key); } catch (e) { return null; }
  }
  function storageSet(key, value) {
    try { window.localStorage.setItem(key, value); } catch (e) { /* ignore */ }
  }
  function el(tag, attrs, html) {
    var node = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (html != null) node.innerHTML = html;
    return node;
  }

  function mount(root, config) {
    var items = config.items || [];
    var categories = config.categories || [];
    var storeKey = config.id ? "classify-best:" + config.id : null;
    var answered = 0, correct = 0;

    root.classList.add("classify");
    root.innerHTML = "";
    var scoreLine = el("p", { class: "quiz-score", "aria-live": "polite" });

    items.forEach(function (item, i) {
      var card = el("div", { class: "classify-card" });
      card.appendChild(el("p", { class: "classify-text" },
        '<span class="classify-n">' + (i + 1) + "/" + items.length + "</span> " + item.text));
      var row = el("div", { class: "classify-choices", role: "group" });
      var feedback = el("div", { class: "classify-feedback", "aria-live": "polite" });

      categories.forEach(function (cat) {
        var btn = el("button", { type: "button", class: "classify-choice" }, cat.label);
        btn.dataset.key = cat.key;
        btn.addEventListener("click", function () {
          if (card.dataset.done) return;
          card.dataset.done = "1";
          var isRight = cat.key === item.answer;
          answered += 1;
          if (isRight) correct += 1;
          Array.prototype.forEach.call(row.children, function (b) {
            b.disabled = true;
            if (b.dataset.key === item.answer) b.classList.add("is-correct");
          });
          if (!isRight) btn.classList.add("is-wrong");
          feedback.innerHTML = '<strong class="' + (isRight ? "good" : "bad") + '">' +
            (isRight ? "Correct." : "Not quite.") + "</strong> " + (item.explain || "");
          feedback.classList.add("shown");
          update();
        });
        row.appendChild(btn);
      });

      card.appendChild(row);
      card.appendChild(feedback);
      root.appendChild(card);
    });

    var controls = el("div", { class: "quiz-controls" });
    var reset = el("button", { type: "button", class: "quiz-reset" }, "Reset");
    reset.addEventListener("click", function () { mount(root, config); });
    controls.appendChild(scoreLine);
    controls.appendChild(reset);
    root.appendChild(controls);

    function update() {
      if (answered === items.length) {
        var best = storeKey ? parseInt(storageGet(storeKey) || "0", 10) : 0;
        if (storeKey && correct > best) { storageSet(storeKey, String(correct)); best = correct; }
        scoreLine.textContent = "Score: " + correct + " / " + items.length +
          (storeKey ? "  ·  best so far: " + Math.max(best, correct) : "");
      } else {
        scoreLine.textContent = answered + " of " + items.length + " classified";
      }
    }
    update();
  }

  window.Classify = { mount: mount };
})();
