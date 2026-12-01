/* ==========================================================================
   quiz.js — reusable multiple-choice quiz with immediate feedback.

   Usage in a lesson:
     <link rel="stylesheet" href="../assets/quiz.css">
     <div id="quiz-1"></div>
     <script src="../assets/quiz.js"></script>
     <script>
       Quiz.mount(document.getElementById("quiz-1"), {
         id: "lesson-0001",               // used to remember the best score
         questions: [
           { q: "Question text (HTML ok)",
             options: ["A", "B", "C", "D"],  // keep options equal length
             answer: 1,                       // index of the correct option
             explain: "Why the answer is right (HTML ok)" }
         ]
       });
     </script>

   Authoring rules (from the teaching workspace):
     - every option has the same number of words, near-equal characters
     - vary the position of the correct answer between questions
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
    var questions = config.questions || [];
    var storeKey = config.id ? "quiz-best:" + config.id : null;
    root.classList.add("quiz");
    root.innerHTML = "";

    var answered = 0, correct = 0;
    var cards = [];

    var scoreLine = el("p", { class: "quiz-score", "aria-live": "polite" });

    questions.forEach(function (item, qi) {
      var card = el("div", { class: "quiz-card" });
      card.appendChild(el("p", { class: "quiz-q" },
        '<span class="quiz-n">' + (qi + 1) + "/" + questions.length + "</span> " + item.q));

      var list = el("div", { class: "quiz-options", role: "group" });
      var feedback = el("div", { class: "quiz-feedback", "aria-live": "polite" });

      item.options.forEach(function (opt, oi) {
        var btn = el("button", { type: "button", class: "quiz-option" },
          '<span class="quiz-letter">' + "ABCDEFG"[oi] + "</span><span>" + opt + "</span>");
        btn.addEventListener("click", function () {
          if (card.dataset.done) return;
          card.dataset.done = "1";
          var isRight = oi === item.answer;
          answered += 1;
          if (isRight) correct += 1;
          Array.prototype.forEach.call(list.children, function (b, bi) {
            b.disabled = true;
            if (bi === item.answer) b.classList.add("is-correct");
          });
          if (!isRight) btn.classList.add("is-wrong");
          feedback.innerHTML =
            '<strong class="' + (isRight ? "good" : "bad") + '">' +
            (isRight ? "Correct." : "Not quite.") + "</strong> " + (item.explain || "");
          feedback.classList.add("shown");
          updateScore();
        });
        list.appendChild(btn);
      });

      card.appendChild(list);
      card.appendChild(feedback);
      root.appendChild(card);
      cards.push(card);
    });

    var controls = el("div", { class: "quiz-controls" });
    var reset = el("button", { type: "button", class: "quiz-reset" }, "Reset quiz");
    reset.addEventListener("click", function () { mount(root, config); });
    controls.appendChild(scoreLine);
    controls.appendChild(reset);
    root.appendChild(controls);

    function updateScore() {
      var best = storeKey ? parseInt(storageGet(storeKey) || "0", 10) : 0;
      if (answered === questions.length) {
        if (storeKey && correct > best) { storageSet(storeKey, String(correct)); best = correct; }
        scoreLine.textContent = "Score: " + correct + " / " + questions.length +
          (storeKey ? "  ·  best so far: " + Math.max(best, correct) : "") +
          (correct < questions.length ? "  ·  re-read the explanations, then reset and retry tomorrow." : "  ·  nicely done.");
      } else {
        scoreLine.textContent = answered + " of " + questions.length + " answered";
      }
    }
    updateScore();
  }

  window.Quiz = { mount: mount };
})();
