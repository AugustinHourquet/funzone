# assets — shared lesson components

Only the orchestrator edits this folder. Builders use what is here. If a lesson needs something new and reusable, say so in your summary instead of inlining it.

| File | What it gives you |
|---|---|
| `course.css` | Base typography and layout. Classes: `.kicker`, `.subtitle`, `.win`, `.sidenote`, `.callout` (+ `.label`), `details.recall` (the **reveal toggle**; `.prompt` inside `summary`), `.ask`, `.source` (`.tag`, `.title`, `.why`), `nav.lesson-nav`, `.references`, `sup.cite`, `.math`, `.table-wrap`, `figure`. |
| `components.css` | `.exec` (Say it to an executive), `.deepdive` (Deep-dive question), `.lab` (lab pointer), `.pill`, plus styles for the three widgets below. |
| `quiz.css` + `quiz.js` | `Quiz.mount(el, {id, questions:[{q, options, answer, explain}]})`. Multiple choice, immediate feedback. |
| `classify.js` | `Classify.mount(el, {id, categories:[{key,label}], items:[{text, answer, explain}]})`. Sort items into categories. |
| `calculator.js` | `Calc.mount(el, {inputs:[{key,label,value,min,max,step,unit}], outputs:[{label, compute(v), format, state}]})`. Formatters in `Calc.fmt`. |
| `worksheet.js` | `Worksheet.mount(el, {id, title, fields:[{key,label,hint,rows}]})`. The 5-minute written exercise; saves locally; copies as Markdown. |

Usage details are in the header comment of each `.js` file.

## Lesson skeleton

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Short lesson name</title>
<link rel="stylesheet" href="../assets/course.css">
<link rel="stylesheet" href="../assets/components.css">
<link rel="stylesheet" href="../assets/quiz.css">
</head>
<body>
<main>

<p class="kicker">AGENTS101 · Lesson 01 · ~15 min · <a href="../reference/glossary.html">glossary</a></p>
<h1>Title</h1>
<p class="subtitle">One line.</p>

<div class="win"><strong>Today's win:</strong> the one observable thing.</div>

<details class="recall">
  <summary>Predict first (30 seconds)
    <span class="prompt">A question the lesson answers.</span>
  </summary>
  <p>Hold your guess. Section N answers it.</p>
</details>

<h2><span class="num">01</span>Section</h2>
<p>Claim.<sup class="cite"><a href="#ref-1">1</a></sup> First use of a term links to the
<a href="../reference/glossary.html#harness">harness</a> entry.</p>

<h2><span class="num">0N</span>Practice</h2>
<div id="practice"></div>          <!-- Classify / Calc / Worksheet -->

<h2><span class="num">0N</span>Quiz</h2>
<div id="quiz"></div>

<div class="lab">
  <span class="label">Optional lab · ~15 min</span>
  <p><code>cd labs/01-name &amp;&amp; uv run lab.py</code>. What you will turn and watch.</p>
</div>

<div class="exec">
  <span class="label">Say it to an executive</span>
  <p>Three sentences. Business terms only.</p>
</div>

<div class="deepdive">
  <span class="label">Deep-dive question</span>
  <p class="question">One hard technical interview question.</p>
  <details class="recall">
    <summary>Model answer <span class="prompt">Answer out loud first.</span></summary>
    <p>Answer.</p>
  </details>
</div>

<div class="source">
  <span class="tag">Read</span>
  <span class="title"><a href="https://…">Primary source</a></span>
  <span class="why">Why this one. Optional, outside the 15 minutes.</span>
</div>

<p class="ask">Stuck or curious? Ask your teacher (the agent) a follow-up question. That is what it is for.</p>

<div class="references">
  <ol>
    <li id="ref-1">Author, <a href="https://…">“Title”</a>, date. Section.</li>
  </ol>
</div>

<nav class="lesson-nav">
  <span>← previous</span>
  <a href="../reference/glossary.html">Glossary</a>
  <a href="0002-name.html">Next: … →</a>
</nav>

</main>
<script src="../assets/quiz.js"></script>
<script src="../assets/classify.js"></script>
<script>/* mount calls */</script>
</body>
</html>
```

## Conventions
- Lessons live in `lessons/0001-<name>.html`; link assets as `../assets/…`, glossary as `../reference/glossary.html#<id>`, labs as `../labs/NN-<name>/`.
- Glossary anchor ids are the kebab-case term (`#harness`, `#lethal-trifecta`, `#ttft`).
- Do not add `<style>` blocks or inline scripts beyond mount calls.
