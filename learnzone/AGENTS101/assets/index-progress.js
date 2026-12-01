// AGENTS101 index: lesson checkboxes, progress rail, coming-next rail.
// Adapted from LLM101/assets/index-progress.js. Here one table row is one lesson
// (keyed by its href), and the fourth column links the lab, if any.
// Progress lives in this browser's localStorage as { lessonHref: timestampMs }.
(() => {
  const KEY = "learnzone:agents101:progress:v1";
  const MIN_PER_LESSON = 15; // hard cap per lesson; labs are extra

  const load = () => {
    try {
      const v = JSON.parse(localStorage.getItem(KEY) || "{}");
      return v && typeof v === "object" && !Array.isArray(v) ? v : {};
    } catch { return {}; }
  };
  const save = () => {
    try { localStorage.setItem(KEY, JSON.stringify(done)); } catch { /* private mode etc. */ }
  };
  let done = load();

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const splitTitle = (t) => {
    const m = t.match(/^(\d{4})\s*·\s*(.*)$/);
    return m ? { no: m[1], name: m[2] } : { no: "", name: t };
  };

  // ---------- Build the model from the existing tables ----------
  const main = document.querySelector("main");
  const groups = [];
  const topics = new Map();
  const lessons = [];
  const boxes = []; // { input, lesson }

  main.querySelectorAll("table").forEach((table) => {
    const h2 = table.previousElementSibling;
    const group = { id: h2.id, name: h2.textContent.trim(), h2, lessons: [] };
    group.count = el("span", "h2-count");
    h2.appendChild(group.count);
    groups.push(group);

    table.querySelectorAll("tbody tr").forEach((tr) => {
      const [numTd, nameTd, lessonTd, cheatTd] = tr.cells;
      const links = [...lessonTd.querySelectorAll("a")];
      if (!links.length) return;
      const key = links[0].getAttribute("href");
      const cheat = cheatTd && cheatTd.querySelector("a");
      const topic = {
        key,
        num: numTd.textContent.trim(),
        name: nameTd.textContent.trim(),
        cheat: cheat ? cheat.getAttribute("href") : null,
        tr,
        lessons: [],
      };
      topics.set(key, topic);

      lessonTd.textContent = "";
      links.forEach((a, i) => {
        const lesson = { href: a.getAttribute("href"), title: a.textContent.trim(), topic, group, index: i };
        const row = el("div", "lesson");
        const input = document.createElement("input");
        input.type = "checkbox";
        input.setAttribute("aria-label", `Mark “${lesson.title}” (${topic.name}) as done`);
        row.append(input, a);
        lessonTd.appendChild(row);
        lesson.row = row;
        boxes.push({ input, lesson });
        topic.lessons.push(lesson);
        group.lessons.push(lesson);
        lessons.push(lesson);
      });
    });
  });

  // Suggested study order (topic level), expanded to lessons.
  const orderItems = [...document.querySelectorAll("#suggested-order ol > li")]
    .map((li) => {
      const a = li.querySelector("a");
      return a ? { li, key: a.getAttribute("href") } : null;
    })
    .filter(Boolean);
  const ordered = orderItems.flatMap(({ key }) => (topics.get(key) ? topics.get(key).lessons : []));
  lessons.forEach((l) => { if (!ordered.includes(l)) ordered.push(l); });

  const isDone = (l) => Boolean(done[l.href]);
  const topicDone = (t) => t.lessons.every(isDone);
  const topicStarted = (t) => t.lessons.some(isDone) && !topicDone(t);

  // ---------- Recommendation ----------
  function recommend() {
    const pending = ordered.filter((l) => !isDone(l));
    if (!pending.length) return null;
    // Finish a half-done topic before opening a new one.
    const resume = pending.find((l) => topicStarted(l.topic));
    const next = resume || pending[0];
    const why = resume
      ? "Finish what you started"
      : lessons.some(isDone) ? "Next in the suggested order" : "Start here";
    const sameTopic = next.topic.lessons.filter((l) => l !== next && !isDone(l));
    const rest = pending.filter((l) => l !== next && l.topic !== next.topic);
    return { next, why, then: [...sameTopic, ...rest].slice(0, 3) };
  }

  function lastCompletedTopic() {
    let best = null, bestT = -1;
    topics.forEach((t) => {
      if (!topicDone(t) || !t.cheat) return;
      const ts = Math.max(...t.lessons.map((l) => Number(done[l.href]) || 0));
      if (ts > bestT) { bestT = ts; best = t; }
    });
    return best;
  }

  // ---------- Mutations ----------
  function setDone(lesson, value) {
    if (value) done[lesson.href] = Date.now();
    else delete done[lesson.href];
    save();
    render();
  }

  boxes.forEach(({ input, lesson }) => {
    input.addEventListener("change", () => setDone(lesson, input.checked));
  });

  document.getElementById("p-reset").addEventListener("click", () => {
    if (!lessons.some(isDone)) return;
    if (!confirm("Clear all lesson checkmarks?")) return;
    done = {};
    save();
    render();
  });

  window.addEventListener("storage", (e) => {
    if (e.key === KEY) { done = load(); render(); }
  });

  // ---------- Render ----------
  const $ = (id) => document.getElementById(id);

  function renderProgress() {
    const n = lessons.filter(isDone).length;
    const total = lessons.length;
    const pct = total ? Math.round((n / total) * 100) : 0;
    $("p-done").textContent = n;
    $("p-total").textContent = total;
    $("p-pct").textContent = pct + "%";
    const leftMin = (total - n) * MIN_PER_LESSON;
    $("p-left").textContent = leftMin ? `≈ ${Math.round(leftMin / 6) / 10} h to go` : "all done";
    const bar = $("p-bar");
    bar.setAttribute("aria-valuemax", total);
    bar.setAttribute("aria-valuenow", n);
    bar.firstElementChild.style.width = pct + "%";

    const list = $("p-groups");
    list.textContent = "";
    groups.forEach((g) => {
      const gn = g.lessons.filter(isDone).length;
      const gt = g.lessons.length;
      const li = el("li");
      if (gn === gt) li.classList.add("is-complete");
      const a = el("a");
      a.href = "#" + g.id;
      a.append(el("span", "g-name", g.name), el("span", "g-count", `${gn} / ${gt}`));
      const b = el("div", "bar thin");
      const fill = el("span");
      fill.style.width = (gt ? (gn / gt) * 100 : 0) + "%";
      b.appendChild(fill);
      li.append(a, b);
      list.appendChild(li);

      g.count.textContent = `${gn} / ${gt}`;
      g.count.classList.toggle("is-complete", gn === gt);
    });
  }

  function renderNext() {
    const box = $("next");
    box.textContent = "";
    const rec = recommend();

    if (!rec) {
      box.append(el("p", "all-done", "All lessons done."),
        el("p", "next-why", "Reread the interview cheat sheet and rehearse the 15-minute design review out loud."));
    } else {
      const { next, why, then } = rec;
      const t = splitTitle(next.title);
      box.appendChild(el("p", "next-why", why));
      const card = el("a", "next-card");
      card.href = next.href;
      card.append(
        el("span", "nt", `${next.topic.num} · ${next.topic.name}`),
        el("span", "nn", t.name),
        el("span", "nm", next.topic.cheat ? "~15 min + optional lab →" : "~15 min →")
      );
      box.appendChild(card);

      const lab = el("label", "next-done");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.addEventListener("change", () => setDone(next, cb.checked));
      lab.append(cb, document.createTextNode("Mark as done"));
      box.appendChild(lab);

      if (then.length) {
        box.appendChild(el("p", "rail-label", "After that"));
        const ol = el("ol", "then");
        then.forEach((l) => {
          const li = el("li");
          const a = el("a");
          a.href = l.href;
          a.append(el("span", "tt", `${l.topic.num} · ${l.topic.name}`), document.createTextNode(splitTitle(l.title).name));
          li.appendChild(a);
          ol.appendChild(li);
        });
        box.appendChild(ol);
      }
    }

    const recent = lastCompletedTopic();
    if (recent) {
      box.appendChild(el("p", "rail-label", "Last lab"));
      const p = el("p", "review");
      const a = el("a", null, `${recent.num} · ${recent.name}: lab`);
      a.href = recent.cheat;
      p.appendChild(a);
      box.appendChild(p);
    }
    return rec;
  }

  function renderInline(rec) {
    boxes.forEach(({ input, lesson }) => {
      input.checked = isDone(lesson);
      lesson.row.classList.toggle("is-done", input.checked);
    });
    topics.forEach((t) => t.tr.classList.toggle("is-complete", topicDone(t)));
    orderItems.forEach(({ li, key }) => {
      const t = topics.get(key);
      li.classList.toggle("is-complete", Boolean(t && topicDone(t)));
      const old = li.querySelector(".next-tag");
      if (old) old.remove();
      if (rec && t === rec.next.topic) {
        li.querySelector("a").after(el("span", "next-tag", "next"));
      }
    });
  }

  function render() {
    renderProgress();
    renderInline(renderNext());
  }

  render();
})();
