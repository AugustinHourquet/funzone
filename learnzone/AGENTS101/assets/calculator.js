/* ==========================================================================
   calculator.js — small live calculator: number inputs in, derived values out.

   Usage:
     <link rel="stylesheet" href="../assets/components.css">
     <div id="calc-1"></div>
     <script src="../assets/calculator.js"></script>
     <script>
       Calc.mount(document.getElementById("calc-1"), {
         inputs: [
           { key: "tasks", label: "Tasks per month", value: 10000, min: 0, step: 100, unit: "tasks" }
         ],
         outputs: [
           { label: "Monthly cost",
             compute: function (v) { return v.tasks * 0.02; },   // v = { key: number }
             format: Calc.fmt.money("EUR"),                       // optional
             state: function (x, v) { return x > 0 ? "good" : "bad"; } }  // optional
         ]
       });
     </script>
   Formatters: Calc.fmt.money(code), Calc.fmt.number(digits), Calc.fmt.percent(digits),
   Calc.fmt.unit(suffix, digits).
   ========================================================================== */
(function () {
  "use strict";

  function el(tag, attrs, html) {
    var node = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (html != null) node.innerHTML = html;
    return node;
  }
  function num(x, digits) {
    if (!isFinite(x)) return "n/a";
    return x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }

  var fmt = {
    number: function (digits) { return function (x) { return num(x, digits || 0); }; },
    money: function (code, digits) {
      return function (x) { return num(x, digits == null ? 2 : digits) + " " + (code || "EUR"); };
    },
    percent: function (digits) { return function (x) { return num(x * 100, digits || 0) + "%"; }; },
    unit: function (suffix, digits) { return function (x) { return num(x, digits || 0) + " " + suffix; }; }
  };

  var counter = 0;

  function mount(root, config) {
    var inputs = config.inputs || [];
    var outputs = config.outputs || [];
    var uid = "calc" + (counter += 1);
    root.classList.add("calc");
    root.innerHTML = "";

    var grid = el("div", { class: "calc-grid" });
    var fields = {};
    inputs.forEach(function (inp) {
      var id = uid + "-" + inp.key;
      var label = el("label", { for: id }, inp.label +
        (inp.unit ? '<span class="unit">' + inp.unit + "</span>" : ""));
      var attrs = { id: id, type: "number", value: String(inp.value), inputmode: "decimal" };
      if (inp.min != null) attrs.min = String(inp.min);
      if (inp.max != null) attrs.max = String(inp.max);
      attrs.step = inp.step != null ? String(inp.step) : "any";
      var field = el("input", attrs);
      field.addEventListener("input", render);
      fields[inp.key] = field;
      grid.appendChild(label);
      grid.appendChild(field);
    });
    root.appendChild(grid);

    var out = el("dl", { class: "calc-out", "aria-live": "polite" });
    var cells = outputs.map(function (o) {
      out.appendChild(el("dt", null, o.label));
      var dd = el("dd");
      out.appendChild(dd);
      return dd;
    });
    root.appendChild(out);

    function render() {
      var v = {};
      inputs.forEach(function (inp) {
        var x = parseFloat(fields[inp.key].value);
        v[inp.key] = isFinite(x) ? x : 0;
      });
      outputs.forEach(function (o, i) {
        var x;
        try { x = o.compute(v); } catch (e) { x = NaN; }
        cells[i].textContent = (o.format || fmt.number(2))(x);
        cells[i].className = "";
        if (o.state) {
          var s = o.state(x, v);
          if (s) cells[i].classList.add("is-" + s);
        }
      });
    }
    render();
  }

  window.Calc = { mount: mount, fmt: fmt };
})();
