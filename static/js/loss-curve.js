/*
 * Loss curve: a reading-progress marker for blog posts.
 *
 * A training-loss curve in the left margin, drawn the usual way round (steps left to right,
 * loss falling from top to bottom) but stretched tall. A dot (the optimizer) moves along it as
 * you scroll, each h2 section is a checkpoint, and the label underneath turns into
 * "minimum reached" at the end. Hovering or focusing the curve shows the sections as links.
 *
 * Harder sections make the loss spike, then recover, like a real training run. By default a
 * section's difficulty is measured from what it contains (display equations, interactive
 * figures, code blocks, inline maths). A post can override this in its front matter:
 *
 *   [extra]
 *   hard_sections = ["how-detection-decides", "writing-the-key"]   # heading ids
 *
 * Loaded on every blog post by templates/blog-page.html (page_template in content/blog/_index.md).
 * Styles live in sass/custom.scss (.lc-*). Does nothing on pages with fewer than three sections.
 */
(function () {
  "use strict";

  var SVG = "http://www.w3.org/2000/svg";
  var W = 150, H = 380, PAD = 8, STEPS = 300;
  var script = document.currentScript;

  function el(name, attrs) {
    var e = document.createElementNS(SVG, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  /* --------------------------------------------------------- difficulty */

  // Score each section by its content. Returns one value in [0, 1] per heading.
  function autoDifficulty(heads, article) {
    var score = heads.map(function () { return 0; });
    function sectionOf(node) { // index of the last heading before node, or -1
      var idx = -1;
      for (var i = 0; i < heads.length; i++) {
        if (heads[i].compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING) idx = i; else break;
      }
      return idx;
    }
    function add(selector, weight, filter) {
      article.querySelectorAll(selector).forEach(function (n) {
        if (filter && !filter(n)) return;
        var i = sectionOf(n);
        if (i >= 0) score[i] += weight;
      });
    }
    add(".katex-display", 1.0);                                   // display equations
    add("[data-widget]", 1.2);                                    // interactive figures
    add("pre", 0.6);                                              // code blocks
    add(".katex", 0.15, function (n) { return !n.closest(".katex-display"); }); // inline maths
    return score.map(function (s) { return s < 0.9 ? 0 : Math.min(1, 0.35 + s / 3.5); });
  }
  function manualDifficulty(heads) {
    var raw = script && script.getAttribute("data-hard");
    if (!raw) return null;
    var ids = raw.split(",").map(function (s) { return s.trim(); }).filter(Boolean);
    if (!ids.length) return null;
    return heads.map(function (hd) { return ids.indexOf(hd.id) >= 0 ? 1 : 0; });
  }

  /* ------------------------------------------------------------ the curve */

  // Loss at progress t in [0, 1]: a steady descent that flattens at the end, small fading
  // wiggles, and a spike (sharp rise, slower recovery) at the start of each hard section.
  function makeLoss(spikes) {
    return function (t) {
      var base = 0.06 + 0.94 * Math.pow(1 - t, 2);
      var wiggle = (0.018 * Math.sin(41 * t + 1.3) + 0.011 * Math.sin(97 * t + 0.4)) * (1 - 0.6 * t);
      var spike = 0;
      spikes.forEach(function (s) {
        var u = t - s.t;
        if (u > 0) spike += 0.3 * s.d * (1 - Math.exp(-u / 0.006)) * Math.exp(-u / 0.04);
      });
      return Math.min(1, Math.max(0, base + wiggle + spike));
    };
  }

  function mount() {
    var article = document.querySelector("main article") || document.querySelector("main");
    if (!article) return;
    var heads = Array.prototype.slice.call(article.querySelectorAll("h2[id]"));
    if (heads.length < 3) return;
    var difficulty = manualDifficulty(heads) || autoDifficulty(heads, article);

    var nav = document.createElement("nav");
    nav.className = "lc-wrap";
    nav.setAttribute("aria-label", "Sections");

    var svg = el("svg", { "class": "lc-curve", viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" });
    var rest = el("path", { "class": "lc-rest" }), done = el("path", { "class": "lc-done" });
    svg.appendChild(rest);
    svg.appendChild(done);
    var marks = heads.map(function () { var c = el("circle", { "class": "lc-mark", r: 2.2 }); svg.appendChild(c); return c; });
    var dot = el("circle", { "class": "lc-dot", r: 3.6 });
    svg.appendChild(dot);

    var label = document.createElement("div");
    label.className = "lc-label";
    label.textContent = "knowledge loss";

    var list = document.createElement("ol");
    list.className = "lc-list";
    var links = heads.map(function (hd) {
      var li = document.createElement("li"), a = document.createElement("a");
      a.href = "#" + hd.id;
      a.textContent = hd.textContent.replace(/[#¶🔗]\s*$/, "").trim();
      li.appendChild(a); list.appendChild(li);
      return a;
    });

    nav.appendChild(svg);
    nav.appendChild(label);
    nav.appendChild(list);
    document.body.appendChild(nav);

    var loss = null, layoutKey = "";
    function point(t) { // steps left to right, loss top (high) to bottom (low)
      return [PAD + t * (W - 2 * PAD), PAD + (1 - loss(t)) * (H - 2 * PAD)];
    }
    function pathFor(t0, t1) {
      var d = "", n = Math.max(2, Math.round(STEPS * (t1 - t0)));
      for (var i = 0; i <= n; i++) {
        var p = point(t0 + (t1 - t0) * i / n);
        d += (i ? "L" : "M") + p[0].toFixed(2) + " " + p[1].toFixed(2);
      }
      return d;
    }
    function progressAt(y, top, height) { return Math.min(1, Math.max(0, (y - top) / height)); }

    var last = "";
    function update() {
      var rect = article.getBoundingClientRect(), top = rect.top + window.scrollY, height = rect.height;
      var ts = heads.map(function (hd) { return progressAt(hd.getBoundingClientRect().top + window.scrollY, top, height); });

      // Rebuild the curve when the layout (section positions) changes, e.g. after images load.
      var lk = ts.map(function (x) { return x.toFixed(3); }).join(",");
      if (lk !== layoutKey) {
        layoutKey = lk;
        loss = makeLoss(ts.map(function (t, i) { return { t: t, d: difficulty[i] }; }).filter(function (s) { return s.d > 0; }));
        rest.setAttribute("d", pathFor(0, 1));
        marks.forEach(function (m, i) {
          var q = point(ts[i]);
          m.setAttribute("cx", q[0].toFixed(2)); m.setAttribute("cy", q[1].toFixed(2));
        });
        last = "";
      }

      var atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
      var t = atEnd ? 1 : progressAt(window.scrollY + window.innerHeight / 3, top, height);
      var idx = -1;
      ts.forEach(function (ht, i) { if (ht <= t) idx = i; });
      var key = t.toFixed(3) + "|" + idx;
      if (key === last) return;
      last = key;

      done.setAttribute("d", t > 0 ? pathFor(0, t) : "");
      var p = point(t);
      dot.setAttribute("cx", p[0].toFixed(2)); dot.setAttribute("cy", p[1].toFixed(2));
      marks.forEach(function (m, i) {
        m.setAttribute("class", "lc-mark" + (i < idx ? " lc-past" : i === idx ? " lc-now" : ""));
      });
      links.forEach(function (a, i) {
        if (i === idx) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
      });
      var finished = t >= 0.995;
      label.textContent = finished ? "minimum reached" : "knowledge loss";
      nav.classList.toggle("lc-min", finished);
      nav.classList.toggle("lc-on", window.scrollY + window.innerHeight / 3 >= top); // from the first paragraph
    }

    var queued = false;
    function onScroll() {
      if (queued) return;
      queued = true;
      requestAnimationFrame(function () { queued = false; update(); });
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    window.addEventListener("load", onScroll); // images and widgets can shift the layout
    update();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
