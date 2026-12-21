/*
 * Loss curve: a reading-progress marker for blog posts and project pages.
 *
 * A training-loss curve in the left margin, drawn the usual way round (steps left to right,
 * loss falling from top to bottom) but stretched tall. A dot (the optimizer) moves along it as
 * you scroll, each h2 section is a checkpoint, and the label underneath turns into
 * "minimum reached" at the end. Hovering or focusing the curve shows the sections as links,
 * and clicking anywhere on the curve scrolls to that point of the post (a faint dot previews it).
 *
 * Harder sections make the loss spike, then recover, like a real training run. By default a
 * section's difficulty is measured from what it contains (display equations, interactive
 * figures, code blocks, inline maths). A post can override this in its front matter:
 *
 *   [extra]
 *   hard_sections = ["how-detection-decides", "writing-the-key"]   # heading ids
 *
 * To put a spike at an exact spot instead of a section start (say, a dense figure), put an empty
 * marker just before it. A page can have several:
 *
 *   <span class="loss-spike"></span>
 *
 * A marker spikes as high as a hard section. Give it data-strength to change that, for example
 * 0.5 for a slight spike or 1.8 for a strong one:
 *
 *   <span class="loss-spike" data-strength="0.5"></span>
 *
 * By default the minimum is reached at the end of the article. To reach it earlier (say, before
 * the credits and references), put an empty marker where the reader should hit the minimum:
 *
 *   <span id="loss-minimum"></span>
 *
 * The curve has the shape of a validation loss: a steep drop at the start, then a slow,
 * flattening descent. The steep part ends at <span id="loss-knee"></span> if the post has one
 * (put it where the intro has set up the question), otherwise a short way into the post.
 *
 * Loaded on every blog post and project page by templates/blog-page.html (page_template in
 * content/blog/_index.md and content/projects/_index.md).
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

  // Loss at progress t in [0, 1], shaped like a validation loss: a small fast decay that is
  // mostly spent by the knee k, on top of a slow decay that carries most of the descent and
  // flattens towards the minimum at t = 1 (the loss is about halfway down at the knee). Small
  // fading wiggles, and a spike (sharp rise, slower recovery) at the start of each hard section.
  var FLOOR = 0.06, SLOW = 0.7, TAU_SLOW = 0.55;
  function makeLoss(spikes, k) {
    var tauFast = Math.max(0.03, k / 2), tail = Math.exp(-1 / TAU_SLOW);
    return function (t) {
      var fast = (1 - FLOOR - SLOW) * Math.exp(-t / tauFast);
      var slow = SLOW * (Math.exp(-t / TAU_SLOW) - tail) / (1 - tail); // reaches 0 exactly at t = 1
      var wiggle = (0.012 * Math.sin(41 * t + 1.3) + 0.008 * Math.sin(97 * t + 0.4)) * (1 - 0.6 * t);
      var spike = 0;
      spikes.forEach(function (s) {
        var u = t - s.t;
        if (u > 0) spike += 0.18 * s.d * (1 - Math.exp(-u / 0.006)) * Math.exp(-u / 0.04);
      });
      return Math.min(1, Math.max(0, FLOOR + fast + slow + wiggle * Math.min(1, t / 0.05) + spike));
    };
  }

  function mount() {
    var article = document.querySelector("main article") || document.querySelector("main");
    if (!article) return;
    var heads = Array.prototype.slice.call(article.querySelectorAll("h2[id]"));
    if (heads.length < 3) return;
    var minMark = article.querySelector("#loss-minimum"); // optional: where the curve bottoms out
    var kneeMark = article.querySelector("#loss-knee");   // optional: where the steep drop ends
    var spikeMarks = Array.prototype.slice.call(article.querySelectorAll(".loss-spike")); // optional: extra spikes
    var difficulty = manualDifficulty(heads) || autoDifficulty(heads, article);

    var nav = document.createElement("nav");
    nav.className = "lc-wrap";
    nav.setAttribute("aria-label", "Sections");

    var svg = el("svg", { "class": "lc-curve", viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" });
    var rest = el("path", { "class": "lc-rest" }), done = el("path", { "class": "lc-done" });
    svg.appendChild(rest);
    svg.appendChild(done);
    var marks = heads.map(function () { var c = el("circle", { "class": "lc-mark", r: 2.2 }); svg.appendChild(c); return c; });
    var ghost = el("circle", { "class": "lc-ghost", r: 3.2 }); // where a click would take you
    svg.appendChild(ghost);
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

    // A one-line hint under the post's table of contents. CSS shows it only on screens wide
    // enough for the curve, so phone readers never see a pointer to something that isn't there.
    var toc = article.querySelector(".toc-container");
    if (toc) {
      var tip = document.createElement("p");
      tip.className = "lc-tip";
      tip.textContent = "# hover the loss curve on the left to jump between sections";
      toc.appendChild(tip);
    }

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
    // Progress of a page position y. The reading line sits a third of the way down the screen,
    // so on page load it may already be below the article top: progress 0 starts wherever the
    // line is at that moment, and the dot always starts at the top of the curve.
    function progressAt(y, start, end) { return Math.min(1, Math.max(0, (y - start) / Math.max(1, end - start))); }

    // Click on the curve: jump so the reading line lands at that point of the post.
    var span = { start: 0, end: 1 };
    function tAt(ev) {
      var r = svg.getBoundingClientRect(), x = (ev.clientX - r.left) * W / r.width;
      return Math.min(1, Math.max(0, (x - PAD) / (W - 2 * PAD)));
    }
    svg.addEventListener("click", function (ev) {
      var y = span.start + tAt(ev) * (span.end - span.start) - window.innerHeight / 3;
      var smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.scrollTo({ top: Math.max(0, y), behavior: smooth ? "smooth" : "auto" });
    });
    svg.addEventListener("mousemove", function (ev) {
      if (!loss) return;
      var q = point(tAt(ev));
      ghost.setAttribute("cx", q[0].toFixed(2)); ghost.setAttribute("cy", q[1].toFixed(2));
      ghost.classList.add("lc-show");
    });
    svg.addEventListener("mouseleave", function () { ghost.classList.remove("lc-show"); });

    var last = "";
    function update() {
      var rect = article.getBoundingClientRect(), top = rect.top + window.scrollY;
      var end = minMark ? minMark.getBoundingClientRect().top + window.scrollY : top + rect.height; // progress 1
      var start = Math.max(top, window.innerHeight / 3); // the reading line's position at the top of the page
      span.start = start; span.end = end;
      var ts = heads.map(function (hd) { return progressAt(hd.getBoundingClientRect().top + window.scrollY, start, end); });

      // Rebuild the curve when the layout (section positions) changes, e.g. after images load.
      var k = kneeMark ? progressAt(kneeMark.getBoundingClientRect().top + window.scrollY, start, end) : 0.12;
      var extra = spikeMarks.map(function (m) { return progressAt(m.getBoundingClientRect().top + window.scrollY, start, end); });
      var extraD = spikeMarks.map(function (m) { var v = parseFloat(m.getAttribute("data-strength")); return isNaN(v) ? 1 : v; });
      var lk = ts.concat(extra).map(function (x) { return x.toFixed(3); }).join(",") + "|" + k.toFixed(3);
      if (lk !== layoutKey) {
        layoutKey = lk;
        loss = makeLoss(ts.map(function (t, i) { return { t: t, d: difficulty[i] }; }).filter(function (s) { return s.d > 0; })
          .concat(extra.map(function (t, i) { return { t: t, d: extraD[i] }; })), k);
        rest.setAttribute("d", pathFor(0, 1));
        marks.forEach(function (m, i) {
          var q = point(ts[i]);
          m.setAttribute("cx", q[0].toFixed(2)); m.setAttribute("cy", q[1].toFixed(2));
        });
        last = "";
      }

      var atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
      var t = atEnd ? 1 : progressAt(window.scrollY + window.innerHeight / 3, start, end);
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
