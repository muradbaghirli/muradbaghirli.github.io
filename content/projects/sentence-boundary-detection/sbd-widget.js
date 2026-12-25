/*
 * Interactive feature figure for the sentence boundary detection project page, drawn in the
 * hand-sketched Excalidraw style of the original diagram (Excalifont, same colors).
 *
 * Click one of the three periods in the example sentence to see the 28 numbers the model gets
 * for it: 19 encoded context characters and 9 flags. The vectors are not computed here. They were
 * produced once by the project's own FeatureExtractor.get_char_features (left and right window 9)
 * and pasted below, so the figure always matches the real code.
 *
 * Where the window runs past the start or end of the text, the code fills the slot with a random
 * letter code (np.random.choice over the alphabet codes). Those slots are drawn dashed, and their
 * numbers come from one run.
 *
 * Mounted on <div class="sbd-widget" data-widget="sbd-features">. The div's static images stay as
 * the fallback when JavaScript is off. Styles: sbd-widget.css.
 */
(function () {
  "use strict";

  var TEXT = "Prof. Əliyev bu barədə məlumat verdi. Sonra iclas bağlandı.";

  var FLAGS = ["abbreviation", "terminator type", "quotes balanced", "word complete",
    "next is lowercase", "in list item", "; inside list", "near colon", "next word upper"];

  // pos: index of the period in TEXT. window: the 19 characters (null = outside the text).
  var CANDIDATES = [
    { pos: 4, boundary: false, label: "abbreviation", name: "the period after \u201cProf\u201d",
      window: [null, null, null, null, null, "P", "r", "o", "f", ".", " ", "Ə", "l", "i", "y", "e", "v", " ", "b"],
      vector: [12, 7, 30, 14, 3, 23, 24, 21, 8, -1, -3, 7, 18, 14, 31, 6, 30, -3, 2, 1, 1, 1, 1, 0, 0, 0, 0, 1],
      note: "Not a sentence end. The flags match the real boundary after \u201cverdi\u201d everywhere except the abbreviation flag, the signal that separates it from a real boundary." },
    { pos: 36, boundary: true, label: "boundary", name: "the period after \u201cverdi\u201d",
      window: ["m", "a", "t", " ", "v", "e", "r", "d", "i", ".", " ", "S", "o", "n", "r", "a", " ", "i", "c"],
      vector: [19, 1, 27, -3, 30, 6, 24, 5, 14, -1, -3, 25, 21, 20, 24, 1, -3, 14, 3, 0, 1, 1, 1, 0, 0, 0, 0, 1],
      note: "A sentence end: not an abbreviation, and the next word starts with a capital letter." },
    { pos: 58, boundary: true, label: "boundary", name: "the last period",
      window: [" ", "b", "a", "ğ", "l", "a", "n", "d", "ı", ".", null, null, null, null, null, null, null, null, null],
      vector: [-3, 2, 1, 10, 18, 1, 20, 5, 13, -1, 24, 21, 33, 2, 17, 31, 3, 8, 11, 0, 1, 1, 1, 0, 0, 0, 0, 0],
      note: "Also a sentence end. Nothing follows it, so the 9 right slots fall outside the text (dashed: the code fills them with random letter codes) and \u201cnext word upper\u201d is 0." }
  ];

  function h(tag, attrs, kids) {
    var e = document.createElement(tag);
    if (attrs) for (var k in attrs) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "class") e.className = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    (kids || []).forEach(function (c) { if (c != null) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function num(v) { return v < 0 ? "\u2212" + (-v) : String(v); } // typographic minus
  // A small fixed tilt per box, so the row looks hand-drawn rather than ruled.
  function tilt(el, i) { el.style.transform = "rotate(" + (((i * 37) % 7) - 3) * 0.25 + "deg)"; }
  function kind(ch) {
    if (ch === null) return "out";
    if (ch === ".") return "term";
    if (ch === " ") return "ws";
    return "letter";
  }

  function mount(root) {
    var sel = 1;

    // 1. The sentence, with each period as a button and its verdict hanging below.
    var sentence = h("div", { class: "sbd-sentence" });
    var buttons = [], last = 0;
    CANDIDATES.forEach(function (c, i) {
      var before = TEXT.slice(last, c.pos), cut = before.lastIndexOf(" ") + 1;
      sentence.appendChild(document.createTextNode(before.slice(0, cut)));
      var b = h("button", { type: "button", class: "sbd-dot", "aria-label": "period " + (i + 1) + ": " + c.label }, [
        h("span", { class: "sbd-dot-box", text: "." }),
        h("span", { class: "sbd-stem", "aria-hidden": "true" }),
        h("span", { class: "sbd-verdict " + (c.boundary ? "sbd-yes" : "sbd-no"), text: (c.boundary ? "\u2713 " : "\u2717 ") + c.label })
      ]);
      tilt(b.firstChild, i + 2);
      b.addEventListener("click", function () { sel = i; draw(); });
      buttons.push(b);
      // Keep the word and its period together so a line never breaks between them.
      sentence.appendChild(h("span", { class: "sbd-word" }, [before.slice(cut), b]));
      last = c.pos + 1;
    });
    sentence.appendChild(document.createTextNode(TEXT.slice(last)));

    // 2. Context window (19 boxes) and flags (9 boxes), each under a bracket.
    var cells = [];
    var win = h("div", { class: "sbd-cells sbd-win" });
    for (var k = 0; k < 19; k++) {
      var ch = h("span", { class: "sbd-ch" }), code = h("span", { class: "sbd-code" });
      var cell = h("div", { class: "sbd-cell" }, [ch, code]);
      tilt(cell, k); cells.push({ cell: cell, ch: ch, code: code }); win.appendChild(cell);
    }
    var flags = FLAGS.map(function (name, k) {
      var box = h("div", { class: "sbd-flag" }), lab = h("span", { class: "sbd-flag-name", text: name });
      tilt(box, k + 5);
      return { box: box, lab: lab, col: h("div", { class: "sbd-flag-col" }, [box, h("div", { class: "sbd-flag-lab" }, [lab])]) };
    });
    var flagRow = h("div", { class: "sbd-cells sbd-flagrow" }, flags.map(function (f) { return f.col; }));

    var example = h("span", { class: "sbd-example" });
    var note = h("p", { class: "sbd-note" });

    root.replaceChildren(
      h("div", { class: "sbd-step-row" }, [
        h("p", { class: "sbd-step", text: "1. Find candidate terminators" }),
        h("p", { class: "sbd-aside", text: "only these positions are classified. Click one." })
      ]),
      sentence,
      h("p", { class: "sbd-step" }, ["2. Build a 28-dim feature vector for each candidate ", example]),
      h("div", { class: "sbd-vec" }, [
        h("div", { class: "sbd-part sbd-part-win" }, [
          h("div", { class: "sbd-brackets" }, [
            h("span", { class: "sbd-br sbd-br-side", text: "9 left" }),
            h("span", { class: "sbd-br-cand", text: "candidate" }),
            h("span", { class: "sbd-br sbd-br-side", text: "9 right" })
          ]),
          win,
          h("p", { class: "sbd-caption", text: "context window, 19 dims, each character encoded as an integer" })
        ]),
        h("div", { class: "sbd-part sbd-part-flags" }, [
          h("div", { class: "sbd-brackets" }, [h("span", { class: "sbd-br", text: "9 linguistic flags" })]),
          flagRow
        ])
      ]),
      note,
      h("div", { class: "sbd-legend" }, [
        h("span", null, [h("i", { class: "sbd-key sbd-key-letter" }), "Azerbaijani letter \u2192 1\u202633 (a=1, ə=7, v=30 \u2026)"]),
        h("span", null, [h("i", { class: "sbd-key sbd-key-ws" }), "whitespace \u2192 \u22123"]),
        h("span", null, [h("i", { class: "sbd-key sbd-key-term" }), "terminator \u2192 \u22121"]),
        h("span", null, [h("i", { class: "sbd-key sbd-key-flag" }), "flag on (1)"])
      ]),
      h("p", { class: "sbd-small", text: "digits \u2192 0, punctuation \u2192 \u22124, other \u2192 \u22125. Terminator type: +1 for . ! ? and newline, \u22121 for quotes ; :, 0 otherwise." })
    );

    function draw() {
      var c = CANDIDATES[sel], ref = CANDIDATES[1];
      buttons.forEach(function (b, i) {
        b.classList.toggle("sbd-on", i === sel);
        b.setAttribute("aria-pressed", i === sel ? "true" : "false");
      });
      example.textContent = "(example: " + c.name + ")";
      cells.forEach(function (x, k) {
        var chr = c.window[k];
        x.cell.className = "sbd-cell sbd-" + kind(chr);
        x.ch.textContent = chr === null ? "" : chr === " " ? "_" : chr;
        x.code.textContent = num(c.vector[k]);
      });
      flags.forEach(function (f, k) {
        var v = c.vector[19 + k], diff = sel !== 1 && v !== ref.vector[19 + k];
        f.box.textContent = num(v);
        f.box.classList.toggle("sbd-flag-on", v !== 0);
        f.box.classList.toggle("sbd-flag-diff", diff);
        f.lab.classList.toggle("sbd-flag-diff", diff);
      });
      note.textContent = c.note;
    }
    draw();
  }

  function init() { document.querySelectorAll('[data-widget="sbd-features"]').forEach(mount); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
