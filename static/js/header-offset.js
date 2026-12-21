// Keeps --header-h equal to the sticky header's height, so jumping to a heading (table of
// contents, loss-curve list, #links) lands it just below the header instead of under it.
// The header's height changes with screen width (the nav can wrap), so it is measured, not fixed.
(function () {
  var header = document.querySelector("header");
  if (!header) return;
  function update() {
    document.documentElement.style.setProperty("--header-h", header.getBoundingClientRect().height + "px");
  }
  update();
  if ("ResizeObserver" in window) new ResizeObserver(update).observe(header);
  else window.addEventListener("resize", update);
})();
