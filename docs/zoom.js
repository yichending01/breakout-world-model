// Click a picture or chart in the write-up to see it larger, over a shaded page. A click anywhere, the
// close button or Escape puts it away. The large view is a second <img> with the same file, so a clip
// or an animated diagram keeps playing in it. Nothing here touches the game or the contents list.
(() => {
  "use strict";

  const article = document.querySelector("article");
  if (!article || typeof HTMLDialogElement === "undefined") return;

  // A modal <dialog> brings the shaded backdrop, Escape to close, and focus that returns to the
  // picture afterwards.
  const box = document.createElement("dialog");
  box.className = "zoom";
  box.setAttribute("aria-label", "Enlarged picture");
  const close = document.createElement("button");
  close.type = "button";
  close.className = "zoom-close";
  close.setAttribute("aria-label", "Close");
  close.textContent = "×";
  const large = document.createElement("img");
  box.append(close, large);
  document.body.appendChild(box);

  const pictures = () => article.querySelectorAll("figure img");

  // The share of the window the large view may fill; demo.css uses the same two numbers.
  const FILL_W = 0.94, FILL_H = 0.9;

  function shape(img) {
    const w = img.naturalWidth || Number(img.getAttribute("width")) || img.width;
    const h = img.naturalHeight || Number(img.getAttribute("height")) || img.height;
    return w && h ? w / h : 0;
  }

  // How wide the picture would be in the large view. Where that is no wider than it already is on the
  // page (a phone, or a small window), a click does nothing and the picture is not marked as clickable.
  function largeWidth(img) {
    const ratio = shape(img);
    return ratio ? Math.min(innerWidth * FILL_W, innerHeight * FILL_H * ratio) : 0;
  }
  const worthIt = (img) => largeWidth(img) > img.getBoundingClientRect().width * 1.1;

  function markAll() {
    for (const img of pictures()) {
      const on = worthIt(img);
      img.classList.toggle("zoomable", on);
      if (on) img.tabIndex = 0; else img.removeAttribute("tabindex");
    }
  }

  function open(img) {
    const ratio = shape(img);
    if (!ratio || !worthIt(img)) return;
    large.src = img.currentSrc || img.src;
    large.alt = img.alt;
    large.style.setProperty("--ratio", ratio);
    // Charts are drawn for a white card, and pictures made of game pixels keep hard edges when enlarged.
    large.classList.toggle("on-white", !!img.closest(".chart-card"));
    large.classList.toggle("pixels", !!img.closest("figure.natural"));
    document.documentElement.classList.add("zoom-open"); // stops the page scrolling underneath
    box.showModal();
  }

  article.addEventListener("click", (event) => {
    const img = event.target.closest("figure img");
    if (img && article.contains(img)) open(img);
  });
  article.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const img = event.target.closest("figure img.zoomable");
    if (img) { event.preventDefault(); open(img); }
  });

  box.addEventListener("click", () => box.close());
  box.addEventListener("close", () => {
    document.documentElement.classList.remove("zoom-open");
    large.removeAttribute("src");
  });

  // Pictures load lazily, and their shape is only known for certain once they have.
  for (const img of pictures()) if (!img.complete) img.addEventListener("load", markAll, { once: true });
  addEventListener("resize", markAll);
  markAll();
})();
