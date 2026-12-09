// The contents list beside the write-up. It is built from the page's own headings, so it cannot fall
// out of step with them, and it marks the section being read. A heading that is too long for the
// list gives a shorter name in data-toc. Nothing here touches the game.
(() => {
  "use strict";

  const list = document.getElementById("toc-list"), box = document.getElementById("toc-box");
  if (!list || !box) return;
  const nav = box.closest("nav");

  const entries = []; // { target, link }, in page order

  function addEntry(parent, target, text) {
    const item = document.createElement("li"), link = document.createElement("a");
    link.href = `#${target.id}`;
    link.textContent = text;
    item.appendChild(link);
    parent.appendChild(item);
    entries.push({ target, link });
    return item;
  }

  const demo = document.getElementById("demo");
  if (demo) addEntry(list, demo, "Play it");

  let sublist = null;
  for (const heading of document.querySelectorAll("article h2[id], article h3[id]")) {
    if (heading.tagName === "H2") {
      const item = addEntry(list, heading, heading.dataset.toc || heading.textContent);
      sublist = document.createElement("ul");
      item.appendChild(sublist);
    } else if (sublist) {
      addEntry(sublist, heading, heading.dataset.toc || heading.textContent);
    }
  }
  for (const empty of list.querySelectorAll("ul:empty")) empty.remove();

  // Wide screens show the list open beside the text; narrow ones fold it into one line above the title.
  const wide = matchMedia("(min-width: 901px)"); // the same width as in demo.css
  const place = () => { box.open = wide.matches; };
  place();
  wide.addEventListener("change", place);
  list.addEventListener("click", (event) => { if (event.target.closest("a") && !wide.matches) box.open = false; });

  // The section being read is the last heading that has passed the top of the window.
  const LINE = 140; // pixels from the top
  let marked = null, queued = false;

  function mark() {
    queued = false;
    let current = entries[0];
    for (const entry of entries) {
      if (entry.target.getBoundingClientRect().top <= LINE) current = entry; else break;
    }
    // At the very end of the page the last short sections never reach the line; mark the last one.
    if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) current = entries[entries.length - 1];
    if (current === marked) return;
    if (marked) marked.link.classList.remove("on");
    marked = current;
    if (!marked) return;
    marked.link.classList.add("on");
    keepInList(marked.link);
  }

  // When the list is taller than the window it scrolls inside its own box; keep the marked line in view
  // there. Only the list's box is moved. The page's own scroll position is never touched from here: an
  // earlier version called scrollIntoView, which pulled the whole page back up to the list whenever the
  // list was not pinned beside the text (a narrow window, or a stylesheet that had not loaded).
  function keepInList(link) {
    if (!nav || !wide.matches || nav.scrollHeight <= nav.clientHeight + 1) return;
    if (getComputedStyle(nav).position !== "fixed") return;
    const frame = nav.getBoundingClientRect(), line = link.getBoundingClientRect();
    if (line.top < frame.top) nav.scrollTop -= frame.top - line.top + 8;
    else if (line.bottom > frame.bottom) nav.scrollTop += line.bottom - frame.bottom + 8;
  }

  // A link to a folded block, or to something inside one, opens the block before the browser scrolls to it.
  function openTarget() {
    let target = null;
    try { target = document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch { return; }
    const fold = target && target.closest("article details");
    if (fold && !fold.open) { fold.open = true; target.scrollIntoView(); }
  }
  addEventListener("hashchange", openTarget);
  openTarget();

  addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(mark); } }, { passive: true });
  addEventListener("resize", mark);
  mark();
})();
