// The playable demo. This file is plumbing only: it keeps the last four latents and the last four
// actions, hands them to the exported model (model/model.onnx, made by `python -m page.export_onnx`),
// and draws the frame that comes back. The sampler, the latent scale and the decoder are inside
// the exported file, traced from the Python code as it stands.
(() => {
  "use strict";

  const ORT_VERSION = "1.20.1";
  const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const MODEL_DIR = "model/";
  const params = new URLSearchParams(location.search);
  const USE_WEBGPU = params.has("webgpu"); // experiment: ?webgpu runs the model on the graphics card
  const NO_THREADS = params.has("onethread"); // experiment: ?onethread skips the step below
  const AUTOPLAY = "wm-autoplay", TRIED = "wm-threads-tried";
  const MAX_THREADS = 4;

  const $ = (id) => document.getElementById(id);
  const stage = $("stage"), screen = $("screen"), preview = $("preview"), overlay = $("overlay");
  const playButton = $("play"), progress = $("progress"), bar = $("bar"), loadNote = $("load-note");
  const pad = $("pad"), statusRow = $("status"), readout = $("readout"), hint = $("hint"), slow = $("slow"), errorLine = $("error");
  const context2d = screen.getContext("2d");
  const image = context2d.createImageData(64, 64);

  let info = null, session = null, startWindow = null, startFrame = null;
  let windowData = null, actions = null;
  let running = false, visible = true, onScreen = true, busy = false;
  let steps = 0;
  const times = []; // milliseconds the model took, last 60 steps
  const held = new Set(), tapped = new Set();

  // ---- loading ----

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const tag = document.createElement("script");
      tag.src = src;
      tag.onload = resolve;
      tag.onerror = () => reject(new Error(`could not load ${src}`));
      document.head.appendChild(tag);
    });
  }

  async function fetchBytes(url, expected, onProgress) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    const total = Number(response.headers.get("content-length")) || expected || 0;
    if (!response.body) return new Uint8Array(await response.arrayBuffer());
    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      if (total) onProgress(Math.min(received / total, 1));
    }
    const bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
    return bytes;
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`could not load ${src}`));
      img.src = src;
    });
  }

  function remember(key, value) {
    try {
      if (value === undefined) return sessionStorage.getItem(key);
      if (value === null) sessionStorage.removeItem(key); else sessionStorage.setItem(key, value);
    } catch (blocked) { /* storage can be turned off; then threads are simply not tried */ }
    return null;
  }

  // Threads need a page served with two headers that a static host cannot send. coi-sw.js adds them,
  // but only to pages loaded after it is installed, so the first Play installs it and reloads once.
  // Returns true if the page is about to reload.
  async function reloadForThreads() {
    if (self.crossOriginIsolated || USE_WEBGPU || NO_THREADS) return false;
    if (!("serviceWorker" in navigator) || !self.isSecureContext || remember(TRIED) || (navigator.hardwareConcurrency || 1) < 2) return false;
    remember(TRIED, "1"); // once per tab: if it does not work here, play on one thread
    if (remember(TRIED) !== "1") return false;
    try {
      await navigator.serviceWorker.register("coi-sw.js");
      await navigator.serviceWorker.ready;
    } catch (problem) {
      console.warn("threads not available:", problem);
      return false;
    }
    remember(AUTOPLAY, "1");
    location.reload();
    return true;
  }

  async function load() {
    playButton.disabled = true;
    playButton.textContent = "Loading…";
    progress.hidden = false;
    info = await (await fetch(MODEL_DIR + "model.json")).json();
    const [, modelBytes, windowBytes, frameImage] = await Promise.all([
      loadScript(ORT_BASE + (USE_WEBGPU ? "ort.webgpu.min.js" : "ort.wasm.min.js")),
      fetchBytes(MODEL_DIR + info.model, info.bytes, (share) => { bar.style.width = `${Math.round(share * 100)}%`; }),
      fetchBytes(MODEL_DIR + info.start_window, 0, () => {}),
      loadImage(MODEL_DIR + info.start_frame),
    ]);
    loadNote.textContent = "Starting the model…";
    ort.env.wasm.wasmPaths = ORT_BASE;
    // More than one thread needs a cross-origin-isolated page, which a plain static host is not.
    ort.env.wasm.numThreads = self.crossOriginIsolated && !NO_THREADS ? Math.min(MAX_THREADS, navigator.hardwareConcurrency || 1) : 1;
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: USE_WEBGPU ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: "all",
    });
    startWindow = new Float32Array(windowBytes.buffer, windowBytes.byteOffset, windowBytes.byteLength / 4);
    startFrame = frameImage;
  }

  // ---- the game ----

  function reset() {
    windowData = new Float32Array(startWindow);
    actions = new BigInt64Array(info.context).fill(BigInt(info.actions.noop));
    steps = 0;
    times.length = 0;
    context2d.imageSmoothingEnabled = false;
    context2d.drawImage(startFrame, 0, 0, 64, 64);
  }

  function chooseAction() {
    const down = (name) => held.has(name) || tapped.has(name);
    const a = info.actions;
    let action = a.noop;
    if (down("fire")) action = a.fire; // fire wins; left and right together cancel
    else if (down("left") !== down("right")) action = down("left") ? a.left : a.right;
    tapped.clear();
    return action;
  }

  function draw(frame) {
    // frame is 3 x 64 x 64 in about [-1, 1], one colour plane after another.
    const out = image.data, plane = 64 * 64;
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) {
        const value = (Math.min(1, Math.max(-1, frame[c * plane + i])) + 1) * 127.5;
        out[i * 4 + c] = Math.round(value);
      }
      out[i * 4 + 3] = 255;
    }
    context2d.putImageData(image, 0, 0);
  }

  async function step(action) {
    actions.copyWithin(0, 1);
    actions[actions.length - 1] = BigInt(action);
    const started = performance.now();
    const result = await session.run({
      window: new ort.Tensor("float32", windowData, info.window_shape),
      actions: new ort.Tensor("int64", actions, [1, info.context]),
    });
    const frame = result.frame.data;
    windowData = new Float32Array(result.next_window.data);
    const took = performance.now() - started;
    draw(frame);
    steps += 1;
    times.push(took);
    if (times.length > 60) times.shift();
    return took;
  }

  function median(values) {
    if (!values.length) return 0;
    const sorted = [...values].sort((x, y) => x - y);
    return sorted[Math.floor(sorted.length / 2)];
  }

  function report() {
    const typical = median(times), budget = 1000 / info.steps_per_second;
    readout.textContent = `frame ${steps} · ${typical.toFixed(0)} ms per frame`;
    if (steps >= 20 && typical > budget * 1.15) {
      slow.hidden = false;
      slow.textContent = `This device takes about ${typical.toFixed(0)} ms to generate a frame. Real time is ${budget.toFixed(0)} ms, so the game runs in slow motion here.`;
    } else {
      slow.hidden = true;
    }
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  async function loop() {
    // Called when play starts and whenever the game comes back into view; only one copy may run.
    if (busy || !running || !session) return;
    busy = true;
    try {
      const budget = 1000 / info.steps_per_second;
      while (running && visible && onScreen) {
        const started = performance.now();
        try {
          await step(chooseAction());
        } catch (problem) {
          fail(problem);
          break;
        }
        if (steps % 5 === 0) report();
        await sleep(Math.max(0, budget - (performance.now() - started)));
      }
    } finally {
      busy = false;
    }
  }

  function fail(problem) {
    running = false;
    console.error(problem);
    errorLine.hidden = false;
    errorLine.textContent = `The model could not run in this browser (${problem && problem.message ? problem.message : problem}). The clip above shows the same model playing.`;
    screen.hidden = true;
    preview.hidden = false;
    overlay.hidden = true;
    pad.hidden = true;
    statusRow.hidden = true;
    hint.hidden = true;
  }

  // ---- input ----

  const KEYS = { ArrowLeft: "left", ArrowRight: "right", KeyA: "left", KeyD: "right", Space: "fire" };

  addEventListener("keydown", (event) => {
    if (!running || !onScreen || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.code === "KeyR") { reset(); return; }
    const name = KEYS[event.code];
    if (!name) return;
    event.preventDefault(); // keep space and the arrows from scrolling the page while playing
    held.add(name);
    tapped.add(name);
  });
  addEventListener("keyup", (event) => {
    const name = KEYS[event.code];
    if (name) held.delete(name);
  });
  addEventListener("blur", () => held.clear());

  for (const button of pad.querySelectorAll("button")) {
    const name = button.dataset.key;
    const press = (event) => {
      event.preventDefault();
      held.add(name);
      tapped.add(name);
      button.classList.add("down");
      // Capture keeps the button held if the finger slides off it. Not every pointer can be captured.
      try { button.setPointerCapture(event.pointerId); } catch (notCapturable) { /* the release handlers below still run */ }
    };
    const release = () => { held.delete(name); button.classList.remove("down"); };
    button.addEventListener("pointerdown", press);
    button.addEventListener("pointerup", release);
    button.addEventListener("pointercancel", release);
    button.addEventListener("lostpointercapture", release);
    button.addEventListener("contextmenu", (event) => event.preventDefault());
  }

  $("restart").addEventListener("click", () => { if (session) reset(); });

  // Stop generating frames when nobody can see them.
  document.addEventListener("visibilitychange", () => { visible = !document.hidden; if (visible) loop(); });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => { onScreen = entries[0].isIntersecting; if (onScreen) loop(); }, { threshold: 0.2 }).observe(stage);
  }

  // ---- start ----

  async function start() {
    try {
      playButton.disabled = true;
      playButton.textContent = "Loading…";
      if (await reloadForThreads()) return;
      await load();
      reset();
      preview.hidden = true;
      screen.hidden = false;
      overlay.hidden = true;
      pad.hidden = false;
      statusRow.hidden = false;
      hint.hidden = false;
      running = true;
      // One warm-up step so the first real frame is not the slow one, then start again from the opening screen.
      await step(info.actions.noop);
      reset();
      loop();
    } catch (problem) {
      fail(problem);
    }
  }

  playButton.addEventListener("click", start);
  if (remember(AUTOPLAY)) { // the page has just reloaded itself after Play was pressed
    remember(AUTOPLAY, null);
    start();
  }

  // For checking the page from the console or a test: the state, and a way to hold a key for some steps.
  window.wmDemo = {
    state: () => ({ running, steps, medianMs: median(times), lastMs: times[times.length - 1] || 0, times: [...times],
                    threads: self.ort ? ort.env.wasm.numThreads : 0, webgpu: USE_WEBGPU, isolated: !!self.crossOriginIsolated }),
    hold: (name) => held.add(name),
    release: (name) => held.delete(name),
    tap: (name) => tapped.add(name),
    reset: () => reset(),
    pixels: () => Array.from(context2d.getImageData(0, 0, 64, 64).data),
  };
})();
