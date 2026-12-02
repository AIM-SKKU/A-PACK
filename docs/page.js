// Paper details live in the configuration. These interactions enhance the sections present on the page.
function setupRelatedWorks() {
  const works = document.getElementById("more-works");
  if (!works) return;

  const trigger = works.querySelector("summary");
  const close = works.querySelector("#close-works");
  function closePanel() {
    works.open = false;
    trigger.focus();
  }
  close.hidden = false;
  close.addEventListener("click", closePanel);
  document.addEventListener("click", (event) => {
    if (works.open && !works.contains(event.target)) works.open = false;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && works.open) {
      event.preventDefault();
      closePanel();
    }
  });
  works.addEventListener("focusout", (event) => {
    if (event.relatedTarget && !works.contains(event.relatedTarget)) works.open = false;
  });
}

function setupExamples() {
  for (const switcher of document.querySelectorAll("[data-switcher]")) {
    const group = switcher.closest("[data-panel-group]");
    const panels = [...group.querySelectorAll("[data-panel]")].filter(panel => panel.closest("[data-panel-group]") === group);
    function showSelected() {
      const choice = switcher.querySelector("input:checked");
      if (!choice) return;
      for (const panel of panels) panel.hidden = panel.id !== choice.value;
    }
    switcher.addEventListener("change", showSelected);
    showSelected();
  }
}

// Keep highlighting separate from the source text copied to the clipboard.
function highlightEntry(element, entry) {
  const parts = document.createDocumentFragment();
  const tokens = /(@[a-zA-Z]+)(\s*[({]\s*)([^,\s{}()]+)(?=\s*,)|^([ \t]*[a-zA-Z][\w-]*)(?=[ \t]*=)|"/gm;
  function addToken(kind, text) {
    const token = document.createElement("span");
    token.className = "token-" + kind;
    token.textContent = text;
    parts.append(token);
  }
  let last = 0;
  for (const match of entry.matchAll(tokens)) {
    parts.append(entry.slice(last, match.index));
    if (match[1]) {
      addToken("kind", match[1]);
      parts.append(match[2]);
      addToken("key", match[3]);
    } else {
      addToken(match[4] ? "field" : "quote", match[0]);
    }
    last = match.index + match[0].length;
  }
  parts.append(entry.slice(last));
  element.replaceChildren(parts);
}

function setupCitation() {
  const code = document.getElementById("bibtex");
  const button = document.getElementById("copy-cite");
  if (!code || !button) return;
  const entry = code.textContent.trim();
  const feedback = document.getElementById("copy-status");
  highlightEntry(code, entry);
  button.hidden = false;
  let feedbackTimer;
  button.addEventListener("click", async () => {
    clearTimeout(feedbackTimer);
    let copied = false;
    try {
      await navigator.clipboard.writeText(entry);
      copied = true;
    } catch {
      // Local-file previews or browsers without Clipboard API support.
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      try { copied = document.execCommand("copy"); } catch { /* Leave the entry selected for manual copying. */ }
      if (copied) selection.removeAllRanges();
    }
    feedback.textContent = copied ? "BibTeX copied." : "BibTeX selected. Press Ctrl+C or ⌘C to copy.";
    feedbackTimer = setTimeout(() => { feedback.textContent = ""; }, 5000);
  });
}

function setupComparisonPlayback(slider, button, updateSplit) {
  const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
  const halfCycle = 4500;
  let playing = !motionPreference.matches;
  let visible = false;
  let dragging = false;
  let returning = false;
  let frame = 0;
  let resumeTimer = 0;

  function sync() {
    cancelAnimationFrame(frame);
    button.setAttribute("aria-label", playing ? "Pause automatic comparison" : "Play automatic comparison");
    button.firstElementChild.textContent = playing ? "Ⅱ" : "▶";
    if (!playing || !visible || document.hidden || slider.closest("[hidden]") || dragging || resumeTimer) return;

    // Resume on the same side of the cosine wave, including after a manual drag.
    const angle = Math.acos(slider.valueAsNumber / 50 - 1);
    const start = performance.now() - (returning ? 2 * Math.PI - angle : angle) * halfCycle / Math.PI;
    function tick(now) {
      const phase = (now - start) * Math.PI / halfCycle;
      returning = Math.sin(phase) < 0;
      slider.value = (50 + 50 * Math.cos(phase)).toFixed(1);
      updateSplit();
      frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }

  function resumeAfterInput() {
    clearTimeout(resumeTimer);
    cancelAnimationFrame(frame);
    resumeTimer = setTimeout(() => { resumeTimer = 0; sync(); }, 1500);
  }
  slider.addEventListener("pointerdown", () => { dragging = true; sync(); });
  function endDrag() {
    if (!dragging) return;
    dragging = false;
    resumeAfterInput();
  }
  window.addEventListener("pointerup", endDrag);
  window.addEventListener("pointercancel", endDrag);
  slider.addEventListener("input", () => { if (!dragging) resumeAfterInput(); });
  button.addEventListener("click", () => { playing = !playing; sync(); });
  motionPreference.addEventListener("change", () => { playing = !motionPreference.matches; sync(); });
  document.addEventListener("visibilitychange", sync);
  slider.closest("[data-panel-group]")?.addEventListener("change", event => {
    if (event.target.closest("[data-switcher]")) sync();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(slider);
  sync();
}

function setupComparisons() {
  for (const slider of document.querySelectorAll(".comparison-range")) {
    const stage = slider.closest(".comparison-stage");
    const figure = stage.closest("figure");
    const answer = figure.querySelector(".comparison-answer");
    const caption = figure.querySelector(".comparison-caption");
    const sharedCaption = caption?.textContent || "";
    function updateSplit() {
      const split = slider.valueAsNumber;
      stage.style.setProperty("--split", slider.value + "%");
      let side;
      if (answer) side = split >= 50 ? "left" : "right";
      else if (split >= 65) side = "left";
      else if (split <= 35) side = "right";
      let valueText = `${split}% ${slider.dataset.leftLabel}`;
      if (answer) {
        const value = answer.dataset[side];
        if (answer.textContent !== value) answer.textContent = value;
        valueText += `, answer: ${value}`;
      }
      slider.setAttribute("aria-valuetext", valueText);
      if (caption) {
        const message = (side && caption.dataset[side]) || sharedCaption;
        if (caption.textContent !== message) caption.textContent = message;
      }
    }
    slider.addEventListener("input", updateSplit);
    slider.addEventListener("change", updateSplit);
    updateSplit();
    const playback = stage.querySelector(".comparison-playback");
    if (playback) setupComparisonPlayback(slider, playback, updateSplit);
  }
}

function setupFigureViewer() {
  const triggers = document.querySelectorAll(".figure-trigger");
  if (!triggers.length) return;

  const viewer = document.createElement("dialog");
  viewer.className = "figure-viewer";
  viewer.setAttribute("aria-label", "Enlarged figure");
  viewer.innerHTML = `<div class="viewer-toolbar">
    <button type="button" class="viewer-zoom" aria-pressed="false">Actual size</button>
    <button type="button" class="viewer-close" autofocus><span aria-hidden="true">×</span> Close</button>
  </div><div class="viewer-stage" tabindex="0" aria-label="Figure"><img alt=""></div><p class="viewer-caption"></p>`;
  document.body.append(viewer);

  const stage = viewer.querySelector(".viewer-stage");
  const image = stage.querySelector("img");
  const caption = viewer.querySelector(".viewer-caption");
  const close = viewer.querySelector(".viewer-close");
  const zoom = viewer.querySelector(".viewer-zoom");
  let opener;

  function setActualSize(actual) {
    stage.classList.toggle("actual-size", actual);
    zoom.setAttribute("aria-pressed", String(actual));
    stage.scrollTo(0, 0);
  }

  for (const trigger of triggers) {
    trigger.addEventListener("click", () => {
      const preview = trigger.querySelector("img");
      opener = trigger;
      image.src = preview.currentSrc || preview.src;
      image.alt = preview.alt;
      const labels = trigger.closest("figure")?.querySelector("figcaption");
      caption.textContent = labels?.innerText.trim() || "";
      caption.hidden = !caption.textContent;
      setActualSize(false);
      viewer.showModal();
      close.focus({ preventScroll: true });
    });
  }
  zoom.addEventListener("click", () => setActualSize(!stage.classList.contains("actual-size")));
  close.addEventListener("click", () => viewer.close());
  viewer.addEventListener("click", event => {
    if (event.target === viewer || event.target === stage) viewer.close();
  });
  viewer.addEventListener("close", () => opener?.focus({ preventScroll: true }));
}

function setupTabGroups() {
  for (const list of document.querySelectorAll("[data-tablist]")) {
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    if (!tabs.length) continue;
    const panels = tabs.map(tab => document.getElementById(tab.getAttribute("aria-controls")));

    function activate(index, moveFocus = false) {
      const target = ((index % tabs.length) + tabs.length) % tabs.length;
      tabs.forEach((tab, i) => {
        const selected = i === target;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
        if (panels[i]) panels[i].hidden = !selected;
      });
      if (moveFocus) tabs[target].focus();
      panels[target]?.dispatchEvent(new CustomEvent("tab-shown", { bubbles: true }));
    }

    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => activate(i, false));
    });

    list.addEventListener("keydown", event => {
      const current = tabs.indexOf(document.activeElement);
      if (current === -1) return;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        event.preventDefault();
        activate(current + 1, true);
      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        event.preventDefault();
        activate(current - 1, true);
      } else if (event.key === "Home") {
        event.preventDefault();
        activate(0, true);
      } else if (event.key === "End") {
        event.preventDefault();
        activate(tabs.length - 1, true);
      }
    });
  }
}

function setupTokenScrubbers() {
  const scrubbers = document.querySelectorAll("[data-token-scrubber]");
  if (!scrubbers.length) return;

  for (const root of scrubbers) {
    const stageWrap = root.querySelector(".scrubber-stage");
    const canvas = root.querySelector(".scrubber-canvas");
    const range = root.querySelector(".scrubber-range");
    const playBtn = root.querySelector(".scrubber-play");
    const playIcon = root.querySelector(".play-icon");
    const pauseIcon = root.querySelector(".pause-icon");
    const playText = root.querySelector(".scrubber-play-text");
    const readout = root.querySelector(".scrubber-readout");
    const stageName = root.querySelector(".scrubber-stage-name");
    const ticks = root.querySelector(".scrubber-ticks");
    const videoSwatch = root.querySelector('[data-swatch="video"]');
    const audioSwatch = root.querySelector('[data-swatch="audio"]');
    const ctx = canvas?.getContext("2d");
    if (!ctx || !range || !playBtn) continue;

    let data = null;
    let stageIndex = 0;
    let timer = 0;
    const intervalMs = Math.max(250, Number(root.dataset.interval) || 1100);

    function syncPlayUI(playing) {
      playBtn.setAttribute("aria-pressed", String(playing));
      playBtn.setAttribute("aria-label", playing ? "Pause stage animation" : "Play stage animation");
      if (playIcon) playIcon.hidden = playing;
      if (pauseIcon) pauseIcon.hidden = !playing;
      if (playText) playText.textContent = playing ? "Pause" : "Play";
    }

    function stopPlaying() {
      if (!timer) return;
      clearInterval(timer);
      timer = 0;
      syncPlayUI(false);
    }

    function startPlaying() {
      if (!data?.stages?.length || data.stages.length < 2) return;
      stopPlaying();
      syncPlayUI(true);
      timer = setInterval(() => {
        if (document.hidden) {
          stopPlaying();
          return;
        }
        setStage((stageIndex + 1) % data.stages.length);
      }, intervalMs);
    }

    function updateReadout() {
      const stage = data.stages[stageIndex];
      const frames = Number(data.frames) || stage.videoKeep?.length || 0;
      const gridCols = Number(data.grid?.[0]) || 12;
      const gridRows = Number(data.grid?.[1]) || 12;
      const videoPerFrame = gridCols * gridRows;
      const audioPerFrame = Number(data.audio?.tokensPerFrame) || stage.audioKeep?.[0]?.length || 0;

      let kept = 0;
      let total = 0;
      for (let f = 0; f < frames; f++) {
        const vArr = stage.videoKeep?.[f] || [];
        for (let i = 0; i < videoPerFrame; i++) {
          total++;
          if (vArr[i]) kept++;
        }
        const aArr = stage.audioKeep?.[f] || [];
        for (let i = 0; i < audioPerFrame; i++) {
          total++;
          if (aArr[i]) kept++;
        }
      }
      const pct = total > 0 ? ((kept / total) * 100).toFixed(1) : "0.0";
      const label = stage.label || `Stage ${stageIndex + 1}`;
      const summary = `kept: ${kept} / ${total} tokens (${pct}%)`;
      readout.textContent = summary;
      stageName.textContent = label;
      range.setAttribute("aria-valuetext", `${label}, ${summary}`);
      for (const tick of ticks.children) {
        tick.classList.toggle("is-active", Number(tick.dataset.stage) === stageIndex);
      }
    }

    function draw() {
      if (!data?.stages?.length) return;
      const cssWidth = Math.floor(stageWrap.clientWidth);
      if (cssWidth <= 0) return;

      const stage = data.stages[stageIndex];
      const frames = Number(data.frames) || stage.videoKeep?.length || 0;
      if (!frames) return;
      const gridCols = Number(data.grid?.[0]) || 12;
      const gridRows = Number(data.grid?.[1]) || 12;
      const audioPerFrame = Number(data.audio?.tokensPerFrame) || stage.audioKeep?.[0]?.length || 0;

      const style = getComputedStyle(root);
      const videoColor = data.colors?.video || "#94A3B8";
      const audioColor = data.colors?.audio || "#2563EB";
      const droppedColor = style.getPropertyValue("--token-dropped").trim() || "#E5E7EB";
      const mutedColor = style.getPropertyValue("--muted").trim() || "#646a6c";

      const twoRows = cssWidth < 640 && frames > 4;
      const framesPerRow = twoRows ? Math.ceil(frames / 2) : frames;
      const rowCount = twoRows ? 2 : 1;

      const padX = 6;
      const padY = 6;
      const frameGapX = framesPerRow > 10 ? 5 : 7;
      const availW = Math.max(120, cssWidth - padX * 2 - frameGapX * (framesPerRow - 1));
      const frameW = availW / framesPerRow;

      const cellGap = frameW / gridCols >= 4.5 ? 1 : 0.6;
      const cellSize = Math.max(1.4, (frameW - cellGap * (gridCols - 1)) / gridCols);
      const videoH = gridRows * cellSize + (gridRows - 1) * cellGap;

      let audioCols = 0;
      let audioRows = 0;
      let audioGap = 0.6;
      let audioCell = 0;
      let audioH = 0;
      if (audioPerFrame > 0) {
        audioRows = Math.max(1, Math.min(3, Math.round(audioPerFrame / gridCols)));
        audioCols = Math.ceil(audioPerFrame / audioRows);
        audioGap = frameW / audioCols >= 4.5 ? 1 : 0.6;
        audioCell = Math.max(1.4, (frameW - audioGap * (audioCols - 1)) / audioCols);
        audioH = audioRows * audioCell + (audioRows - 1) * audioGap;
      }

      const hasTimes = Array.isArray(data.frameTimes) && data.frameTimes.length > 0;
      const labelH = hasTimes ? 15 : 0;
      const vaGap = audioPerFrame > 0 ? 5 : 0;
      const slotH = labelH + videoH + vaGap + audioH;
      const rowGap = 14;
      const cssHeight = Math.ceil(padY * 2 + rowCount * slotH + (rowCount - 1) * rowGap);

      const dpr = Math.min(window.devicePixelRatio || 1, 3);
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(cssHeight * dpr);
      canvas.style.width = `${cssWidth}px`;
      canvas.style.height = `${cssHeight}px`;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssWidth, cssHeight);

      const snap = value => Math.round(value * dpr) / dpr;
      const labelStep = frameW >= 34 ? 1 : 2;
      if (hasTimes) {
        ctx.font = "500 10px Inter, -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
      }

      for (let f = 0; f < frames; f++) {
        const row = Math.floor(f / framesPerRow);
        const col = f % framesPerRow;
        const x0 = padX + col * (frameW + frameGapX);
        const y0 = padY + row * (slotH + rowGap);

        if (hasTimes && (f % labelStep === 0 || f === frames - 1) && data.frameTimes[f] !== undefined) {
          ctx.fillStyle = mutedColor;
          ctx.fillText(`${Number(data.frameTimes[f]).toFixed(1)}s`, x0 + frameW / 2, y0);
        }

        const yVideo = y0 + labelH;
        const vArr = stage.videoKeep?.[f] || [];
        for (let r = 0; r < gridRows; r++) {
          const sy = snap(yVideo + r * (cellSize + cellGap));
          const sh = Math.max(1 / dpr, snap(yVideo + r * (cellSize + cellGap) + cellSize) - sy);
          for (let c = 0; c < gridCols; c++) {
            const sx = snap(x0 + c * (cellSize + cellGap));
            const sw = Math.max(1 / dpr, snap(x0 + c * (cellSize + cellGap) + cellSize) - sx);
            ctx.fillStyle = vArr[r * gridCols + c] ? videoColor : droppedColor;
            ctx.fillRect(sx, sy, sw, sh);
          }
        }

        if (audioPerFrame > 0) {
          const yAudio = yVideo + videoH + vaGap;
          const aArr = stage.audioKeep?.[f] || [];
          for (let k = 0; k < audioPerFrame; k++) {
            const ar = Math.floor(k / audioCols);
            const ac = k % audioCols;
            const sx = snap(x0 + ac * (audioCell + audioGap));
            const sw = Math.max(1 / dpr, snap(x0 + ac * (audioCell + audioGap) + audioCell) - sx);
            const sy = snap(yAudio + ar * (audioCell + audioGap));
            const sh = Math.max(1 / dpr, snap(yAudio + ar * (audioCell + audioGap) + audioCell) - sy);
            ctx.fillStyle = aArr[k] ? audioColor : droppedColor;
            ctx.fillRect(sx, sy, sw, sh);
          }
        }
      }
    }

    function setStage(index) {
      if (!data?.stages?.length) return;
      stageIndex = Math.max(0, Math.min(data.stages.length - 1, Number(index) || 0));
      range.value = String(stageIndex);
      updateReadout();
      draw();
    }

    function initData(payload) {
      if (!payload || !Array.isArray(payload.stages) || !payload.stages.length) {
        readout.textContent = "No token stages available.";
        return;
      }
      data = payload;
      if (data.colors?.video && videoSwatch) videoSwatch.style.background = data.colors.video;
      if (data.colors?.audio && audioSwatch) audioSwatch.style.background = data.colors.audio;
      if (data.colors?.dropped) root.style.setProperty("--token-dropped-light", data.colors.dropped);

      range.min = "0";
      range.max = String(data.stages.length - 1);
      range.value = "0";
      range.disabled = data.stages.length <= 1;
      playBtn.disabled = data.stages.length <= 1;

      ticks.replaceChildren();
      data.stages.forEach((stage, i) => {
        const tick = document.createElement("button");
        tick.type = "button";
        tick.className = "scrubber-tick";
        tick.tabIndex = -1;
        tick.dataset.stage = String(i);
        tick.textContent = stage.label || `S${i + 1}`;
        tick.addEventListener("click", () => {
          stopPlaying();
          setStage(i);
        });
        ticks.append(tick);
      });

      setStage(0);
      new ResizeObserver(draw).observe(stageWrap);
      document.addEventListener("theme-change", draw);
      root.closest("[data-tabpanel], [data-panel]")?.addEventListener("tab-shown", draw);
    }

    range.addEventListener("input", () => {
      stopPlaying();
      setStage(range.valueAsNumber);
    });
    playBtn.addEventListener("click", () => {
      if (timer) stopPlaying();
      else startPlaying();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) stopPlaying();
    });

    const inlineId = root.dataset.inlineId;
    if (inlineId && window.__PAPER_SCRUBBER_DATA__?.[inlineId]) {
      initData(window.__PAPER_SCRUBBER_DATA__[inlineId]);
    } else if (root.dataset.src) {
      fetch(root.dataset.src)
        .then(res => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.json();
        })
        .then(initData)
        .catch(() => {
          readout.textContent = "Could not load token map data.";
        });
    }
  }
}

function parseVttTimestamp(value) {
  const parts = String(value || "").trim().replace(",", ".").split(":").map(Number);
  if (parts.some(Number.isNaN)) return NaN;
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  return NaN;
}

function parseVttChapters(text) {
  const blocks = String(text || "").replace(/\r\n?/g, "\n").split(/\n\n+/);
  const chapters = [];
  for (const block of blocks) {
    const lines = block.split("\n").map(l => l.trim()).filter(Boolean);
    const timeIdx = lines.findIndex(l => l.includes("-->"));
    if (timeIdx === -1) continue;
    const startRaw = lines[timeIdx].split("-->")[0].trim();
    const t = parseVttTimestamp(startRaw);
    const label = lines.slice(timeIdx + 1).join(" ").replace(/<[^>]+>/g, "").trim();
    if (Number.isFinite(t) && label) chapters.push({ t, label });
  }
  return chapters.sort((a, b) => a.t - b.t);
}

function formatChapterTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const pad = n => String(n).padStart(2, "0");
  return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${mins}:${pad(secs)}`;
}

function setupVideoChapters() {
  for (const wrap of document.querySelectorAll("[data-video-chapters]")) {
    const video = wrap.querySelector("video");
    const list = wrap.querySelector(".chapter-list");
    if (!video || !list) continue;

    let buttons = [];
    let times = [];

    function highlightAt(currentTime) {
      if (!buttons.length) return;
      let active = 0;
      for (let i = 0; i < times.length; i++) {
        if (times[i] <= currentTime + 0.15) active = i;
      }
      buttons.forEach((btn, i) => {
        const isCurrent = i === active;
        btn.classList.toggle("is-active", isCurrent);
        if (isCurrent) btn.setAttribute("aria-current", "true");
        else btn.removeAttribute("aria-current");
      });
    }

    function seekTo(seconds, autoplay = false) {
      const apply = () => {
        video.currentTime = seconds;
        highlightAt(seconds);
        if (autoplay && video.paused) video.play().catch(() => {});
      };
      if (video.readyState >= 1) {
        apply();
      } else {
        video.addEventListener("loadedmetadata", apply, { once: true });
        video.load();
        highlightAt(seconds);
      }
    }

    function bindButtons() {
      buttons = [...list.querySelectorAll(".chapter-button")];
      times = buttons.map(btn => Number(btn.dataset.chapterTime) || 0);
      buttons.forEach((btn, i) => {
        btn.addEventListener("click", () => seekTo(times[i], true));
      });
      highlightAt(video.currentTime || 0);
    }

    function populate(chapters) {
      if (!chapters.length) return;
      list.replaceChildren();
      chapters.forEach((c, i) => {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "chapter-button" + (i === 0 ? " is-active" : "");
        btn.dataset.chapterTime = String(c.t);
        if (i === 0) btn.setAttribute("aria-current", "true");

        const timeSpan = document.createElement("span");
        timeSpan.className = "chapter-time";
        timeSpan.textContent = formatChapterTime(c.t);

        const labelSpan = document.createElement("span");
        labelSpan.className = "chapter-label";
        labelSpan.textContent = c.label;

        btn.append(timeSpan, labelSpan);
        li.append(btn);
        list.append(li);
      });
      bindButtons();
    }

    video.addEventListener("timeupdate", () => highlightAt(video.currentTime));
    video.addEventListener("seeked", () => highlightAt(video.currentTime));

    if (list.children.length > 0) {
      bindButtons();
    } else if (wrap.dataset.chaptersVtt) {
      fetch(wrap.dataset.chaptersVtt)
        .then(res => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          return res.text();
        })
        .then(text => populate(parseVttChapters(text)))
        .catch(() => {
          const trackEl = video.querySelector('track[kind="chapters"]');
          if (!trackEl) return;
          trackEl.track.mode = "hidden";
          const loadFromTrack = () => {
            const cues = [...(trackEl.track.cues || [])].map(c => ({ t: c.startTime, label: c.text }));
            populate(cues);
          };
          if (trackEl.track.cues?.length) loadFromTrack();
          else trackEl.addEventListener("load", loadFromTrack, { once: true });
        });
    }
  }
}

function setupRadarLegends() {
  for (const wrap of document.querySelectorAll(".radar-wrap")) {
    const svg = wrap.querySelector(".radar-svg");
    for (const key of wrap.querySelectorAll(".radar-key")) {
      const name = key.dataset.series;
      const shape = [...svg.querySelectorAll(".radar-series")].find(g => g.dataset.series === name);
      key.addEventListener("click", () => {
        const on = key.getAttribute("aria-pressed") !== "true";
        key.setAttribute("aria-pressed", String(on));
        if (shape) shape.classList.toggle("is-off", !on);
      });
      key.addEventListener("mouseenter", () => { if (shape) svg.classList.add("has-focus"), shape.classList.add("is-focus"); });
      key.addEventListener("mouseleave", () => { svg.classList.remove("has-focus"); if (shape) shape.classList.remove("is-focus"); });
    }
  }
}

async function startPaperPage() {
  renderPaper(await loadPaperSections(window.PAPER));
  setupFigureViewer();
  setupRelatedWorks();
  setupExamples();
  setupTabGroups();
  setupComparisons();
  setupTokenScrubbers();
  setupVideoChapters();
  setupRadarLegends();
  setupCitation();
  document.dispatchEvent(new Event("paper-ready"));
}

startPaperPage();
