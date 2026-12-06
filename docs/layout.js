const iconLibrary = `<svg xmlns="http://www.w3.org/2000/svg" class="symbols" aria-hidden="true">
    <symbol id="i-paper" viewBox="0 0 24 24"><path d="M6 3h8l4 4v14H6zM14 3v5h4M9 12h6m-6 4h6"/></symbol>
    <symbol id="i-code" viewBox="0 0 24 24"><path d="m8 7-5 5 5 5m8-10 5 5-5 5m-3-14-2 18"/></symbol>
    <symbol id="i-video" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9 5 3-5 3z"/></symbol>
    <symbol id="i-poster" viewBox="0 0 24 24"><path d="M4 3h16M6 3v14h12V3M12 17v4m-4 0 4-4 4 4M9 8h6m-6 4h4"/></symbol>
    <symbol id="i-moon" viewBox="0 0 24 24"><path d="M20.4 14A8.7 8.7 0 0 1 10 3.6 8.7 8.7 0 1 0 20.4 14Z"/></symbol>
    <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
    <symbol id="i-stack" viewBox="0 0 24 24"><path d="m3 7 9-4 9 4-9 4zM3 12l9 4 9-4M3 17l9 4 9-4"/></symbol>
    <symbol id="i-down" viewBox="0 0 24 24"><path d="m7 10 5 5 5-5"/></symbol>
    <symbol id="i-close" viewBox="0 0 24 24"><path d="m6 6 12 12m0-12L6 18"/></symbol>
    <symbol id="i-copy" viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h3"/></symbol>
    <symbol id="i-spark" viewBox="0 0 24 24"><path d="m12 3 2.3 6.7L21 12l-6.7 2.3L12 21l-2.3-6.7L3 12l6.7-2.3z"/></symbol>
    <symbol id="i-link" viewBox="0 0 24 24"><path d="m9 15 6-6m-5 8-1 1a4 4 0 0 1-6-6l4-4a4 4 0 0 1 6 0m-2 8a4 4 0 0 0 6 0l4-4a4 4 0 0 0-6-6l-1 1"/></symbol>
    <symbol id="i-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/></symbol>
    <symbol id="i-hourglass" viewBox="0 0 24 24"><path d="M6 2h12M6 22h12M7 2v4.5a5 5 0 0 0 2 4l3 1.5 3-1.5a5 5 0 0 0 2-4V2M7 22v-4.5a5 5 0 0 1 2-4l3-1.5 3 1.5a5 5 0 0 1 2 4V22"/></symbol>
    <symbol id="i-play" viewBox="0 0 24 24"><path d="m8 5 11 7-11 7z"/></symbol>
    <symbol id="i-pause" viewBox="0 0 24 24"><path d="M7 5h3v14H7zm7 0h3v14h-3z"/></symbol>
  </svg>`;
function renderPaper(paper) {
  const str = value => String(value ?? "");
  const escape = value => str(value).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const entries = value => Array.isArray(value) ? value : [];

  // All user-editable text is escaped. Allow web links and project-relative assets.
  function url(value) {
    const path = str(value).trim();
    if (/^[a-z][\w+.-]*:/i.test(path) && !/^https?:\/\//i.test(path)) return "";
    return escape(path);
  }
  function link(href, body, className = "") {
    return url(href) ? `<a class="${className}" href="${url(href)}">${body}</a>` : `<span class="${className}">${body}</span>`;
  }
  const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${escape(name)}"/></svg>`;
  function image(src, alt, attrs = "", darkSrc = "") {
    const alternate = url(darkSrc) ? ` data-light-src="${url(src)}" data-dark-src="${url(darkSrc)}"` : "";
    return `<img src="${url(src)}" alt="${escape(alt)}"${alternate} ${attrs}>`;
  }
  function figureButton(content, label, className = "") {
    return `<button type="button" class="figure-trigger ${className}" aria-haspopup="dialog" aria-label="${escape("Enlarge " + (label || "figure"))}">${content}</button>`;
  }
  function figureVisual(block, loading = "lazy") {
    let visual = image(block.image, block.alt, `loading="${loading}"`, block.imageDark);
    if (url(block.imageNarrow)) {
      const narrow = url(block.imageNarrow);
      const dark = url(block.imageNarrowDark);
      const themes = dark ? ` data-light-srcset="${narrow}" data-dark-srcset="${dark}"` : "";
      visual = `<picture><source media="(max-width: 40rem)" srcset="${narrow}"${themes}>${visual}</picture>`;
    }
    return figureButton(visual, block.alt || block.caption);
  }

  let chartGroup = 0;
  function blockFigure(block) {
    const views = entries(block.figureViews).filter(v => v?.label && url(v.image));
    if (views.length) {
      const group = "chart-" + ++chartGroup;
      const panels = views.map((v, i) => `<div id="${group}-${i}" class="chart-view" data-panel${i ? " hidden" : ""}>${figureVisual(v, "eager")}</div>`).join("");
      return `<figure class="paper-figure chart-views" data-panel-group>${panelPicker(group, block.viewLabel || "Chart view", views.map(v => v.label))}${panels}${caption(block.caption)}</figure>`;
    }
    return url(block.image) ? `<figure class="paper-figure">${figureVisual(block)}${caption(block.caption)}</figure>` : "";
  }
  function caption(text, id = "") {
    if (!text) return "";
    const parts = str(text).match(/^((?:Supplementary )?(?:Figure|Table) [A-Z0-9]+)[. ·]+(.*)$/s);
    const body = parts ? `<strong>${escape(parts[1])}.</strong> ${escape(parts[2])}` : escape(text);
    return `<figcaption${id ? ` id="${escape(id)}"` : ""}>${body}</figcaption>`;
  }
  const paragraphs = text => str(text).trim().split(/\n\s*\n/).filter(Boolean).map(t => `<p>${escape(t)}</p>`).join("");
  const lab = paper.lab ?? {};
  const title = str(paper.title).trim() || "Paper title";

  function moreWorks() {
    const works = entries(paper.relatedWorks).filter(w => w?.title && url(w.url));
    if (!works.length) return "";
    const cards = works.map(w => {
      const thumbnail = w.thumbnail ? image(w.thumbnail, "", 'class="work-mark work-thumb"') :
        w.mark ? `<span class="work-mark" aria-hidden="true">${escape(w.mark)}</span>` : "";
      return link(w.url, `${thumbnail}<span>${w.venue ? `<small>${escape(w.venue)}</small>` : ""}<strong>${escape(w.title)}</strong>${w.description ? `<span>${escape(w.description)}</span>` : ""}</span>`, "work-card");
    }).join("");
    return `<details class="works" id="more-works"><summary aria-label="More Works" title="More Works">${icon("stack")}<span class="works-label">More Works</span>${icon("down")}</summary>
      <div class="works-panel"><div class="works-head"><h2>${escape(paper.relatedWorksHeading || "More works from our lab")}</h2><button type="button" class="icon-button" id="close-works" aria-label="Close More Works">${icon("close")}</button></div>${cards}</div></details>`;
  }

  function venueRow() {
    const v = paper.venue ?? {};
    if (!(v.name || v.logo)) return "";
    const mark = v.logo ? image(v.logo, v.name || "Conference", 'class="venue-logo"', v.logoDark) : `<b>${escape(v.name)}</b>`;
    const label = str(v.distinction).trim();
    const tone = { oral: "oral", highlight: "highlight" }[label.toLowerCase()];
    const badge = label ? `<span class="honor" data-tone="${tone === "oral" || tone === "highlight" ? tone : "neutral"}">${icon("spark")}${escape(label)}</span>` : "";
    return `<p class="venue">${link(v.url, mark + (v.year ? `<span class="venue-year">${escape(v.year)}</span>` : ""), "venue-name")}${badge}</p>`;
  }

  function panelPicker(group, legend, labels, className = "") {
    const choices = labels.map((label, i) => {
      const panel = group + "-" + i;
      return `<label><input type="radio" name="${group}" value="${panel}" aria-controls="${panel}"${i ? "" : " checked"}><span>${escape(label)}</span></label>`;
    }).join("");
    return `<fieldset class="example-switch ${className}" data-switcher><legend class="sr-only">${escape(legend)}</legend>${choices}</fieldset>`;
  }

  function heroGallery() {
    const figures = entries(paper.heroFigures).filter(f =>
      url(f?.image) || (url(f?.comparison?.left?.image) && url(f.comparison.right?.image))
    );
    if (!figures.length) return "";
    const panels = figures.map((f, i) => {
      const source = f.source ? link(f.source, "Original figure in the paper ↗", "figure-source") : "";
      const visual = comparisonFigure(f.comparison, f.heading, source) || `<figure class="hero-still">
        ${figureButton(image(f.image, f.alt, "", f.imageDark), f.label, "hero-image")}
        <figcaption>${f.heading ? `<strong>${escape(f.heading)}</strong>` : ""}${escape(f.caption)}${source}</figcaption></figure>`;
      return `<div class="hero-panel" id="hero-figure-${i}" data-panel${i ? " hidden" : ""}>${visual}</div>`;
    }).join("");
    const controls = figures.length > 1 ? panelPicker("hero-figure", "Featured figure", figures.map((f, i) => f.label || "Figure " + (i + 1)), "hero-switch") : "";
    return `<div class="hero-gallery" data-panel-group>${controls}<div class="hero-panels">${panels}</div></div>`;
  }

  function masthead() {
    const authors = entries(paper.authors).filter(a => a?.name).map(a => {
      const signs = entries(a.affiliations).join(",") + str(a.note);
      return `<span>${link(a.url, escape(a.name))}${signs ? `<sup>${escape(signs)}</sup>` : ""}</span>`;
    }).join(" ");
    const affiliations = entries(paper.affiliations).map((name, i) => name ? `<span><sup>${i + 1}</sup> ${escape(name)}</span>` : "").join(" ");
    const buttons = entries(paper.resources).filter(r => r?.label && (url(r.url) || r.pendingLabel)).map(r => {
      const symbol = ["paper", "code", "video", "poster"].includes(r.icon) ? r.icon : "link";
      const label = icon(symbol) + escape(r.label);
      if (url(r.url)) return link(r.url, label, `resource${r.primary ? " primary" : ""}`);
      return `<button class="resource soon" type="button" disabled aria-label="${escape(r.label)}, coming soon">${label}<small>${escape(r.pendingLabel)}</small></button>`;
    }).join("");
    const gallery = heroGallery();
    const cover = paper.titleBackdrop ?? {};
    const research = cover.style === "research";
    const artwork = url(cover.image) ? image(cover.image, "", `class="${research ? "research-art" : "cover-art"}" aria-hidden="true"`, cover.imageDark) : "";
    const heading = Array.isArray(paper.titleLines) && paper.titleLines.length
      ? `<h1 class="title-lines">${paper.titleLines.map(l => `<span class="title-line">${escape(l)}</span>`).join(" ")}</h1>`
      : `<h1>${escape(title)}</h1>`;
    const mascot = paper.mascot ?? {};
    const mascotPrimary = url(mascot.image);
    const mascotFallback = url(mascot.fallback);
    const mascotWidth = Number.isFinite(Number(mascot.width)) && Number(mascot.width) > 0 ? Math.round(Number(mascot.width)) : 0;
    const mascotHeight = Number.isFinite(Number(mascot.height)) && Number(mascot.height) > 0 ? Math.round(Number(mascot.height)) : 0;
    const mascotDims = mascotWidth && mascotHeight ? ` width="${mascotWidth}" height="${mascotHeight}"` : "";
    const mascotVisual = (mascotPrimary || mascotFallback)
      ? `<picture class="title-mascot">${mascotPrimary && mascotFallback ? `<source srcset="${mascotPrimary}"${/\.webp(?:[?#]|$)/i.test(mascot.image) ? ' type="image/webp"' : ""}>` : ""}<img src="${mascotFallback || mascotPrimary}" alt="${escape(mascot.alt || "")}"${mascotDims} loading="eager" decoding="async"></picture>`
      : "";
    const titleBlock = mascotVisual ? `<div class="title-lockup">${mascotVisual}${heading}</div>` : heading;
    const info = `${research && artwork ? `<div class="paper-heading">${artwork}${titleBlock}</div>` : titleBlock}
      ${paper.tagline ? `<p class="subtitle">${escape(paper.tagline)}</p>` : ""}
      ${authors ? `<p class="authors">${authors}</p>` : ""}
      ${affiliations ? `<p class="affiliations">${affiliations}</p>` : ""}
      ${paper.authorNote ? `<p class="notes">${escape(paper.authorNote)}</p>` : ""}
      ${venueRow()}${buttons ? `<nav class="resources" aria-label="Paper resources">${buttons}</nav>` : ""}`;
    const quote = cover.quote ? `<p class="cover-quote"${cover.lang ? ` lang="${escape(cover.lang)}"` : ""}>${escape(cover.quote)}</p>` : "";
    if (gallery || research || artwork || quote) {
      let coverStyle = "";
      if (research) coverStyle = " illustrated-cover research-cover";
      else if (artwork || quote) coverStyle = cover.style === "panorama" ? " illustrated-cover" : " campus-cover";
      return `<header class="masthead hero-spread${coverStyle}"><div class="hero-inner${gallery ? "" : " solo-cover"}"><div class="hero-info">${quote}${info}${research ? "" : artwork}</div>${gallery}</div></header>`;
    }
    return `<header class="masthead container">${info}</header>`;
  }

  function teaser() {
    const media = paper.teaser ?? {};
    if (media.video || media.image) {
      const visual = media.video ? `<video controls playsinline preload="metadata" aria-label="${escape(media.alt || "Teaser video")}"${media.image ? ` poster="${url(media.image)}"` : ""} src="${url(media.video)}"></video>` : figureButton(image(media.image, media.alt, "", media.imageDark), media.alt);
      return `<figure class="teaser container standard-figure">${visual}${caption(media.caption)}</figure>`;
    }
    const samples = entries(paper.examples).filter(e => e?.question && e.image);
    if (!samples.length) return "";
    const controls = samples.map((s, i) => `<label><input type="radio" name="example" value="sample-${i}"${i === 0 ? " checked" : ""}><span>${escape(s.label || i + 1)}</span></label>`).join("");
    const panels = samples.map((s, i) => `<div class="example" data-panel id="sample-${i}"${i ? " hidden" : ""}>
      <div class="example-text"><p class="micro">Input question</p><h2>${escape(s.question)}</h2>${s.answer ? `<p class="answer">Predicted answer <strong>${escape(s.answer)}</strong></p>` : ""}</div>
      ${figureButton(image(s.image, s.alt, 'class="timeline"', s.imageDark), s.label || "example")}
    </div>`).join("");
    return `<figure class="teaser container" data-panel-group><div class="teaser-box"><div class="teaser-top"><span class="fig-label">${escape(paper.exampleHeading || "Examples")}</span>
      ${samples.length > 1 ? `<fieldset class="example-switch" data-switcher><legend class="sr-only">Example question type</legend>${controls}</fieldset>` : ""}</div>${panels}</div>${caption(paper.exampleCaption)}</figure>`;
  }

  const hidePending = Boolean(paper.hidePending);
  function caveatBlock(caveat) {
    const items = (Array.isArray(caveat) ? caveat : [caveat]).map(v => str(v).trim()).filter(Boolean);
    if (!items.length) return "";
    return `<div class="table-caveat" role="note">${icon("info")}<div class="table-caveat-lines">${items.map(line => `<p>${escape(line)}</p>`).join("")}</div></div>`;
  }

  let tableNumber = 0;
  function resultTable(t, extraCaveat = null) {
    if (!t?.columns?.length || !t?.rows?.length) return "";
    const headers = t.columns.map(c => `<th scope="col">${escape(c)}</th>`).join("");
    const rows = t.rows.map(r => {
      const cells = t.columns.map((column, i) => {
        const value = escape(r.cells[i]);
        if (i === 0) return `<th scope="row">${value}</th>`;
        if (entries(r.best).includes(column)) return `<td><strong class="best-score">${value}</strong></td>`;
        if (entries(r.second).includes(column)) return `<td><span class="second-score">${value}</span></td>`;
        return `<td>${value}</td>`;
      }).join("");
      return `<tr${r.highlight ? ' class="ours"' : ""}>${cells}</tr>`;
    }).join("");
    const id = "table-caption-" + ++tableNumber;
    const label = t.caption ? `aria-labelledby="${id}"` : 'aria-label="Results table"';
    const caveat = caveatBlock(t.caveat ?? extraCaveat);
    return `<figure class="result-table">${caption(t.caption, id)}<div class="table-scroller" tabindex="0" role="region" ${label}><table ${label}><thead><tr>${headers}</tr></thead><tbody>${rows}</tbody></table></div>${caveat}</figure>`;
  }

  function comparisonFigure(comparison, heading = "", source = "") {
    const left = comparison?.left;
    const right = comparison?.right;
    if (!url(left?.image) || !url(right?.image)) return "";
    const leftLabel = left.label || "Before";
    const rightLabel = right.label || "After";
    const title = heading ? `<strong>${escape(heading)}</strong>` : "";
    const captionHeader = left.answer && right.answer
      ? `<span class="comparison-question">${title}<span class="comparison-answer" data-left="${escape(left.answer)}" data-right="${escape(right.answer)}">${escape(left.answer)}</span></span>`
      : `<span class="comparison-labels"><span>${escape(leftLabel)}</span><span>${escape(rightLabel)}</span></span>${title}`;
    return `<figure class="comparison">
      <div class="comparison-stage"${comparison.autoplay ? ' style="--split: 100%"' : ""}>
        ${image(left.image, left.alt || leftLabel, 'loading="eager"', left.imageDark)}
        ${image(right.image, right.alt || rightLabel, 'class="comparison-right" loading="eager"', right.imageDark)}
        <input class="comparison-range" type="range" min="0" max="100" ${comparison.autoplay ? 'value="100" step="0.1"' : 'value="50"'}
          aria-label="${escape(`Compare ${leftLabel} and ${rightLabel}`)}" data-left-label="${escape(leftLabel)}">
        <span class="comparison-divider" aria-hidden="true"><span>‹ ›</span></span>
        ${comparison.autoplay ? '<button type="button" class="comparison-playback" aria-label="Pause automatic comparison"><span aria-hidden="true">Ⅱ</span></button>' : ""}
      </div>
      <figcaption>
        ${captionHeader}
        ${comparison.caption || left.caption || right.caption ? `<span class="comparison-caption" aria-live="${comparison.autoplay ? "off" : "polite"}" data-left="${escape(left.caption)}" data-right="${escape(right.caption)}">${escape(comparison.caption)}</span>` : ""}
        ${source}
      </figcaption>
    </figure>`;
  }

  let tabGroupId = 0;
  function tabList(prefix, ariaLabel, items, className = "") {
    const buttons = items.map((item, i) => `<button type="button" class="tab-button" role="tab" id="${prefix}-tab-${i}" aria-selected="${i === 0 ? "true" : "false"}" aria-controls="${item.panelId}" tabindex="${i === 0 ? "0" : "-1"}">${escape(item.label)}</button>`).join("");
    return `<div class="tab-list ${className}" role="tablist" aria-label="${escape(ariaLabel)}" data-tablist>${buttons}</div>`;
  }

  function benchmarkChart(chart, table, extraCaveat = null) {
    if (!chart) return "";
    const cfg = typeof chart === "object" ? chart : {};
    const caveat = caveatBlock(cfg.caveat ?? extraCaveat);
    if (entries(cfg.figureViews).length) {
      return `<div class="benchmark-chart-wrap">${blockFigure(cfg)}${caveat}</div>`;
    }
    if (url(cfg.image)) {
      return `<figure class="paper-figure benchmark-chart-figure">${figureVisual(cfg, "eager")}${caption(cfg.caption || table?.caption)}${caveat}</figure>`;
    }
    if (cfg.table) table = cfg.table;
    const cols = entries(table?.columns);
    const rows = entries(table?.rows);
    if (!cols.length || !rows.length) return "";
    const requested = entries(cfg.columns);
    const metricIndices = [];
    for (let c = 1; c < cols.length; c++) {
      if (requested.length && !requested.includes(cols[c])) continue;
      if (rows.some(r => Number.isFinite(parseFloat(str(r?.cells?.[c]).replace(/%/g, ""))))) {
        metricIndices.push(c);
      }
    }
    if (!metricIndices.length) return "";
    const unit = str(cfg.unit ?? "");
    const chartId = "bench-chart-" + ++tabGroupId;
    const panels = metricIndices.map((colIdx, mi) => {
      const colName = cols[colIdx];
      const bars = rows.map(r => {
        const raw = str(r?.cells?.[colIdx]).trim();
        const num = parseFloat(raw.replace(/%/g, ""));
        return {
          name: str(r?.cells?.[0]),
          raw,
          value: Number.isFinite(num) ? num : null,
          highlight: Boolean(r?.highlight),
          best: entries(r?.best).includes(colName)
        };
      }).filter(b => b.value !== null);
      const diverging = Boolean(cfg.diverging);
      const maxAbs = Math.max(...bars.map(b => Math.abs(b.value)), 0) || 1;
      const maxData = Math.max(...bars.map(b => b.value), 0);
      const scaleMax = Number.isFinite(Number(cfg.max)) && Number(cfg.max) > 0
        ? Number(cfg.max)
        : (maxData > 0 ? Math.max(maxData, Math.ceil((maxData * 1.1) / 5) * 5) : 100);
      const barRows = bars.map(b => {
        if (diverging) {
          const half = Math.min(50, (Math.abs(b.value) / maxAbs) * 50);
          const left = b.value >= 0 ? 50 : 50 - half;
          return `<li class="bar-row${b.highlight ? " ours" : ""}${b.best ? " is-best" : ""}${b.value < 0 ? " is-neg" : ""}">
          <span class="bar-name">${escape(b.name)}</span>
          <span class="bar-track diverging" aria-hidden="true"><span class="bar-fill" style="--bar-left: ${left.toFixed(2)}%; --bar-pct: ${half.toFixed(2)}%"></span></span>
          <span class="bar-val">${escape(rawHasUnit(b.raw, unit) ? b.raw : `${b.raw}${unit}`)}</span>
        </li>`;
        }
        const pct = Math.max(0, Math.min(100, (b.value / scaleMax) * 100)).toFixed(2);
        const valueLabel = rawHasUnit(b.raw, unit) ? b.raw : `${b.raw}${unit}`;
        return `<li class="bar-row${b.highlight ? " ours" : ""}${b.best ? " is-best" : ""}">
          <span class="bar-name">${escape(b.name)}</span>
          <span class="bar-track" aria-hidden="true"><span class="bar-fill" style="--bar-pct: ${pct}%"></span></span>
          <span class="bar-val">${b.best ? `<strong class="best-score">${escape(valueLabel)}</strong>` : escape(valueLabel)}</span>
        </li>`;
      }).join("");
      const panelId = `${chartId}-panel-${mi}`;
      const tabAttr = metricIndices.length > 1 ? ` role="tabpanel" aria-labelledby="${chartId}-tab-${mi}" data-tabpanel${mi ? " hidden" : ""}` : "";
      return `<div class="bar-chart-panel" id="${panelId}"${tabAttr}><ul class="bar-chart" aria-label="${escape(colName)}">${barRows}</ul></div>`;
    }).join("");
    const metricTabs = metricIndices.length > 1
      ? tabList(chartId, cfg.metricLabel || "Chart metric", metricIndices.map((colIdx, mi) => ({ label: cols[colIdx], panelId: `${chartId}-panel-${mi}` })), "benchmark-metric-tabs")
      : "";
    return `<figure class="benchmark-chart" ${metricIndices.length > 1 ? "data-tab-group" : ""}>${caption(cfg.caption || table?.caption)}<div class="benchmark-chart-box">${metricTabs}${panels}</div>${caveat}</figure>`;
  }

  function rawHasUnit(raw, unit) {
    return !unit || raw.endsWith(unit);
  }

  function benchmarkVariantBody(v) {
    const hasTable = Boolean(v?.table?.columns?.length && v?.table?.rows?.length);
    const hasChart = Boolean(v?.chart);
    const tableCaveat = v?.table?.caveat ?? v?.caveat;
    const chartCaveat = (typeof v?.chart === "object" && v.chart ? v.chart.caveat : null) ?? v?.caveat ?? v?.table?.caveat;
    if (hasTable && hasChart && v.collapseTable) {
      return `${paragraphs(v.summary)}${benchmarkChart(v.chart, v.table, chartCaveat)}${tableDetails(resultTable(v.table, tableCaveat), v.collapseTable)}`;
    }
    if (hasTable && hasChart) {
      const modeId = "bench-mode-" + ++tabGroupId;
      const tablePanelId = `${modeId}-panel-0`;
      const chartPanelId = `${modeId}-panel-1`;
      const toggle = tabList(modeId, v.modeLabel || "Result view", [
        { label: "Table", panelId: tablePanelId },
        { label: "Chart", panelId: chartPanelId }
      ], "benchmark-mode-tabs");
      return `${paragraphs(v.summary)}<div class="benchmark-mode" data-tab-group>
        <div class="benchmark-mode-bar">${toggle}</div>
        <div class="benchmark-mode-panel" id="${tablePanelId}" role="tabpanel" aria-labelledby="${modeId}-tab-0" data-tabpanel>${resultTable(v.table, tableCaveat)}</div>
        <div class="benchmark-mode-panel" id="${chartPanelId}" role="tabpanel" aria-labelledby="${modeId}-tab-1" data-tabpanel hidden>${benchmarkChart(v.chart, v.table, chartCaveat)}</div>
      </div>`;
    }
    if (hasTable) return `${paragraphs(v.summary)}${resultTable(v.table, tableCaveat)}`;
    if (hasChart) return `${paragraphs(v.summary)}${benchmarkChart(v.chart, v.table, chartCaveat)}`;
    return "";
  }

  function tableDetails(inner, label) {
    if (!inner) return "";
    const text = typeof label === "string" && label.trim() ? label : "Full table";
    return `<details class="table-details"><summary>${escape(text)}</summary>${inner}</details>`;
  }

  let radarId = 0;
  const RADAR_COLORS = ["#ec4647", "#00a383", "#e09a00", "#6a4ce2", "#2b8bd6", "#c2185b", "#7a8a99", "#8d6e63"];
  function radarSvg(axes, series, highlight) {
    const names = Object.keys(series);
    const n = axes.length, CX = 300, CY = 262, R = 190, INNER = 0.22;
    const lo = [], hi = [];
    for (let a = 0; a < n; a++) {
      const col = names.map(k => Number(series[k][a])).filter(Number.isFinite);
      lo.push(Math.min(...col)); hi.push(Math.max(...col));
    }
    const ang = i => -Math.PI / 2 + i * 2 * Math.PI / n;
    const rad = (i, v) => R * (INNER + (1 - INNER) * (hi[i] > lo[i] ? (v - lo[i]) / (hi[i] - lo[i]) : 1));
    const pt = (i, r) => [CX + r * Math.cos(ang(i)), CY + r * Math.sin(ang(i))];
    const f = x => x.toFixed(1);
    let g = "";
    for (const fr of [INNER, 0.48, 0.74, 1]) {
      g += `<polygon class="radar-ring${fr === 1 ? " outer" : ""}" points="${axes.map((_, i) => pt(i, R * fr).map(f).join(",")).join(" ")}"/>`;
    }
    axes.forEach((_, i) => { const p = pt(i, R); g += `<line class="radar-spoke" x1="${CX}" y1="${CY}" x2="${f(p[0])}" y2="${f(p[1])}"/>`; });
    let labels = "";
    axes.forEach((label, i) => {
      const p = pt(i, R + 30), c = Math.cos(ang(i));
      const anchor = Math.abs(c) < 0.2 ? "middle" : (c > 0 ? "start" : "end");
      const parts = str(label).split("\n");
      labels += `<text class="radar-axis" x="${f(p[0])}" y="${f(p[1] - (parts.length - 1) * 8)}" text-anchor="${anchor}" dominant-baseline="middle">${parts.map((t, k) => `<tspan x="${f(p[0])}" dy="${k ? 16 : 0}">${escape(t)}</tspan>`).join("")}</text>`;
    });
    const order = names.filter(k => k !== highlight).concat(names.includes(highlight) ? [highlight] : []);
    let shapes = "", ci = 0;
    const colorOf = {};
    for (const k of order) {
      const ours = k === highlight;
      const color = ours ? "var(--radar-ours, #243a7c)" : RADAR_COLORS[ci++ % RADAR_COLORS.length];
      colorOf[k] = color;
      const vals = series[k];
      const pts = vals.map((v, i) => pt(i, rad(i, Number(v))).map(f).join(",")).join(" ");
      const dots = vals.map((v, i) => { const p = pt(i, rad(i, Number(v))); return `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${ours ? 4.5 : 3}"><title>${escape(k)} · ${escape(str(axes[i]).replace("\n", " "))}: ${escape(String(v))}</title></circle>`; }).join("");
      shapes += `<g class="radar-series${ours ? " ours" : ""}" data-series="${escape(k)}" style="--series: ${color}"><polygon points="${pts}"/>${dots}</g>`;
    }
    const legend = names.map(k => `<button type="button" class="radar-key${k === highlight ? " ours" : ""}" data-series="${escape(k)}" aria-pressed="true" style="--series: ${colorOf[k]}"><span aria-hidden="true"></span>${escape(k)}</button>`).join("");
    return `<div class="radar-wrap"><svg class="radar-svg" viewBox="0 0 600 530" role="img" aria-label="Radar chart of accuracy per benchmark">${g}${shapes}${labels}</svg><div class="radar-legend">${legend}</div></div>`;
  }
  function radarChart(cfg) {
    const axes = entries(cfg?.axes), variants = entries(cfg?.variants).filter(v => v?.label && v.series);
    if (!axes.length || !variants.length) return "";
    const id = "radar-" + ++radarId;
    const many = variants.length > 1;
    const tabs = many ? tabList(id, cfg.variantLabel || "Setting", variants.map((v, i) => ({ label: v.label, panelId: `${id}-panel-${i}` })), "radar-tabs") : "";
    const panels = variants.map((v, i) => `<div class="radar-panel" id="${id}-panel-${i}"${many ? ` role="tabpanel" aria-labelledby="${id}-tab-${i}" data-tabpanel${i ? " hidden" : ""}` : ""}>${radarSvg(axes, v.series, cfg.highlight)}</div>`).join("");
    return `<figure class="radar-figure"${many ? " data-tab-group" : ""}>${tabs}${panels}${caption(cfg.caption)}</figure>`;
  }

  function benchmarkGroups(groups, options = {}) {
    const validGroups = entries(groups).map(g => {
      const variants = entries(g?.variants).filter(v => v?.label && (v.table?.rows?.length || v.chart));
      return g?.label && variants.length ? { ...g, variants } : null;
    }).filter(Boolean);
    if (!validGroups.length) return "";
    const outerId = "bench-group-" + ++tabGroupId;
    const groupTabs = tabList(outerId, options.groupLabel || "Benchmark group", validGroups.map((g, gi) => ({
      label: g.label,
      panelId: `${outerId}-panel-${gi}`
    })), "benchmark-group-tabs");
    const groupPanels = validGroups.map((g, gi) => {
      const innerId = `${outerId}-g${gi}-var`;
      const variantTabs = tabList(innerId, g.variantLabel || options.variantLabel || "Benchmark variant", g.variants.map((v, vi) => ({
        label: v.label,
        panelId: `${innerId}-panel-${vi}`
      })), "benchmark-variant-tabs");
      const variantPanels = g.variants.map((v, vi) => `<div class="benchmark-view" id="${innerId}-panel-${vi}" role="tabpanel" aria-labelledby="${innerId}-tab-${vi}" data-tabpanel${vi ? " hidden" : ""}>${benchmarkVariantBody(v)}</div>`).join("");
      return `<div class="benchmark-group-panel" id="${outerId}-panel-${gi}" role="tabpanel" aria-labelledby="${outerId}-tab-${gi}" data-tabpanel${gi ? " hidden" : ""}>
        ${paragraphs(g.summary)}
        <div class="benchmark-variants" data-tab-group>${variantTabs}${variantPanels}</div>
      </div>`;
    }).join("");
    return `<div class="benchmark benchmark-grouped" data-tab-group>${groupTabs}${groupPanels}</div>`;
  }

  let benchmarkGroup = 0;
  function benchmarkTables(benchmarks) {
    if (benchmarks && !Array.isArray(benchmarks) && Array.isArray(benchmarks.groups)) {
      return benchmarkGroups(benchmarks.groups, benchmarks);
    }
    const views = entries(benchmarks).filter(v => v?.label && (v.table?.rows?.length || v.chart));
    if (!views.length) return "";
    const group = "benchmark-" + ++benchmarkGroup;
    const panels = views.map((v, i) => `<div class="benchmark-view" id="${group}-${i}" data-panel${i ? " hidden" : ""}>
      ${benchmarkVariantBody(v)}</div>`).join("");
    return `<div class="benchmark" data-panel-group>${panelPicker(group, "Benchmark backbone", views.map(v => v.label))}${panels}</div>`;
  }

  // Optional page icon set (assets/icons/apack-icons.js defines window.PAPER_EXTRA_ICONS / _NAMES); absent -> no icon.
  const extraIconNames = new Set(entries(window.PAPER_EXTRA_ICON_NAMES).map(str));
  const noteIcon = name => extraIconNames.has(str(name)) ? `<svg class="icon note-icon" aria-hidden="true"><use href="#ap-${escape(name)}"/></svg>` : "";
  function readingNotes(notes) {
    const items = entries(notes).filter(n => n?.heading && n.text);
    if (!items.length) return "";
    return `<dl class="reading-notes">${items.map(n => `<div><dt>${noteIcon(n.icon)}${escape(n.heading)}</dt><dd>${escape(n.text)}</dd></div>`).join("")}</dl>`;
  }

  function pairedScoring(example) {
    const questions = entries(example?.observations);
    if (questions.length !== 3) return "";
    const answers = questions.map(q => {
      const correct = q.answer === q.expected;
      return `<td>${escape(q.answer)} <span class="${correct ? "sce-correct" : "sce-missed"}" aria-hidden="true">${correct ? "✓" : "×"}</span><span class="sr-only">${correct ? " (correct)" : " (incorrect)"}</span></td>`;
    }).join("");
    return `<figure class="paired-scoring">
      <table aria-label="Worked example of paired scoring from Figure 1">
        <thead><tr><th scope="col">Asked at</th><th scope="col">t₁ · Day</th><th colspan="2">t₂ · Night</th></tr></thead>
        <tbody>
          <tr><th scope="row">Question about</th>${questions.map(q => `<td>${escape(q.state)}</td>`).join("")}</tr>
          <tr><th scope="row">Ground truth</th>${questions.map(q => `<td>${escape(q.expected)}</td>`).join("")}</tr>
          <tr><th scope="row">Example answer</th>${answers}</tr>
          <tr class="sce-pair"><th scope="row" rowspan="2">Scored together</th><td colspan="2"><div class="sce-cross-time"><b>Cross-time</b><span>${escape(example.crossTime)}</span></div></td><td></td></tr>
          <tr class="sce-pair"><td></td><td colspan="2"><div class="sce-cross-state"><b>Cross-state</b><span>${escape(example.crossState)}</span></div></td></tr>
        </tbody>
      </table>
      <figcaption>${escape(example.caption)} ${example.source ? link(example.source, "Figure 1 in the paper ↗") : ""}</figcaption>
    </figure>`;
  }

  function loopMedia(clip) {
    if (!clip) return "";
    const src = url(clip.src);
    const poster = url(clip.poster);
    if (!src && !poster && !clip.placeholder) return "";
    let content;
    if (!src) {
      content = (poster ? image(clip.poster, "", 'loading="lazy"') : "")
        + (clip.placeholder ? `<span class="clip-placeholder">${icon("video")}${escape(clip.placeholder)}</span>` : "");
    } else if (/\.gif(?:[?#]|$)/i.test(clip.src)) {
      content = image(clip.src, clip.alt, 'loading="lazy"');
    } else {
      content = `<video muted autoplay loop playsinline controls preload="metadata" aria-label="${escape(clip.alt || "Motivation clip")}" src="${src}"${poster ? ` poster="${poster}"` : ""}></video>`;
    }
    return `<div class="loop-media${clip.width === "wide" ? " video-wide" : ""}">${content}</div>`;
  }

  function pendingCard(block, wrap = true) {
    if (hidePending) return "";
    const anchor = block?.id ? ` id="${escape(block.id)}"` : "";
    const heading = block?.heading ? `<h3 class="pending-heading">${escape(block.heading)}</h3>` : "";
    const text = str(block?.pendingText).trim() || "Content coming soon.";
    const card = `<div class="pending-card" role="status">${icon("hourglass")}<div class="pending-card-body">${heading}<p class="pending-text">${escape(text)}</p></div></div>`;
    return wrap ? `<div class="story-block"${anchor}>${card}</div>` : card;
  }

  function isSectionAllPending(sec) {
    if (!sec || typeof sec !== "object") return false;
    if (sec.pending === true) return true;
    const blocks = entries(sec.blocks).filter(Boolean);
    return blocks.length > 0 && blocks.every(b => b.pending === true);
  }

  let scrubberCount = 0;
  function tokenScrubber(cfg) {
    if (!cfg || (!url(cfg.src) && !cfg.data)) return "";
    const id = "token-scrubber-" + ++scrubberCount;
    if (cfg.data) {
      window.__PAPER_SCRUBBER_DATA__ = window.__PAPER_SCRUBBER_DATA__ || {};
      window.__PAPER_SCRUBBER_DATA__[id] = cfg.data;
    }
    const intervalAttr = Number.isFinite(Number(cfg.intervalMs)) ? ` data-interval="${Number(cfg.intervalMs)}"` : "";
    const srcAttr = url(cfg.src) ? ` data-src="${url(cfg.src)}"` : "";
    const inlineAttr = cfg.data ? ` data-inline-id="${id}"` : "";
    return `<figure class="token-scrubber" data-token-scrubber${srcAttr}${inlineAttr}${intervalAttr}>
      <div class="scrubber-header">
        <div class="scrubber-legend" aria-label="Token legend">
          <span class="legend-item"><i class="legend-swatch" data-swatch="video" aria-hidden="true"></i>Video kept</span>
          <span class="legend-item"><i class="legend-swatch" data-swatch="audio" aria-hidden="true"></i>Audio kept</span>
          <span class="legend-item"><i class="legend-swatch" data-swatch="dropped" aria-hidden="true"></i>Dropped</span>
        </div>
        <div class="scrubber-readout" aria-live="polite">Loading token map…</div>
      </div>
      <div class="scrubber-stage">
        <canvas class="scrubber-canvas" role="img" aria-label="${escape(cfg.alt || cfg.heading || "Token retention visualization")}"></canvas>
      </div>
      <div class="scrubber-controls">
        <button type="button" class="scrubber-play" aria-label="Play stage animation" aria-pressed="false">
          <span class="play-icon">${icon("play")}</span><span class="pause-icon" hidden>${icon("pause")}</span>
          <span class="scrubber-play-text">Play</span>
        </button>
        <div class="scrubber-slider-wrap">
          <label class="sr-only" for="${id}-range">${escape(cfg.rangeLabel || "Layer or stage")}</label>
          <input id="${id}-range" class="scrubber-range" type="range" min="0" max="0" step="1" value="0" disabled>
          <div class="scrubber-ticks" aria-hidden="true"></div>
        </div>
        <span class="scrubber-stage-name"></span>
      </div>
      ${caption(cfg.caption)}
    </figure>`;
  }

  function formatTimestamp(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const pad = n => String(n).padStart(2, "0");
    return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${mins}:${pad(secs)}`;
  }

  function overviewVideo(video) {
    if (!video) return "";
    if (video.pending === true) return pendingCard({ pendingText: video.pendingText }, false);
    const wideClass = video.width === "wide" ? " video-wide" : "";
    const src = url(video.src);
    const poster = url(video.poster);
    if (src) {
      const captionsVtt = url(video.captionsVtt);
      const chaptersVtt = url(video.chaptersVtt);
      const tracks =
        (captionsVtt ? `<track kind="captions" src="${captionsVtt}" srclang="${escape(video.captionsLang || "en")}" label="${escape(video.captionsLabel || "English")}" default>` : "") +
        (chaptersVtt ? `<track kind="chapters" src="${chaptersVtt}" srclang="${escape(video.chaptersLang || "en")}" label="Chapters">` : "");
      const chapters = entries(video.chapters)
        .filter(c => c && Number.isFinite(Number(c.t)) && str(c.label).trim())
        .map(c => ({ t: Number(c.t), label: str(c.label).trim() }))
        .sort((a, b) => a.t - b.t);
      const hasChapters = chapters.length > 0 || Boolean(chaptersVtt);
      const videoEl = `<video class="overview-player${hasChapters ? "" : wideClass}" controls playsinline preload="metadata" aria-label="${escape(video.alt || video.heading || "Project video")}" src="${src}"${poster ? ` poster="${poster}"` : ""}>${tracks}</video>`;
      if (!hasChapters) {
        return video.caption ? `<figure class="paper-figure video-figure${wideClass}">${videoEl}${caption(video.caption)}</figure>` : videoEl;
      }
      const listItems = chapters.map((c, i) => `<li><button type="button" class="chapter-button${i === 0 ? " is-active" : ""}" data-chapter-time="${c.t}"${i === 0 ? ' aria-current="true"' : ""}><span class="chapter-time">${formatTimestamp(c.t)}</span><span class="chapter-label">${escape(c.label)}</span></button></li>`).join("");
      const layoutClass = video.chapterLayout === "below" ? " chapters-below" : "";
      const wrapper = `<div class="video-with-chapters${wideClass}${layoutClass}" data-video-chapters${chaptersVtt ? ` data-chapters-vtt="${chaptersVtt}"` : ""}>
        <div class="video-player-wrap">${videoEl}</div>
        <nav class="video-chapters" aria-label="${escape(video.chaptersLabel || "Video chapters")}">
          <p class="chapters-heading">${escape(video.chaptersHeading || "Chapters")}</p>
          <ol class="chapter-list">${listItems}</ol>
        </nav>
      </div>`;
      return video.caption ? `<figure class="paper-figure video-figure">${wrapper}${caption(video.caption)}</figure>` : wrapper;
    }
    if (!video.placeholder) return "";
    return `<div class="overview-poster${wideClass}">${poster ? image(video.poster, "", 'class="overview-cover" loading="lazy"') : ""}
      <span class="video-status">${icon("video")}${escape(video.placeholder)}</span></div>`;
  }

  function statRow(stats) {
    const items = entries(stats).filter(st => st?.value && st?.label);
    if (!items.length) return "";
    return `<div class="stat-row">${items.map(st => `<div class="stat-card${st.ours === false ? "" : " ours"}"><span class="stat-value">${escape(st.value)}</span><span class="stat-label">${escape(st.label)}</span></div>`).join("")}</div>`;
  }

  function contentBlocks(blocks) {
    return entries(blocks).filter(Boolean).map(block => {
      if (block.pending === true) return pendingCard(block);
      const copy = (block.heading ? `<h3>${escape(block.heading)}</h3>` : "") + paragraphs(block.text) + statRow(block.stats);
      const frames = entries(block.frames).filter(f => url(f?.image));
      const stills = frames.map(f => `<figure>${figureButton(image(f.image, f.alt, "", f.imageDark), f.label || f.alt)}${caption(f.label)}</figure>`).join("");
      const frameStrip = stills ? `<div class="frame-strip">${stills}</div>` : "";
      const figure = blockFigure(block);
      const reference = block.link?.label && url(block.link.url) ? `<p class="block-link">${link(block.link.url, escape(block.link.label))}</p>` : "";
      const scrubber = block.type === "tokenScrubber" ? tokenScrubber(block) : tokenScrubber(block.tokenScrubber);
      const videoBlock = block.type === "video" ? overviewVideo(block) : overviewVideo(block.video);
      const media = frameStrip + figure + comparisonFigure(block.comparison) + loopMedia(block.loopMedia) + pairedScoring(block.pairedScoring) + scrubber + videoBlock;
      const tableRaw = resultTable(block.table, block.caveat) + benchmarkTables(block.benchmarks) + benchmarkGroups(block.groups, block);
      const chartTop = radarChart(block.radar) + (block.chart ? benchmarkChart(block.chart, block.table, block.caveat) : "");
      const table = chartTop + (block.collapseTable ? tableDetails(tableRaw, block.collapseTable) : tableRaw);
      const notes = readingNotes(block.notes);
      if (!(copy || media || table || reference || notes)) return "";
      const split = block.layout === "split" && copy && media && block.loopMedia?.width !== "wide" && !scrubber && !videoBlock;
      const anchor = block.id ? ` id="${escape(block.id)}"` : "";
      return `<div class="story-block${split ? " story-split" : ""}"${anchor}>${copy || reference ? `<div class="story-copy">${copy}${reference}${split ? notes : ""}</div>` : ""}${media}${table}${split ? "" : notes}</div>`;
    }).join("");
  }

  const m = paper.method ?? {};
  const r = paper.results ?? {};
  const methodFigure = m.image ? `<figure class="method-figure">${figureButton(image(m.image, m.alt, 'loading="lazy"', m.imageDark), "method figure")}${caption(m.caption)}</figure>` : "";
  const source = r.source?.label && url(r.source.url) ? `<p class="table-note">${link(r.source.url, escape(r.source.label))}</p>` : "";
  const bib = str(paper.bibtex).trim();
  const code = bib ? `<div class="code-box"><button type="button" id="copy-cite" class="copy" title="Copy BibTeX" aria-label="Copy BibTeX">${icon("copy")}</button><pre tabindex="0"><code id="bibtex">${escape(bib)}</code></pre></div><p id="copy-status" class="copy-status" role="status"></p>` : "";
  function motivationBlock(motivation = {}) {
    const points = entries(motivation.points).filter(p => p?.title || p?.text);
    if (!points.length) return "";
    return `<div class="motivation-grid">${points.map(p => `<article class="motivation-point">
      ${p.image ? figureButton(image(p.image, p.alt, 'class="motivation-image" loading="lazy"', p.imageDark), p.title || p.alt) : ""}
      ${p.title ? `<h3>${escape(p.title)}</h3>` : ""}${paragraphs(p.text)}
    </article>`).join("")}</div>`;
  }

  function builtInBody(secObj, renderFn) {
    if (hidePending && isSectionAllPending(secObj)) return "";
    if (secObj?.pending === true) return pendingCard({ pendingText: secObj.pendingText }, false);
    return renderFn();
  }

  function buildSections() {
    const builtIns = new Map([
      ["video", { name: "Video", heading: paper.video?.heading || "Project video", body: builtInBody(paper.video, () => overviewVideo(paper.video)), wide: true }],
      ["abstract", { name: "Abstract", body: builtInBody(paper.abstractSection, () => paragraphs(paper.abstract)) }],
      ["motivation", { name: "Motivation", heading: paper.motivation?.heading, body: builtInBody(paper.motivation, () => motivationBlock(paper.motivation ?? {}) + contentBlocks(paper.motivation?.blocks)), wide: true }],
      ["method", { name: "Method", body: builtInBody(m, () => paragraphs(m.text) + methodFigure + contentBlocks(m.blocks)), wide: Boolean(m.image || m.blocks?.length) }],
      ["results", { name: "Results", body: builtInBody(r, () => paragraphs(r.text) + resultTable(r.table, r.caveat) + source + contentBlocks(r.blocks)), wide: Boolean(r.blocks?.length) }],
      ["citation", { name: "Citation", heading: "BibTeX citation", body: builtInBody(paper.citationSection, () => code) }]
    ]);
    const order = Array.isArray(paper.sections) ? paper.sections : [...builtIns.keys()];
    const sections = [];
    const used = new Set();
    for (const item of order) {
      if (typeof item === "string") {
        const section = builtIns.get(item);
        if (section?.body && !used.has(item)) {
          used.add(item);
          sections.push({ ...section, id: item });
        }
        continue;
      }
      if (!item?.title) continue;
      if (hidePending && isSectionAllPending(item)) continue;
      const body = item.pending === true
        ? pendingCard({ pendingText: item.pendingText }, false)
        : contentBlocks([item, ...entries(item.blocks)]);
      if (!body) continue;
      const slug = str(item.id || item.title).normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-+|-+$/g, "");
      const base = `section-${slug || "topic"}`;
      let id = base;
      for (let n = 2; used.has(id); n++) id = `${base}-${n}`;
      used.add(id);
      sections.push({
        id,
        name: item.navLabel || item.title,
        heading: item.title,
        body,
        wide: Boolean(
          item.image || item.table || item.comparison || item.frames?.length ||
          item.blocks?.length || item.groups?.length || item.benchmarks?.length ||
          item.tokenScrubber || item.type === "tokenScrubber" || item.video || item.type === "video"
        )
      });
    }
    return sections;
  }

  const sections = buildSections();
  const nav = sections.map(s => `<a href="#${s.id}">${escape(s.name)}</a>`).join("");
  const body = sections.map(s => `<section class="paper-section ${s.wide ? "container" : "reading"} ${s.id === "citation" ? "citation" : ""}" id="${s.id}">
    <h2 class="section-title">${escape(s.heading || s.name)}</h2>${s.body}</section>`).join("");
  const brand = lab.name ? link(lab.url, (lab.logo ? image(lab.logo, "", 'width="27" height="30"', lab.logoDark) : "") + `<span class="brand-type"><strong>${escape(lab.name)}</strong>${lab.institution ? `<span class="brand-school">${escape(lab.institution)}</span>` : ""}</span>`, "brand") : "";
  const identity = brand || (lab.institution ? `<span class="brand-school">${escape(lab.institution)}</span>` : "");
  const partners = entries(lab.partners).filter(pt => url(pt?.image)).map(pt => {
    const img = image(pt.image, pt.alt || "", `class="partner-logo ${escape(pt.className || "")}"`, pt.imageDark);
    return url(pt.url) ? link(pt.url, img, "partner-link") : `<span class="partner-link">${img}</span>`;
  }).join("");
  const signature = identity && partners
    ? `<div class="brand-signature brand-partners">${identity}<span class="partner-sep" aria-hidden="true"></span>${partners}</div>`
    : identity && url(lab.landmark)
    ? `<div class="brand-signature">${identity}${image(lab.landmark, "", 'class="brand-landmark" aria-hidden="true" width="480" height="160"', lab.landmarkDark)}</div>`
    : identity;
  const works = moreWorks();
  const themeButton = `<button type="button" id="theme-toggle" class="theme-switch" aria-label="Dark mode" aria-pressed="false"><span class="night-icon">${icon("moon")}</span><span class="day-icon">${icon("sun")}</span><span class="theme-label">Dark</span></button>`;
  const head = `<header class="site-head"><div class="bar">${signature}${nav ? `<nav class="section-nav" aria-label="Paper sections">${nav}</nav>` : ""}<div class="header-actions">${themeButton}${works}</div></div></header>`;
  const credits = entries(paper.credits).filter(c => c?.label).map(c => link(c.url, escape(c.label))).join(" · ");
  const footer = lab.name || credits ? `<footer><div class="foot-inner">${lab.name ? link(lab.url,escape(lab.name),"footer-lab") : ""}${credits ? `<span>${credits}</span>` : ""}</div></footer>` : "";
  document.title = lab.name ? `${title} · ${lab.name}` : title;
  const descMeta = document.querySelector('meta[name="description"]');
  if (descMeta) descMeta.content = paper.tagline || title;
  if (lab.logo) {
    const favicon = document.createElement("link");
    favicon.rel = "icon";
    favicon.href = lab.logo;
    document.head.append(favicon);
  }
  const extraIconLibrary = str(window.PAPER_EXTRA_ICONS).trim() ? `<svg xmlns="http://www.w3.org/2000/svg" class="symbols" aria-hidden="true">${window.PAPER_EXTRA_ICONS}</svg>` : "";
  document.getElementById("paper-page").innerHTML = `${iconLibrary}${extraIconLibrary}<a class="skip" href="#main">Skip to paper</a>${head}<main id="main">${masthead()}${teaser()}${body}</main>${footer}`;
}

// Classic scripts can also load sibling files when index.html is opened from disk.
function defineSection(content) {
  document.currentScript.paperSection = content;
}

function loadSectionFile(path, retry = true) {
  return new Promise(resolve => {
    const script = document.createElement("script");
    script.src = window.PAPER_BUILD ? `${path}${path.includes("?") ? "&" : "?"}v=${window.PAPER_BUILD}` : path;  // cache-busting per publish
    script.onload = () => {
      if (!script.paperSection) console.error("Missing defineSection(...) in", path);
      resolve(script.paperSection);
    };
    script.onerror = () => {
      if (retry) {
        script.remove();
        resolve(loadSectionFile(path, false));
        return;
      }
      console.error("Could not load paper section:", path);
      resolve(null);
    };
    document.head.append(script);
  });
}

async function loadPaperSections(paper) {
  if (!Array.isArray(paper.sectionFiles)) return paper;
  const files = [...new Set(paper.sectionFiles)];
  const parts = await Promise.all(files.map(loadSectionFile));
  const result = { ...paper, sections: [] };
  for (const part of parts) {
    if (!part) continue;
    switch (part.type) {
      case "abstract":
        result.abstract = part.text;
        result.abstractSection = part;
        break;
      case "citation":
        result.bibtex = part.bibtex;
        result.citationSection = part;
        break;
      case "video":
      case "motivation":
      case "method":
      case "results": result[part.type] = part; break;
      default: result.sections.push(part); continue;
    }
    result.sections.push(part.type);
  }
  return result;
}
