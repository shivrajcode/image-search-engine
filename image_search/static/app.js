"use strict";

const $ = (selector) => document.querySelector(selector);
const MIN_REGION = 0.03; // a drag smaller than 3% of the image is treated as a click

const state = {
  queryFile: null,        // File the user searches with
  region: null,           // {x, y, w, h} in 0..1 image coordinates, or null for whole image
  controller: null,       // AbortController of the in-flight catalog search
  webController: null,    // AbortController of the in-flight web search
  webEnabled: false,      // server has a web search provider configured
  catalogOffset: 0,
  catalogLoaded: false,
};

// -- API -------------------------------------------------------------------------------

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d) => d.msg).join("; ")
      : body.detail;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return body;
}

function startRequest() {
  if (state.controller) state.controller.abort();
  state.controller = new AbortController();
  return state.controller.signal;
}

function startWebRequest() {
  if (state.webController) state.webController.abort();
  state.webController = new AbortController();
  return state.webController.signal;
}

// -- Views -----------------------------------------------------------------------------

function showView(name) {
  for (const tab of document.querySelectorAll(".tab")) {
    const active = tab.dataset.view === name;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
  }
  for (const view of document.querySelectorAll(".view")) {
    view.hidden = view.id !== `view-${name}`;
  }
  if (name === "catalog" && !state.catalogLoaded) loadCatalog(true);
}

function setStatus(element, text, isError = false) {
  element.textContent = text;
  element.classList.toggle("error", isError);
}

async function refreshCount() {
  try {
    const health = await api("/api/health");
    $("#catalog-count").textContent = `(${health.images})`;
    state.webEnabled = health.web_search;
  } catch {
    $("#catalog-count").textContent = "";
  }
}

// -- Cards -----------------------------------------------------------------------------

function renderCard(image, { score = null, deletable = false } = {}) {
  const node = $("#card-template").content.firstElementChild.cloneNode(true);
  const name = image.title || image.original_name || `Image #${image.id}`;

  node.querySelector(".thumb").href = image.url;
  const img = node.querySelector("img");
  img.src = image.url;
  img.alt = name;
  node.querySelector(".card-title").textContent = name;
  node.querySelector(".card-title").title = name;

  const meta = [];
  if (score !== null) meta.push(`${Math.round(Math.max(0, score) * 100)}% match`);
  if (image.tags.length) meta.push(image.tags.join(", "));
  node.querySelector(".card-meta").textContent = meta.join(" · ");

  const source = node.querySelector(".source");
  if (image.source_url) {
    source.href = image.source_url;
    source.title = image.source_url;
  } else {
    source.remove();
  }

  node.querySelector(".similar").addEventListener("click", () => searchSimilar(image));

  const del = node.querySelector(".delete");
  if (deletable) {
    del.hidden = false;
    del.addEventListener("click", async () => {
      if (!confirm(`Remove “${name}” from the catalog?`)) return;
      try {
        await api(`/api/images/${image.id}`, { method: "DELETE" });
        node.remove();
        state.catalogOffset = Math.max(0, state.catalogOffset - 1);
        refreshCount();
      } catch (err) {
        setStatus($("#catalog-status"), err.message, true);
      }
    });
  }
  return node;
}

function renderResults(results, title) {
  const grid = $("#results");
  grid.replaceChildren(...results.map((r) => renderCard(r.image, { score: r.score })));
  $("#results-title").textContent = title;
  $("#results-empty").hidden = results.length > 0;
  $("#results-empty").textContent = results.length
    ? ""
    : "No matches. Add images to the catalog to make them searchable.";
}

function renderLabels(labels) {
  const list = $("#label-chips");
  list.replaceChildren(
    ...labels.map(({ label, score }) => {
      const li = document.createElement("li");
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.title = `Search the catalog for “${label}”`;
      chip.append(label, " ");
      const pct = document.createElement("small");
      pct.textContent = `${Math.round(score * 100)}%`;
      chip.append(pct);
      chip.addEventListener("click", () => {
        $("#text-query").value = label;
        searchText(label);
      });
      li.append(chip);
      return li;
    }),
  );
  $("#labels").hidden = labels.length === 0;
}

// -- Web results -----------------------------------------------------------------------

function renderWebCard(match) {
  const node = $("#web-card-template").content.firstElementChild.cloneNode(true);
  const thumb = node.querySelector(".thumb");
  thumb.href = match.link;
  const img = thumb.querySelector("img");
  if (match.thumbnail) {
    img.src = match.thumbnail;
    img.alt = match.title;
  } else {
    img.remove();
  }
  node.querySelector(".card-title").textContent = match.title;
  node.querySelector(".card-title").title = match.title;

  const source = node.querySelector(".card-source");
  const favicon = source.querySelector(".favicon");
  if (match.source_icon) favicon.src = match.source_icon;
  else favicon.remove();
  source.querySelector("span").textContent = match.source || new URL(match.link).hostname;

  const meta = node.querySelector(".card-meta");
  if (match.price) {
    node.querySelector(".card-price").textContent = match.price.value;
    if (match.in_stock !== null) {
      const stock = document.createElement("span");
      stock.className = match.in_stock ? "in-stock" : "out-of-stock";
      stock.textContent = match.in_stock ? "In stock" : "Out of stock";
      meta.append(stock);
    }
  }
  if (match.rating !== null) {
    if (meta.childNodes.length) meta.append(" · ");
    const reviews = match.reviews !== null ? ` (${match.reviews.toLocaleString()})` : "";
    meta.append(`★ ${match.rating.toFixed(1)}${reviews}`);
  }

  const action = node.querySelector(".buy");
  action.href = match.link;
  action.textContent = match.price ? "Buy ↗" : "Visit ↗";
  action.classList.toggle("primary", Boolean(match.price));
  return node;
}

function hideWeb() {
  if (state.webController) state.webController.abort();
  $("#web").hidden = true;
}

function renderWeb(data) {
  $("#shop").replaceChildren(...data.products.map(renderWebCard));
  $("#shop-section").hidden = data.products.length === 0;
  $("#pages").replaceChildren(...data.pages.map(renderWebCard));
  $("#pages-section").hidden = data.pages.length === 0;

  $("#related").replaceChildren(
    ...data.related
      .filter((r) => r.link)
      .map((r) => {
        const li = document.createElement("li");
        const chip = document.createElement("a");
        chip.className = "chip";
        chip.href = r.link;
        chip.target = "_blank";
        chip.rel = "noopener noreferrer";
        chip.textContent = `🔍 ${r.query}`;
        li.append(chip);
        return li;
      }),
  );

  const lens = $("#lens-link");
  lens.hidden = !data.google_lens_url;
  if (data.google_lens_url) lens.href = data.google_lens_url;

  const total = data.products.length + data.pages.length;
  setStatus(
    $("#web-status"),
    total
      ? `${data.products.length} to buy · ${data.pages.length} ${data.pages.length === 1 ? "page" : "pages"}`
      : "No matches found on the web.",
  );
}

async function searchWeb(form) {
  if (!state.webEnabled) return;
  const status = $("#web-status");
  $("#web").hidden = false;
  for (const id of ["#shop-section", "#pages-section", "#lens-link"]) $(id).hidden = true;
  $("#related").replaceChildren();
  setStatus(status, "Searching the web…");
  try {
    const signal = startWebRequest();
    renderWeb(await api("/api/search/web", { method: "POST", body: form, signal }));
  } catch (err) {
    if (err.name !== "AbortError") setStatus(status, err.message, true);
  }
}

// -- Searches --------------------------------------------------------------------------

function queryForm() {
  const form = new FormData();
  form.append("file", state.queryFile);
  if (state.region) {
    form.append("crop_x", state.region.x.toFixed(5));
    form.append("crop_y", state.region.y.toFixed(5));
    form.append("crop_w", state.region.w.toFixed(5));
    form.append("crop_h", state.region.h.toFixed(5));
  }
  return form;
}

async function searchImage() {
  if (!state.queryFile) return;
  const status = $("#search-status");
  searchWeb(queryForm());
  setStatus(status, "Searching…");
  try {
    const signal = startRequest();
    const data = await api("/api/search/image", { method: "POST", body: queryForm(), signal });
    renderLabels(data.labels);
    renderResults(data.results, "In your catalog");
    setStatus(status, `${data.results.length} results`);
  } catch (err) {
    if (err.name !== "AbortError") setStatus(status, err.message, true);
  }
}

async function searchText(query) {
  const status = $("#search-status");
  setStatus(status, "Searching…");
  try {
    const signal = startRequest();
    const data = await api(`/api/search/text?q=${encodeURIComponent(query)}`, { signal });
    $("#labels").hidden = true;
    hideWeb();
    renderResults(data.results, `Results for “${query}”`);
    setStatus(status, `${data.results.length} results`);
  } catch (err) {
    if (err.name !== "AbortError") setStatus(status, err.message, true);
  }
}

async function searchSimilar(image) {
  showView("search");
  const status = $("#search-status");
  setStatus(status, "Searching…");
  try {
    const signal = startRequest();
    const data = await api(`/api/images/${image.id}/similar`, { signal });
    $("#labels").hidden = true;
    hideWeb();
    renderResults(data.results, `Similar to “${image.title || image.original_name || `#${image.id}`}”`);
    setStatus(status, `${data.results.length} results`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    if (err.name !== "AbortError") setStatus(status, err.message, true);
  }
}

// -- Query image & region selection ----------------------------------------------------

function setQueryFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    setStatus($("#search-status"), "Please choose an image file.", true);
    return;
  }
  const img = $("#query-image");
  if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(file);
  state.queryFile = file;
  state.region = null;
  $("#selection").hidden = true;
  $("#dropzone-empty").hidden = true;
  $("#stage").hidden = false;
  $("#query-actions").hidden = false;
  $("#dropzone").classList.add("has-image");
  searchImage();
}

function clearQuery() {
  const img = $("#query-image");
  if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
  img.removeAttribute("src");
  state.queryFile = null;
  state.region = null;
  hideWeb();
  $("#stage").hidden = true;
  $("#selection").hidden = true;
  $("#dropzone-empty").hidden = false;
  $("#query-actions").hidden = true;
  $("#dropzone").classList.remove("has-image");
  $("#query-file").value = "";
}

function drawSelection(region) {
  const sel = $("#selection");
  if (!region) {
    sel.hidden = true;
    return;
  }
  Object.assign(sel.style, {
    left: `${region.x * 100}%`,
    top: `${region.y * 100}%`,
    width: `${region.w * 100}%`,
    height: `${region.h * 100}%`,
  });
  sel.hidden = false;
}

function setupRegionSelection() {
  const stage = $("#stage");
  let start = null;

  const point = (event) => {
    const rect = $("#query-image").getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    };
  };
  const boxFrom = (a, b) => ({
    x: Math.min(a.x, b.x),
    y: Math.min(a.y, b.y),
    w: Math.abs(a.x - b.x),
    h: Math.abs(a.y - b.y),
  });

  stage.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    event.stopPropagation();
    stage.setPointerCapture(event.pointerId);
    start = point(event);
  });
  stage.addEventListener("pointermove", (event) => {
    if (start) drawSelection(boxFrom(start, point(event)));
  });
  stage.addEventListener("pointerup", (event) => {
    if (!start) return;
    const box = boxFrom(start, point(event));
    start = null;
    if (box.w < MIN_REGION || box.h < MIN_REGION) {
      drawSelection(state.region); // a click keeps the current selection
      return;
    }
    state.region = box;
    drawSelection(box);
    searchImage();
  });
  stage.addEventListener("click", (event) => event.stopPropagation());
}

function setupDropzone() {
  const zone = $("#dropzone");
  const input = $("#query-file");

  zone.addEventListener("click", () => {
    if (!state.queryFile) input.click();
  });
  zone.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && !state.queryFile) {
      event.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", () => setQueryFile(input.files[0]));

  for (const type of ["dragenter", "dragover"]) {
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add("is-dragover");
    });
  }
  for (const type of ["dragleave", "drop"]) {
    zone.addEventListener(type, () => zone.classList.remove("is-dragover"));
  }
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    setQueryFile(event.dataTransfer.files[0]);
  });

  document.addEventListener("paste", (event) => {
    if ($("#view-search").hidden) return;
    const item = [...event.clipboardData.items].find((i) => i.type.startsWith("image/"));
    if (item) setQueryFile(item.getAsFile());
  });

  $("#reset-region").addEventListener("click", () => {
    state.region = null;
    drawSelection(null);
    searchImage();
  });
  $("#new-image").addEventListener("click", () => {
    clearQuery();
    input.click();
  });
}

// -- Add images ------------------------------------------------------------------------

function setupAddForm() {
  $("#add-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const files = [...$("#add-files").files];
    if (!files.length) return;
    const log = $("#upload-log");
    const submit = $("#add-submit");
    log.replaceChildren();
    submit.disabled = true;

    let added = 0;
    for (const file of files) {
      const entry = document.createElement("li");
      entry.textContent = `${file.name} — uploading…`;
      log.append(entry);
      const form = new FormData();
      form.append("file", file);
      for (const [field, id] of [["title", "#add-title"], ["source_url", "#add-url"], ["tags", "#add-tags"]]) {
        const value = $(id).value.trim();
        if (value) form.append(field, value);
      }
      try {
        const result = await api("/api/images", { method: "POST", body: form });
        entry.className = "ok";
        entry.textContent = `${file.name} — ${result.created ? "added" : "already in catalog"}`;
        if (result.created) added += 1;
      } catch (err) {
        entry.className = "err";
        entry.textContent = `${file.name} — ${err.message}`;
      }
    }

    submit.disabled = false;
    if (added) {
      $("#add-form").reset();
      state.catalogLoaded = false;
      refreshCount();
    }
  });
}

// -- Catalog ---------------------------------------------------------------------------

const CATALOG_PAGE = 48;

async function loadCatalog(reset) {
  const grid = $("#catalog");
  const status = $("#catalog-status");
  if (reset) {
    state.catalogOffset = 0;
    grid.replaceChildren();
  }
  setStatus(status, "Loading…");
  try {
    const data = await api(`/api/images?offset=${state.catalogOffset}&limit=${CATALOG_PAGE}`);
    grid.append(...data.items.map((image) => renderCard(image, { deletable: true })));
    state.catalogOffset += data.items.length;
    state.catalogLoaded = true;
    $("#catalog-empty").hidden = data.total > 0;
    $("#catalog-more").hidden = state.catalogOffset >= data.total;
    setStatus(status, `${data.total} images`);
  } catch (err) {
    setStatus(status, err.message, true);
  }
}

// -- Boot ------------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => showView(tab.dataset.view));
  }
  $("#text-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const query = $("#text-query").value.trim();
    if (query) searchText(query);
  });
  $("#catalog-more").addEventListener("click", () => loadCatalog(false));
  setupDropzone();
  setupRegionSelection();
  setupAddForm();
  refreshCount();
});
