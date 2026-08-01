/* ---------------------------------------------------------------------------
   RAG Library client. No framework, no build step — just the DOM.
--------------------------------------------------------------------------- */

const $ = (id) => document.getElementById(id);

const state = {
  docs: [],
  status: null,
  query: "",
  results: [],
  terms: [],
  scopeDocId: null,     // when set, search is restricted to this document
  openDoc: null,        // { doc, text, chunks }
  readerMode: "text",
  view: "welcome",      // welcome | search | reader
  pollTimer: null,
  searchToken: 0,
};

/* ------------------------------- helpers -------------------------------- */

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const isJson = (response.headers.get("content-type") || "").includes("json");
  const payload = isJson ? await response.json() : await response.text();
  if (!response.ok) {
    const detail =
      (payload && payload.detail) || (typeof payload === "string" ? payload : "");
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return payload;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const exp = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const value = bytes / 1024 ** exp;
  return `${value >= 10 || exp === 0 ? Math.round(value) : value.toFixed(1)} ${units[exp]}`;
}

function toast(message, kind = "") {
  const element = document.createElement("div");
  element.className = `toast ${kind}`;
  element.textContent = message;
  $("toasts").appendChild(element);
  setTimeout(() => {
    element.style.opacity = "0";
    element.style.transition = "opacity .3s";
    setTimeout(() => element.remove(), 320);
  }, kind === "error" ? 6000 : 3200);
}

function debounce(fn, wait) {
  let handle;
  return (...args) => {
    clearTimeout(handle);
    handle = setTimeout(() => fn(...args), wait);
  };
}

function showView(view) {
  state.view = view;
  $("pane-welcome").hidden = view !== "welcome";
  $("pane-search").hidden = view !== "search";
  $("pane-reader").hidden = view !== "reader";
  $("content").scrollTop = 0;
}

/* -------------------------------- status -------------------------------- */

async function refreshStatus() {
  try {
    state.status = await api("/api/status");
  } catch {
    $("status-chip").textContent = "offline";
    return;
  }
  const { stats, embedding, answering } = state.status;
  $("status-chip").textContent =
    `${stats.documents} doc${stats.documents === 1 ? "" : "s"} · ${stats.chunks} chunks`;
  $("status-chip").title =
    `Embeddings: ${embedding.signature}\n` +
    `Answering: ${answering.available ? answering.model : "disabled (no ANTHROPIC_API_KEY)"}`;

  const askToggle = $("ask-toggle");
  askToggle.disabled = !answering.available;
  askToggle.parentElement.title = answering.available
    ? `Synthesize an answer with ${answering.model}`
    : "Set ANTHROPIC_API_KEY to enable answer synthesis";

  const hint = $("embedding-hint");
  if (embedding.stale) {
    hint.className = "hint warn";
    hint.textContent =
      `Embeddings on disk came from "${embedding.stored_signature}" but the app ` +
      `now uses "${embedding.signature}". Rebuild the index so semantic search works.`;
  } else {
    hint.className = "hint";
    hint.textContent = `Embeddings: ${embedding.signature} · ${embedding.dim}d`;
  }

  $("drop-veil-types").textContent =
    state.status.supported_extensions.map((e) => "." + e).join("  ");
  renderWelcomeCards();
}

function renderWelcomeCards() {
  if (!state.status) return;
  const { limits, supported_extensions: exts, answering } = state.status;
  const cards = [
    ["Supported files", exts.map((e) => "." + e).join(", ")],
    ["Chunking", `${limits.chunk_size} characters with ${limits.chunk_overlap} overlap`],
    ["Retrieval", "BM25 keyword search fused with vector similarity"],
    [
      "Answers",
      answering.available
        ? `Enabled — ${answering.model} cites the passages it used`
        : "Set ANTHROPIC_API_KEY to have Claude answer from your documents",
    ],
  ];
  $("welcome-grid").innerHTML = cards
    .map(
      ([title, body]) =>
        `<div class="welcome-card"><h3>${escapeHtml(title)}</h3><p>${escapeHtml(body)}</p></div>`
    )
    .join("");
}

/* ------------------------------- library -------------------------------- */

async function refreshDocs() {
  const filter = $("library-filter").value.trim();
  const payload = await api(`/api/documents?q=${encodeURIComponent(filter)}`);
  state.docs = payload.documents;
  renderDocs();
  schedulePoll();
}

function renderDocs() {
  const list = $("doc-list");
  if (!state.docs.length) {
    list.innerHTML =
      `<li class="empty" style="padding:28px 12px;font-size:13px">` +
      `${$("library-filter").value.trim() ? "No documents match that filter." : "Nothing here yet."}</li>`;
    return;
  }

  list.innerHTML = state.docs
    .map((doc) => {
      const active =
        (state.openDoc && state.openDoc.doc.id === doc.id) || state.scopeDocId === doc.id;
      let indicator = "";
      if (doc.status === "processing") indicator = `<span class="spinner"></span>`;
      else if (doc.status === "failed")
        indicator = `<span class="dot-failed" title="${escapeHtml(doc.error || "failed")}">!</span>`;

      // Titles come from document metadata and are not unique — several decks
      // can legitimately be called "Roadmap". Show the filename alongside
      // whenever it carries information the title does not.
      const stem = doc.filename.replace(/\.[^.]+$/, "");
      const ready =
        stem === doc.title
          ? `${doc.n_chunks} chunks · ${formatBytes(doc.size_bytes)}`
          : `${escapeHtml(doc.filename)} · ${doc.n_chunks} chunks`;

      const sub =
        doc.status === "ready"
          ? ready
          : doc.status === "failed"
            ? escapeHtml(doc.error || "failed")
            : "indexing…";

      return `
        <li class="doc ${active ? "active" : ""}" data-id="${doc.id}">
          <span class="doc-ext">${escapeHtml(doc.ext || "?")}</span>
          <span class="doc-main">
            <span class="doc-title">${escapeHtml(doc.title || doc.filename)}</span>
            <span class="doc-sub">${sub}</span>
          </span>
          <span class="doc-state">${indicator}</span>
        </li>`;
    })
    .join("");

  list.querySelectorAll(".doc").forEach((element) => {
    element.addEventListener("click", () => openDocument(element.dataset.id));
  });
}

function schedulePoll() {
  const busy = state.docs.some((doc) => doc.status === "processing");
  clearTimeout(state.pollTimer);
  if (!busy) return;
  state.pollTimer = setTimeout(async () => {
    await refreshDocs();
    await refreshStatus();
  }, 1200);
}

/* ------------------------------- uploads -------------------------------- */

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;

  const uploads = $("uploads");
  uploads.hidden = false;
  const row = document.createElement("div");
  row.className = "upload-row";
  row.innerHTML = `<span class="spinner"></span><span>Uploading ${files.length} file${files.length === 1 ? "" : "s"}…</span>`;
  uploads.appendChild(row);

  const form = new FormData();
  files.forEach((file) => form.append("files", file, file.name));

  try {
    const response = await fetch("/api/documents", { method: "POST", body: form });
    const payload = await response.json();
    (payload.errors || []).forEach((error) =>
      toast(`${error.filename}: ${error.error}`, "error")
    );
    if (payload.added && payload.added.length) {
      toast(
        `Indexing ${payload.added.length} file${payload.added.length === 1 ? "" : "s"}…`,
        "ok"
      );
    }
  } catch (error) {
    toast(`Upload failed: ${error.message}`, "error");
  } finally {
    row.remove();
    if (!uploads.children.length) uploads.hidden = true;
    await refreshDocs();
    await refreshStatus();
  }
}

/* -------------------------------- search -------------------------------- */

const runSearch = debounce(() => search(), 260);

async function search() {
  const query = $("search-input").value.trim();
  state.query = query;

  if (!query) {
    showView(state.openDoc ? "reader" : "welcome");
    return;
  }

  const token = ++state.searchToken;
  const wantAnswer = $("ask-toggle").checked && !$("ask-toggle").disabled;
  const body = {
    query,
    top_k: wantAnswer ? 8 : 20,
    document_ids: state.scopeDocId ? [state.scopeDocId] : [],
  };
  if (!wantAnswer) body.group_by_document = $("group-toggle").checked;

  showView("search");
  $("results-title").textContent = "Searching…";
  $("results-meta").textContent = "";
  $("answer-card").hidden = !wantAnswer;
  if (wantAnswer) {
    $("answer-card").innerHTML =
      `<div class="answer-loading"><span class="spinner"></span>` +
      `Reading the top passages…</div>`;
  }

  try {
    const payload = await api(wantAnswer ? "/api/ask" : "/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (token !== state.searchToken) return; // a newer query already landed

    state.results = payload.results || [];
    state.terms = payload.terms || [];
    renderResults();
    if (wantAnswer) renderAnswer(payload);
  } catch (error) {
    if (token !== state.searchToken) return;
    $("results-title").textContent = "Search failed";
    $("results").innerHTML = `<div class="empty"><strong>${escapeHtml(error.message)}</strong></div>`;
  }
}

function locationLabel(result) {
  const parts = [];
  if (result.section) parts.push(result.section);
  if (result.page) parts.push(`p. ${result.page}`);
  if (!parts.length) parts.push(`chunk ${result.ordinal + 1}`);
  return parts.join(" · ");
}

function renderResults() {
  const scoped = state.scopeDocId
    ? state.docs.find((doc) => doc.id === state.scopeDocId)
    : null;

  $("results-title").textContent = state.results.length
    ? `${state.results.length} passage${state.results.length === 1 ? "" : "s"}`
    : "No matches";
  $("results-meta").textContent = [
    `for “${state.query}”`,
    scoped ? `in ${scoped.title || scoped.filename}` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  if (!state.results.length) {
    $("results").innerHTML =
      `<div class="empty"><strong>Nothing matched.</strong>` +
      `Try fewer words, or check that the document finished indexing.</div>`;
    return;
  }

  $("results").innerHTML = state.results
    .map(
      (result, i) => `
      <article class="result" data-index="${i}" id="result-${i + 1}">
        <div class="result-head">
          <span class="result-title">${escapeHtml(result.document_title || result.filename)}</span>
          <span class="result-loc">${escapeHtml(locationLabel(result))}</span>
          <span class="badges">
            ${result.matched_by
              .map((source) => `<span class="badge ${source}">${source}</span>`)
              .join("")}
          </span>
        </div>
        <div class="result-snippet">${result.snippet_html}</div>
      </article>`
    )
    .join("");

  $("results").querySelectorAll(".result").forEach((element) => {
    element.addEventListener("click", () => {
      const result = state.results[Number(element.dataset.index)];
      openDocument(result.document_id, result);
    });
  });
}

function renderAnswer(payload) {
  const card = $("answer-card");
  card.hidden = false;

  if (!payload.answer) {
    card.innerHTML =
      `<h3>Answer</h3><div class="answer-body">${escapeHtml(payload.answer_error || "No answer.")}</div>`;
    return;
  }

  // Turn [1] / [2] citations into buttons that jump to the cited passage.
  const withCitations = escapeHtml(payload.answer.answer).replace(
    /\[(\d+)\]/g,
    (match, number) => {
      const index = Number(number) - 1;
      if (index < 0 || index >= state.results.length) return match;
      return `<span class="cite" data-index="${index}">[${number}]</span>`;
    }
  );

  card.innerHTML =
    `<h3>Answer</h3><div class="answer-body">${withCitations}</div>` +
    `<div class="answer-foot">${escapeHtml(payload.answer.model || "")}` +
    ` · grounded in ${state.results.length} retrieved passage${state.results.length === 1 ? "" : "s"}` +
    ` · click a citation to read the source</div>`;

  card.querySelectorAll(".cite").forEach((element) => {
    element.addEventListener("click", () => {
      const result = state.results[Number(element.dataset.index)];
      if (result) openDocument(result.document_id, result);
    });
  });
}

/* -------------------------------- reader -------------------------------- */

async function openDocument(docId, hit = null) {
  const doc = await api(`/api/documents/${docId}`);
  let text = "";
  try {
    text = (await api(`/api/documents/${docId}/text`)).text;
  } catch {
    text = "";
  }

  state.openDoc = { doc, text };
  state.readerMode = "text";
  showView("reader");
  renderDocs();

  $("reader-title").textContent = doc.title || doc.filename;
  const bits = [
    doc.filename,
    formatBytes(doc.size_bytes),
    `${doc.n_chunks} chunks`,
    doc.status !== "ready" ? doc.status : null,
  ].filter(Boolean);
  $("reader-sub").textContent = bits.join(" · ");
  $("reader-download").href = `/api/documents/${docId}/raw?download=true`;
  $("reader-download").setAttribute("download", doc.filename);

  const frame = $("reader-frame");
  frame.hidden = true;
  frame.removeAttribute("src");
  const originalButton = $("reader-modes").querySelector('[data-mode="original"]');
  originalButton.disabled = !doc.inline_viewable || !doc.has_original;
  originalButton.title = originalButton.disabled
    ? "This format has no in-browser preview — use Download"
    : "Show the original file";
  setReaderMode("text");

  // Other passages from this document that matched the current search.
  const siblings = state.results.filter((result) => result.document_id === docId);
  const hits = $("reader-hits");
  if (siblings.length > 1) {
    hits.hidden = false;
    hits.innerHTML =
      `<span class="label">Matches here</span>` +
      siblings
        .map(
          (result, i) =>
            `<button class="hit-pill" data-chunk="${result.chunk_id}">` +
            `${i + 1}. ${escapeHtml(locationLabel(result))}</button>`
        )
        .join("");
    hits.querySelectorAll(".hit-pill").forEach((element) => {
      element.addEventListener("click", () => {
        hits.querySelectorAll(".hit-pill").forEach((p) => p.classList.remove("active"));
        element.classList.add("active");
        focusChunk(Number(element.dataset.chunk));
      });
    });
  } else {
    hits.hidden = true;
    hits.innerHTML = "";
  }

  const highlightRanges = siblings.length
    ? siblings.map((r) => ({ start: r.start_char, end: r.end_char, id: r.chunk_id }))
    : hit
      ? [{ start: hit.start_char, end: hit.end_char, id: hit.chunk_id }]
      : [];

  renderReaderText(text, highlightRanges, state.terms);

  if (hit) {
    requestAnimationFrame(() => focusChunk(hit.chunk_id));
  } else if (!text) {
    $("reader-text").innerHTML =
      `<div class="empty"><strong>No extracted text.</strong>` +
      (doc.status === "failed"
        ? escapeHtml(doc.error || "Extraction failed.")
        : "This document is still being indexed.") +
      `</div>`;
  }
}

function renderReaderText(text, ranges, terms) {
  const container = $("reader-text");
  if (!text) {
    container.innerHTML = "";
    return;
  }

  const termPattern = terms.length
    ? new RegExp(
        "(" +
          terms
            .slice()
            .sort((a, b) => b.length - a.length)
            .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
            .join("|") +
          ")",
        "gi"
      )
    : null;

  const markUp = (value) =>
    termPattern ? escapeHtml(value).replace(termPattern, "<mark>$1</mark>") : escapeHtml(value);

  const sorted = ranges.slice().sort((a, b) => a.start - b.start);
  const paragraphs = [];
  let cursor = 0;

  for (const raw of text.split("\n\n")) {
    const start = cursor;
    const end = cursor + raw.length;
    cursor = end + 2; // the separator we split on

    if (!raw.trim()) continue;

    // Slice this paragraph around any highlighted ranges that overlap it.
    const overlaps = sorted.filter((r) => r.end > start && r.start < end);
    let html;
    if (!overlaps.length) {
      html = markUp(raw);
    } else {
      let pieces = "";
      let at = start;
      for (const range of overlaps) {
        const from = Math.max(range.start, start);
        const to = Math.min(range.end, end);
        if (from > at) pieces += markUp(text.slice(at, from));
        if (to > from) {
          pieces +=
            `<span class="chunk-hit" data-chunk="${range.id}">` +
            markUp(text.slice(from, to)) +
            `</span>`;
        }
        at = Math.max(at, to);
      }
      if (at < end) pieces += markUp(text.slice(at, end));
      html = pieces;
    }

    const isHeading =
      /^#{1,6}\s/.test(raw) ||
      (raw.length < 90 && !/[.!?]$/.test(raw.trim()) && /^[A-Z0-9]/.test(raw.trim()));

    // Drop Markdown heading markers from the rendered output only — the offsets
    // above were already resolved against the untouched text.
    html = html.replace(/^((?:<span[^>]*>)?)#{1,6}[ \t]*/, "$1");

    paragraphs.push(`<p class="${isHeading ? "heading" : ""}">${html}</p>`);
  }

  container.innerHTML = paragraphs.join("");
}

function focusChunk(chunkId) {
  const target = $("reader-text").querySelector(`.chunk-hit[data-chunk="${chunkId}"]`);
  if (!target) return;
  target.scrollIntoView({ behavior: "smooth", block: "center" });
  target.classList.remove("focus");
  void target.offsetWidth; // restart the animation
  target.classList.add("focus");
}

function setReaderMode(mode) {
  state.readerMode = mode;
  $("reader-modes")
    .querySelectorAll("button")
    .forEach((button) => button.classList.toggle("active", button.dataset.mode === mode));

  const frame = $("reader-frame");
  const article = $("reader-text");
  if (mode === "original" && state.openDoc) {
    if (!frame.src) {
      const { id, filename } = state.openDoc.doc;
      frame.src = `/api/documents/${id}/raw/${encodeURIComponent(filename)}`;
    }
    frame.hidden = false;
    article.hidden = true;
  } else {
    frame.hidden = true;
    article.hidden = false;
  }
}

/* ------------------------------- scoping -------------------------------- */

function setScope(docId) {
  state.scopeDocId = docId;
  const scope = $("search-scope");
  if (!docId) {
    scope.hidden = true;
  } else {
    const doc = state.docs.find((d) => d.id === docId);
    scope.hidden = false;
    $("search-scope-label").textContent = `in ${doc ? doc.title || doc.filename : "document"}`;
  }
  renderDocs();
  if (state.query) search();
}

/* -------------------------------- events -------------------------------- */

function wireEvents() {
  $("search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    search();
  });
  $("search-input").addEventListener("input", runSearch);
  $("ask-toggle").addEventListener("change", () => state.query && search());
  $("group-toggle").addEventListener("change", () => state.query && search());
  $("search-scope-clear").addEventListener("click", () => setScope(null));

  $("upload-btn").addEventListener("click", () => $("file-input").click());
  $("welcome-upload").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", (event) => {
    uploadFiles(event.target.files);
    event.target.value = "";
  });

  $("library-filter").addEventListener("input", debounce(refreshDocs, 200));

  $("reindex-btn").addEventListener("click", async () => {
    if (!confirm("Re-extract and re-embed every document? This can take a while.")) return;
    const payload = await api("/api/reindex", { method: "POST" });
    toast(`Rebuilding ${payload.reindexing} document(s)…`, "ok");
    refreshDocs();
  });

  $("reader-back").addEventListener("click", () => {
    state.openDoc = null;
    renderDocs();
    showView(state.query ? "search" : "welcome");
  });

  $("reader-modes").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (button && !button.disabled) setReaderMode(button.dataset.mode);
  });

  $("reader-scope").addEventListener("click", () => {
    if (!state.openDoc) return;
    setScope(state.openDoc.doc.id);
    $("search-input").focus();
  });

  $("reader-reindex").addEventListener("click", async () => {
    if (!state.openDoc) return;
    await api(`/api/documents/${state.openDoc.doc.id}/reindex`, { method: "POST" });
    toast("Reindexing…", "ok");
    refreshDocs();
  });

  $("reader-delete").addEventListener("click", async () => {
    if (!state.openDoc) return;
    const doc = state.openDoc.doc;
    if (!confirm(`Remove “${doc.title || doc.filename}” from the library?`)) return;
    await api(`/api/documents/${doc.id}`, { method: "DELETE" });
    if (state.scopeDocId === doc.id) setScope(null);
    state.openDoc = null;
    toast("Removed.", "ok");
    showView(state.query ? "search" : "welcome");
    await refreshDocs();
    await refreshStatus();
  });

  $("theme-btn").addEventListener("click", () => {
    const current =
      document.documentElement.dataset.theme ||
      (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("rag-theme", next);
  });

  // Drag and drop anywhere on the page.
  let dragDepth = 0;
  window.addEventListener("dragenter", (event) => {
    if (!event.dataTransfer || !Array.from(event.dataTransfer.types).includes("Files")) return;
    dragDepth += 1;
    $("drop-veil").hidden = false;
  });
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) $("drop-veil").hidden = true;
  });
  window.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    $("drop-veil").hidden = true;
    if (event.dataTransfer && event.dataTransfer.files.length) {
      uploadFiles(event.dataTransfer.files);
    }
  });

  document.addEventListener("keydown", (event) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName);
    if (event.key === "/" && !typing) {
      event.preventDefault();
      $("search-input").focus();
      $("search-input").select();
    } else if (event.key === "Escape") {
      if (document.activeElement === $("search-input") && $("search-input").value) {
        $("search-input").value = "";
        search();
      } else if (state.view === "reader") {
        $("reader-back").click();
      }
    }
  });
}

/* --------------------------------- boot --------------------------------- */

(async function start() {
  const saved = localStorage.getItem("rag-theme");
  if (saved) document.documentElement.dataset.theme = saved;

  wireEvents();
  await refreshStatus();
  await refreshDocs();
  showView("welcome");
})();
