const state = {
  selectedDocIds: new Set(),
  documents: [],
  indexingDocIds: new Set(),
};

const elements = {
  fileInput: document.getElementById("pdf-file-input"),
  uploadBtn: document.getElementById("upload-btn"),
  uploadResult: document.getElementById("upload-result"),
  refreshDocsBtn: document.getElementById("refresh-docs-btn"),
  documentsBody: document.getElementById("documents-body"),
  metricTotalDocs: document.getElementById("metric-total-docs"),
  metricIndexedDocs: document.getElementById("metric-indexed-docs"),
  metricTotalChunks: document.getElementById("metric-total-chunks"),
  metricSelectedDocs: document.getElementById("metric-selected-docs"),
  selectedSummary: document.getElementById("selected-summary"),
  questionInput: document.getElementById("question-input"),
  debugCheckbox: document.getElementById("debug-checkbox"),
  askBtn: document.getElementById("ask-btn"),
  answerOutput: document.getElementById("answer-output"),
  citationsOutput: document.getElementById("citations-output"),
  debugOutput: document.getElementById("debug-output"),
  chunksOutput: document.getElementById("chunks-output"),
};

function toJsonOrNull(text) {
  if (!text) {
    return null;
  }
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  const payload = toJsonOrNull(text);

  if (!response.ok) {
    const detail = payload?.detail || text || `Request failed with status ${response.status}`;
    throw new Error(detail);
  }
  return payload;
}

function setStatus(message, isError = false) {
  elements.uploadResult.textContent = message;
  elements.uploadResult.classList.toggle("error", isError);
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function toStatusLabel(status) {
  const labels = {
    indexed: "Indexed",
    uploaded: "Uploaded",
    indexing: "Indexing",
    empty: "Empty",
    index_failed: "Index Failed",
  };
  return labels[status] || status || "Unknown";
}

function toStatusClass(status) {
  const safe = String(status || "unknown").replace(/[^a-zA-Z0-9_-]/g, "_");
  return `status-${safe}`;
}

function isSelectableDoc(doc) {
  return doc.status === "indexed" && Number(doc.chunk_count) > 0;
}

function updateMetrics() {
  const totalDocs = state.documents.length;
  const indexedDocs = state.documents.filter((doc) => isSelectableDoc(doc)).length;
  const totalChunks = state.documents.reduce(
    (sum, doc) => sum + Number(doc.chunk_count || 0),
    0,
  );
  const selectedDocs = state.selectedDocIds.size;

  elements.metricTotalDocs.textContent = String(totalDocs);
  elements.metricIndexedDocs.textContent = String(indexedDocs);
  elements.metricTotalChunks.textContent = String(totalChunks);
  elements.metricSelectedDocs.textContent = String(selectedDocs);
  elements.selectedSummary.textContent = `${selectedDocs} indexed docs selected`;
}

async function uploadPdf() {
  const file = elements.fileInput.files?.[0];
  if (!file) {
    setStatus("Please choose a PDF file before upload.", true);
    return;
  }

  const form = new FormData();
  form.append("file", file);

  elements.uploadBtn.disabled = true;
  try {
    const result = await requestJson("/documents/upload", {
      method: "POST",
      body: form,
    });
    setStatus(`Uploaded ${result.filename} (doc_id: ${result.doc_id})`);
    elements.fileInput.value = "";
    await refreshDocuments();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    elements.uploadBtn.disabled = false;
  }
}

function selectedDocIdsAsArray() {
  return [...state.selectedDocIds];
}

function normalizeAnswerText(rawAnswer) {
  let text = String(rawAnswer || "").replace(/\r\n/g, "\n");
  const lines = text.split("\n");
  const merged = [];

  for (const line of lines) {
    const trimmed = line.trim();
    if (/^\[[^\]]+\]$/.test(trimmed) && merged.length > 0) {
      const lastIndex = merged.length - 1;
      merged[lastIndex] = `${merged[lastIndex].replace(/\s+$/g, "")} ${trimmed}`;
      continue;
    }
    merged.push(line);
  }

  text = merged.join("\n");
  text = text.replace(/^\s*[-*]\s+/gm, "");
  text = text.replace(/\n{3,}/g, "\n\n");
  text = text.replace(/([^\n])\n(?!\n)([^\n])/g, "$1 $2");
  text = text.replace(/\s+([,.;:!?])/g, "$1");
  text = text.replace(/([^\s])(\[[^\]]+\])/g, "$1 $2");
  return text.trim();
}

function citationCanonicalKey(item) {
  return `${item.doc_id}:p${item.page}:${item.chunk_id}`;
}

function buildCitationLookup(citations) {
  const lookup = new Map();
  citations.forEach((item, index) => {
    const canonical = citationCanonicalKey(item);
    lookup.set(canonical, item);
    lookup.set(`doc_id:${canonical}`, item);
    lookup.set(String(index + 1), item);
  });
  return lookup;
}

function renderAnswer(answer, citations) {
  const text = normalizeAnswerText(answer);
  if (!text) {
    elements.answerOutput.innerHTML = "";
    return [];
  }

  const citationLookup = buildCitationLookup(citations || []);
  const usedCitations = [];
  const usedCitationMap = new Map();
  const pattern = /\[([^\]]+)\]/g;
  let lastIndex = 0;
  let html = "";

  for (const match of text.matchAll(pattern)) {
    const full = match[0];
    const rawLabel = String(match[1] || "").trim();
    const matchIndex = match.index || 0;

    html += escapeHtml(text.slice(lastIndex, matchIndex));
    const citationItem = citationLookup.get(rawLabel);
    if (!citationItem) {
      html += escapeHtml(full);
    } else {
      const citationKey = citationCanonicalKey(citationItem);
      let citation = usedCitationMap.get(citationKey);
      if (!citation) {
        citation = {
          number: usedCitations.length + 1,
          item: citationItem,
        };
        usedCitationMap.set(citationKey, citation);
        usedCitations.push(citation);
      }

      const tooltipText = `${citationCanonicalKey(citation.item)}\n${citation.item.preview || ""}`;
      const tooltipHtml = escapeHtml(tooltipText).replace(/\n/g, "<br/>");
      html += `
        <sup class="citation-anchor">
          <a class="citation-link" href="#citation-${citation.number}">[${citation.number}]</a>
          <span class="citation-tooltip">${tooltipHtml}</span>
        </sup>
      `;
    }
    lastIndex = matchIndex + full.length;
  }

  html += escapeHtml(text.slice(lastIndex));
  const paragraphs = html
    .split(/\n{2,}/)
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => `<p class="answer-paragraph">${part}</p>`)
    .join("");

  elements.answerOutput.innerHTML = paragraphs || `<p class="answer-paragraph">${html}</p>`;
  return usedCitations;
}

function renderDocuments() {
  if (!state.documents.length) {
    elements.documentsBody.innerHTML = `
      <tr>
        <td colspan="6">No uploaded documents yet.</td>
      </tr>
    `;
    return;
  }

  const rows = state.documents
    .map((doc) => {
      const canSelect = isSelectableDoc(doc);
      const checked = state.selectedDocIds.has(doc.doc_id) ? "checked" : "";
      const selectable = canSelect ? "" : "disabled";
      const updated = new Date(doc.updated_at || doc.uploaded_at).toLocaleString();
      const isBusy = state.indexingDocIds.has(doc.doc_id) || doc.status === "indexing";
      const hasChunks = Number(doc.chunk_count || 0) > 0;

      let actionButtons = `
        <button class="index-btn secondary" data-doc-id="${doc.doc_id}" ${isBusy ? "disabled" : ""}>
          ${isBusy ? "Indexing..." : "Index"}
        </button>
      `;

      if (doc.status === "indexed" && hasChunks) {
        actionButtons = `
          <button class="index-btn secondary" data-doc-id="${doc.doc_id}" disabled>Indexed</button>
          <button class="reindex-btn ghost" data-doc-id="${doc.doc_id}">Re-index</button>
        `;
      }

      return `
        <tr>
          <td>
            <input
              class="doc-selector"
              type="checkbox"
              data-doc-id="${doc.doc_id}"
              ${checked}
              ${selectable}
            />
          </td>
          <td class="filename-cell" title="${escapeHtml(doc.doc_id)}">
            <div class="filename">${escapeHtml(doc.filename)}</div>
            <div class="doc-id">${escapeHtml(doc.doc_id)}</div>
          </td>
          <td>
            <span class="status-badge ${toStatusClass(doc.status)}">${toStatusLabel(doc.status)}</span>
          </td>
          <td>${doc.chunk_count}</td>
          <td>${escapeHtml(updated)}</td>
          <td class="actions">
            ${actionButtons}
            <button
              class="chunks-btn ghost"
              data-doc-id="${doc.doc_id}"
              ${hasChunks ? "" : "disabled"}
            >
              View chunks
            </button>
          </td>
        </tr>
      `;
    })
    .join("");

  elements.documentsBody.innerHTML = rows;

  document.querySelectorAll(".doc-selector").forEach((checkbox) => {
    checkbox.addEventListener("change", (event) => {
      const docId = event.target.dataset.docId;
      if (!docId) {
        return;
      }
      const doc = state.documents.find((item) => item.doc_id === docId);
      if (doc && !isSelectableDoc(doc)) {
        event.target.checked = false;
        state.selectedDocIds.delete(docId);
        updateMetrics();
        return;
      }
      if (event.target.checked) {
        state.selectedDocIds.add(docId);
      } else {
        state.selectedDocIds.delete(docId);
      }
      updateMetrics();
    });
  });

  document.querySelectorAll(".index-btn").forEach((button) => {
    button.addEventListener("click", async (event) => {
      const docId = event.target.dataset.docId;
      if (!docId) {
        return;
      }
      await indexDocument(docId, event.target, false);
    });
  });

  document.querySelectorAll(".reindex-btn").forEach((button) => {
    button.addEventListener("click", async (event) => {
      const docId = event.target.dataset.docId;
      if (!docId) {
        return;
      }
      await indexDocument(docId, event.target, true);
    });
  });

  document.querySelectorAll(".chunks-btn").forEach((button) => {
    button.addEventListener("click", async (event) => {
      const docId = event.target.dataset.docId;
      if (!docId) {
        return;
      }
      await viewChunks(docId, event.target);
    });
  });
}

async function refreshDocuments() {
  const result = await requestJson("/documents");
  state.documents = result.documents || [];

  const available = new Set(state.documents.map((doc) => doc.doc_id));
  const selectable = new Set(
    state.documents.filter((doc) => isSelectableDoc(doc)).map((doc) => doc.doc_id),
  );
  state.selectedDocIds = new Set(
    [...state.selectedDocIds].filter((docId) => available.has(docId) && selectable.has(docId)),
  );

  updateMetrics();
  renderDocuments();
}

async function indexDocument(docId, button, force = false) {
  button.disabled = true;
  state.indexingDocIds.add(docId);
  setStatus(`Indexing ${docId}...`);
  try {
    const url = `/documents/${docId}/index${force ? "?force=true" : ""}`;
    const result = await requestJson(url, {
      method: "POST",
    });
    const message =
      result.message ||
      `Indexed ${docId}: total=${result.total_chunks}, upserted=${result.upserted_chunks}, skipped=${result.skipped_chunks}`;
    setStatus(message);
    await refreshDocuments();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.indexingDocIds.delete(docId);
    button.disabled = false;
  }
}

async function viewChunks(docId, button) {
  button.disabled = true;
  try {
    const result = await requestJson(`/documents/${docId}/chunks`);
    const lines = result.chunks.map((chunk, index) => {
      return [
        `#${index + 1} [${chunk.chunk_id}] page=${chunk.page} range=${chunk.char_start}-${chunk.char_end}`,
        chunk.text,
      ].join("\n");
    });
    elements.chunksOutput.textContent = lines.join("\n\n");
  } catch (error) {
    elements.chunksOutput.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

function renderCitations(citations) {
  if (!citations?.length) {
    elements.citationsOutput.innerHTML = "<li>No citations.</li>";
    return;
  }

  const items = citations
    .map((citation) => {
      const citationNumber = citation.number;
      const item = citation.item;
      const source = citationCanonicalKey(item);
      const score = typeof item.score === "number" ? ` (score=${item.score.toFixed(4)})` : "";
      return `
        <li id="citation-${citationNumber}" class="citation-item">
          <div class="citation-head">
            <span class="citation-number">[${citationNumber}]</span>
            <code>${escapeHtml(source)}</code>${score}
          </div>
          <p class="citation-preview">${escapeHtml(item.preview)}</p>
        </li>
      `;
    })
    .join("");
  elements.citationsOutput.innerHTML = items;
}

async function askQuestion() {
  const question = elements.questionInput.value.trim();
  if (!question) {
    elements.answerOutput.textContent = "Please input a question.";
    return;
  }

  elements.askBtn.disabled = true;
  elements.answerOutput.textContent = "Waiting for answer...";
  elements.debugOutput.textContent = "";

  const payload = {
    question,
    doc_ids: selectedDocIdsAsArray().length ? selectedDocIdsAsArray() : null,
    return_debug: elements.debugCheckbox.checked,
  };

  try {
    const result = await requestJson("/qa", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });
    const citations = result.citations || [];
    const usedCitations = renderAnswer(result.answer || "", citations);
    renderCitations(usedCitations);
    elements.debugOutput.textContent = result.debug
      ? JSON.stringify(result.debug, null, 2)
      : "No debug payload.";
  } catch (error) {
    elements.answerOutput.textContent = error.message;
    elements.citationsOutput.innerHTML = "";
    elements.debugOutput.textContent = "";
  } finally {
    elements.askBtn.disabled = false;
  }
}

function bindEvents() {
  elements.uploadBtn.addEventListener("click", uploadPdf);
  elements.refreshDocsBtn.addEventListener("click", async () => {
    try {
      await refreshDocuments();
      setStatus("Document list refreshed.");
    } catch (error) {
      setStatus(error.message, true);
    }
  });
  elements.askBtn.addEventListener("click", askQuestion);
}

async function bootstrap() {
  bindEvents();
  try {
    await refreshDocuments();
    setStatus("Workspace is ready.");
  } catch (error) {
    setStatus(error.message, true);
  }
}

bootstrap();
