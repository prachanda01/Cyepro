/* Hyundai AI Automotive Consultant Frontend */

const TOKEN_KEY = "hyundai_rag_token";

const state = {
  token: localStorage.getItem(TOKEN_KEY) || "",
  user: null,
  activeView: "chat",
  conversations: [],
  activeConversationId: null,
  messages: [],
  documents: [],
  selectedModels: new Set(), // empty = all
  settings: null,
  selectedFile: null,
  pollTimer: null,
  activePdfUrl: null,
};

const QUICK_PROMPTS = [
  {
    tag: "Feature Breakdown",
    title: "Hyundai Alcazar Complete Feature List",
    prompt:
      "Give me a structured feature list for the Hyundai Alcazar covering engine & transmission, safety & ADAS, exterior, interior comfort, and technology.",
  },
  {
    tag: "SUV Comparison",
    title: "Compare Hyundai Alcazar vs Creta",
    prompt:
      "Compare the Hyundai Alcazar and Hyundai Creta across engine specifications, safety, comfort, technology, seating & dimensions, and performance in a comparison table.",
  },
  {
    tag: "Variant Matrix",
    title: "Compare Across Alcazar Variants",
    prompt:
      "Compare across the Hyundai Alcazar variants (Executive, Prestige, Corporate, Platinum, Signature, Signature Knight, Lounge Edition) and explain which trim suits different buyer priorities.",
  },
  {
    tag: "Buyer Recommendation",
    title: "Choose Between Hyundai i20 & Aura",
    prompt:
      "I am deciding between the Hyundai i20 and Hyundai Aura for daily city commuting with occasional family highway trips. Compare their specs, safety, comfort, and technology, and recommend the best fit.",
  },
];

// DOM helpers
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderMarkdown(mdText) {
  const raw = mdText || "";
  let html = "";
  if (window.marked) {
    window.marked.setOptions({ breaks: true, gfm: true });
    html = window.marked.parse(raw);
  } else {
    html = `<p>${escapeHtml(raw).replace(/\n\n/g, "</p><p>").replace(/\n/g, "<br/>")}</p>`;
  }
  const clean = window.DOMPurify ? window.DOMPurify.sanitize(html) : html;
  const tmp = document.createElement("div");
  tmp.innerHTML = clean;
  // Wrap tables for responsive horizontal scrolling
  tmp.querySelectorAll("table").forEach((tbl) => {
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    tbl.parentNode.insertBefore(wrap, tbl);
    wrap.appendChild(tbl);
  });
  return tmp.innerHTML;
}

async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.token) {
    headers.set("Authorization", `Bearer ${state.token}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { ...options, headers });
  if (resp.status === 401 && !path.startsWith("/api/auth/login") && !path.startsWith("/api/auth/register")) {
    logout(true);
    throw new Error("Session expired. Please sign in again.");
  }
  if (resp.status === 204) return null;
  const contentType = resp.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Request failed.");
    }
    return data;
  }
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}`);
  }
  return resp;
}

// AUTH
function showAuthError(msg) {
  const el = $("#auth-error");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

function switchAuthTab(tab) {
  showAuthError("");
  $$(".auth-tab").forEach((b) => b.classList.toggle("active", b.dataset.authTab === tab));
  $("#login-form").classList.toggle("hidden", tab !== "login");
  $("#register-form").classList.toggle("hidden", tab !== "register");
}

function enterApp(authData) {
  state.token = authData.access_token;
  state.user = authData.user;
  localStorage.setItem(TOKEN_KEY, state.token);
  $("#auth-screen").classList.add("hidden");
  $("#app-screen").classList.remove("hidden");
  renderUserProfile();
  bootstrapWorkspace();
}

function logout(expired = false) {
  state.token = "";
  state.user = null;
  state.conversations = [];
  state.messages = [];
  state.activeConversationId = null;
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
  localStorage.removeItem(TOKEN_KEY);
  $("#app-screen").classList.add("hidden");
  $("#auth-screen").classList.remove("hidden");
  if (expired) {
    showAuthError("Your session expired. Please sign in again.");
  }
}

function renderUserProfile() {
  if (!state.user) return;
  $("#user-name").textContent = state.user.full_name;
  $("#user-email").textContent = state.user.email;
  $("#user-avatar").textContent = (state.user.full_name || "H").trim()[0].toUpperCase();
}

async function bootstrapWorkspace() {
  await Promise.all([loadDocuments(), loadConversations(), loadSettingsStatus()]);
  renderChatMessages();
}

// NAVIGATION
function switchView(view) {
  state.activeView = view;
  $$(".nav-item").forEach((n) => n.classList.toggle("active", n.dataset.view === view));
  $("#chat-view").classList.toggle("hidden", view !== "chat");
  $("#documents-view").classList.toggle("hidden", view !== "documents");

  if (view === "chat") {
    $("#view-title").textContent = "AI Automotive Consultant";
    $("#view-subtitle").textContent = "Grounded strictly in your indexed Hyundai PDF brochures";
  } else {
    $("#view-title").textContent = "Brochure Library & RAG Index";
    $("#view-subtitle").textContent = "Upload, inspect, and manage Hyundai PDF brochures";
  }
  closeMobileSidebar();
}

function openMobileSidebar() {
  $("#sidebar").classList.add("open");
  $("#sidebar-backdrop").classList.remove("hidden");
}

function closeMobileSidebar() {
  $("#sidebar").classList.remove("open");
  $("#sidebar-backdrop").classList.add("hidden");
}

// SETTINGS
async function loadSettingsStatus() {
  try {
    const data = await apiFetch("/api/settings");
    state.settings = data;
    const dot = $("#gemini-dot");
    const lbl = $("#gemini-status-label");
    if (data.gemini_configured) {
      dot.className = "status-dot ok";
      lbl.textContent = `Gemini Ready (${data.chat_model})`;
    } else {
      dot.className = "status-dot warn";
      lbl.textContent = "Add Gemini API Key (Fallback Mode)";
    }
  } catch (err) {
    console.error("Failed loading settings:", err);
  }
}

function openSettingsModal() {
  const box = $("#settings-status-box");
  const s = state.settings;
  if (s) {
    box.innerHTML = `
      <div><strong>Gemini LLM Status:</strong> ${s.gemini_configured ? `Configured (${escapeHtml(s.gemini_source)})` : "Not configured (using Grounded Retrieval Fallback)"}</div>
      <div><strong>Active Chat Model:</strong> ${escapeHtml(s.chat_model)}</div>
      <div><strong>Indexed Brochures:</strong> ${s.indexed_documents} / ${s.total_documents} (${s.total_chunks} chunks)</div>
    `;
    $("#gemini-model-select").value = s.chat_model || "gemini-3.5-flash";
  }
  $("#settings-feedback").classList.add("hidden");
  $("#settings-modal").classList.remove("hidden");
}

// DOCUMENTS
async function loadDocuments() {
  try {
    const docs = await apiFetch("/api/documents");
    state.documents = docs;
    renderDocuments();
    renderModelFilterChips();
    managePolling();
  } catch (err) {
    console.error("Failed loading documents:", err);
  }
}

function managePolling() {
  const pending = state.documents.some((d) => d.status === "queued" || d.status === "processing");
  if (pending && !state.pollTimer) {
    state.pollTimer = setInterval(async () => {
      await loadDocuments();
      await loadSettingsStatus();
    }, 2200);
  } else if (!pending && state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function formatBytes(bytes) {
  if (!bytes) return "0 KB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(2)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function renderDocuments() {
  const docs = state.documents;
  const indexed = docs.filter((d) => d.status === "indexed");
  const totalChunks = indexed.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
  const models = Array.from(new Set(indexed.map((d) => d.vehicle_model))).sort();

  $("#nav-doc-count").textContent = docs.length;
  $("#kpi-total-docs").textContent = docs.length;
  $("#kpi-indexed-docs").textContent = indexed.length;
  $("#kpi-total-chunks").textContent = totalChunks;
  $("#kpi-models").textContent = models.length ? models.join(", ") : "None yet";

  const tbody = $("#documents-tbody");
  if (!docs.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" style="text-align:center; padding: 28px; color: #64748b;">
          No brochures uploaded yet. Upload a Hyundai PDF above or click <strong>Load Official Sample Brochures</strong>.
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = docs
    .map((d) => {
      const badgeClass = `badge-${d.status}`;
      const statusTitle = d.error_message ? ` title="${escapeHtml(d.error_message)}"` : "";
      const providerNote = d.status === "indexed" ? `<div style="font-size:0.72rem;color:#64748b;margin-top:2px;">${escapeHtml(d.embedding_provider)}</div>` : "";
      return `
        <tr>
          <td>
            <strong>${escapeHtml(d.original_filename)}</strong>
            <div style="font-size:0.76rem;color:#64748b;">${formatBytes(d.file_size)}${d.is_sample ? " · Official Sample" : ""}</div>
          </td>
          <td><span class="model-pill">${escapeHtml(d.vehicle_model)}</span></td>
          <td>${escapeHtml(formatDate(d.created_at))}</td>
          <td>${d.page_count || "—"} pages · ${d.chunk_count || 0} chunks</td>
          <td>
            <span class="badge ${badgeClass}"${statusTitle}>${escapeHtml(d.status)}</span>
            ${providerNote}
          </td>
          <td class="text-right">
            <div class="row-actions">
              <button type="button" class="btn btn-outline btn-xs" data-doc-view="${d.id}">View PDF</button>
              <button type="button" class="btn btn-ghost btn-xs" data-doc-reindex="${d.id}">Re-index</button>
              <button type="button" class="btn btn-danger-soft btn-xs" data-doc-del="${d.id}">Delete</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

function renderModelFilterChips() {
  const indexedModels = Array.from(
    new Set(state.documents.filter((d) => d.status === "indexed").map((d) => d.vehicle_model))
  ).sort();

  const container = $("#model-filter-chips");
  const allActive = state.selectedModels.size === 0 ? "active" : "";
  let html = `<button type="button" class="chip ${allActive}" data-model="ALL">All Indexed (${indexedModels.length})</button>`;
  for (const m of indexedModels) {
    const isActive = state.selectedModels.has(m) ? "active" : "";
    html += `<button type="button" class="chip ${isActive}" data-model="${escapeHtml(m)}">${escapeHtml(m)}</button>`;
  }
  container.innerHTML = html;
}

async function openPdfPreview(docId, docName, modelName) {
  try {
    const resp = await apiFetch(`/api/documents/${docId}/file`);
    const blob = await resp.blob();
    if (state.activePdfUrl) {
      URL.revokeObjectURL(state.activePdfUrl);
    }
    const url = URL.createObjectURL(blob);
    state.activePdfUrl = url;
    $("#pdf-modal-title").textContent = docName || "Hyundai Brochure";
    $("#pdf-modal-sub").textContent = modelName ? `Model: ${modelName}` : "";
    $("#pdf-iframe").src = url;
    $("#pdf-download-link").href = url;
    $("#pdf-download-link").download = docName || "brochure.pdf";
    $("#pdf-modal").classList.remove("hidden");
  } catch (err) {
    alert(`Could not open PDF: ${err.message}`);
  }
}

// CONVERSATIONS & CHAT
async function loadConversations() {
  try {
    state.conversations = await apiFetch("/api/chat/conversations");
    renderConversationList();
  } catch (err) {
    console.error("Failed loading conversations:", err);
  }
}

function renderConversationList() {
  const list = $("#conversation-list");
  if (!state.conversations.length) {
    list.innerHTML = `<div style="padding: 8px 10px; font-size: 0.8rem; color: #94a3b8;">No saved consultations yet.</div>`;
    return;
  }
  list.innerHTML = state.conversations
    .map((c) => {
      const active = c.id === state.activeConversationId ? "active" : "";
      return `
        <div class="conv-item ${active}" data-conv-id="${c.id}">
          <span class="conv-title">${escapeHtml(c.title)}</span>
          <button type="button" class="conv-del" data-conv-del="${c.id}" title="Delete conversation">✕</button>
        </div>
      `;
    })
    .join("");
}

async function selectConversation(convId) {
  try {
    const detail = await apiFetch(`/api/chat/conversations/${convId}`);
    state.activeConversationId = detail.id;
    state.messages = detail.messages || [];
    switchView("chat");
    renderConversationList();
    renderChatMessages();
  } catch (err) {
    console.error(err);
  }
}

function startNewConsultation() {
  state.activeConversationId = null;
  state.messages = [];
  switchView("chat");
  renderConversationList();
  renderChatMessages();
  $("#chat-input").focus();
}

function renderChatMessages(isPending = false) {
  const container = $("#chat-messages");
  if (!state.messages.length && !isPending) {
    container.innerHTML = `
      <div class="welcome-box">
        <h3>Hyundai Automotive Consultant</h3>
        <p>
          Ask for detailed model feature lists, side-by-side comparisons, variant breakdowns, or tailored vehicle recommendations.
          Every answer is retrieved directly from your indexed Hyundai PDF brochures.
        </p>
        <div class="prompt-grid">
          ${QUICK_PROMPTS.map(
            (q, idx) => `
            <button type="button" class="prompt-card" data-quick-prompt="${idx}">
              <span class="prompt-tag">${escapeHtml(q.tag)}</span>
              <strong>${escapeHtml(q.title)}</strong>
              <span>${escapeHtml(q.prompt)}</span>
            </button>
          `
          ).join("")}
        </div>
      </div>
    `;
    return;
  }

  let html = state.messages
    .map((m, idx) => {
      if (m.role === "user") {
        return `
          <div class="msg-row user">
            <div class="msg-bubble">${escapeHtml(m.content)}</div>
          </div>
        `;
      }
      const sources = m.sources || [];
      const srcToggle = sources.length
        ? `<button type="button" class="sources-toggle" data-toggle-sources="${idx}">View ${sources.length} Brochure Sources ▾</button>`
        : `<span>No brochure citations attached</span>`;

      const srcCards = sources.length
        ? `<div id="sources-panel-${idx}" class="sources-list hidden">
            ${sources
              .map(
                (s) => `
              <div class="source-item">
                <div class="source-item-head">
                  <span class="source-badge">${escapeHtml(s.document_name)} · ${escapeHtml(s.vehicle_model)} · Page ${s.page_number}</span>
                  <div style="display:flex;align-items:center;gap:8px;">
                    <span style="color:#64748b;">${escapeHtml(s.section_title)} (score: ${s.score})</span>
                    <button type="button" class="btn btn-outline btn-xs" data-doc-view="${s.document_id}" data-doc-name="${escapeHtml(s.document_name)}" data-doc-model="${escapeHtml(s.vehicle_model)}">Open PDF</button>
                  </div>
                </div>
                <div class="source-excerpt">${escapeHtml(s.excerpt)}</div>
              </div>
            `
              )
              .join("")}
          </div>`
        : "";

      return `
        <div class="msg-row assistant">
          <div class="msg-avatar">H</div>
          <div class="msg-bubble">
            <div class="markdown-body">${renderMarkdown(m.content)}</div>
            <div class="msg-meta-row">
              <span>Engine: <strong>${escapeHtml(m.model_used || "RAG")}</strong></span>
              ${srcToggle}
            </div>
            ${srcCards}
          </div>
        </div>
      `;
    })
    .join("");

  if (isPending) {
    html += `
      <div class="msg-row assistant">
        <div class="msg-avatar">H</div>
        <div class="msg-bubble">
          <div class="typing-dots"><span></span><span></span><span></span></div>
          <span style="margin-left:10px;color:#64748b;font-size:0.86rem;">Searching Hyundai brochures and preparing consultant response...</span>
        </div>
      </div>
    `;
  }

  container.innerHTML = html;
  container.scrollTop = container.scrollHeight;
}

async function sendChatMessage(text) {
  const cleaned = text.trim();
  if (!cleaned) return;

  $("#chat-input").value = "";
  $("#chat-input").style.height = "auto";
  $("#chat-send-btn").disabled = true;

  // Optimistic user message
  state.messages.push({ role: "user", content: cleaned, sources: [] });
  renderChatMessages(true);

  try {
    const modelFilter = state.selectedModels.size > 0 ? Array.from(state.selectedModels) : null;
    const res = await apiFetch("/api/chat/query", {
      method: "POST",
      body: JSON.stringify({
        message: cleaned,
        conversation_id: state.activeConversationId,
        model_filter: modelFilter,
      }),
    });

    state.activeConversationId = res.conversation_id;
    state.messages.pop(); // remove optimistic
    state.messages.push(res.user_message, res.assistant_message);
    renderChatMessages(false);
    await loadConversations();
  } catch (err) {
    state.messages.push({
      role: "assistant",
      content: `**Error:** ${err.message}`,
      sources: [],
      model_used: "error",
    });
    renderChatMessages(false);
  } finally {
    $("#chat-send-btn").disabled = false;
  }
}

// EVENT WIRING
document.addEventListener("DOMContentLoaded", async () => {
  // Auth tabs & password toggles
  $$(".auth-tab").forEach((b) => b.addEventListener("click", () => switchAuthTab(b.dataset.authTab)));
  $$(".toggle-pw").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inp = document.getElementById(btn.dataset.target);
      const isPw = inp.type === "password";
      inp.type = isPw ? "text" : "password";
      btn.textContent = isPw ? "Hide" : "Show";
    });
  });

  $("#fill-demo-btn").addEventListener("click", () => {
    switchAuthTab("login");
    $("#login-email").value = "consultant@hyundai.demo";
    $("#login-password").value = "Hyundai@2026";
  });

  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthError("");
    const btn = $("#login-submit");
    btn.disabled = true;
    try {
      const data = await apiFetch("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({
          email: $("#login-email").value.trim(),
          password: $("#login-password").value,
        }),
      });
      enterApp(data);
    } catch (err) {
      showAuthError(err.message);
    } finally {
      btn.disabled = false;
    }
  });

  $("#register-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthError("");
    const btn = $("#register-submit");
    btn.disabled = true;
    try {
      const data = await apiFetch("/api/auth/register", {
        method: "POST",
        body: JSON.stringify({
          full_name: $("#reg-name").value.trim(),
          email: $("#reg-email").value.trim(),
          password: $("#reg-password").value,
        }),
      });
      enterApp(data);
    } catch (err) {
      showAuthError(err.message);
    } finally {
      btn.disabled = false;
    }
  });

  // Sidebar & navigation
  $$(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $("#topbar-docs-shortcut").addEventListener("click", () => switchView("documents"));
  $("#new-chat-btn").addEventListener("click", startNewConsultation);
  $("#logout-btn").addEventListener("click", () => logout(false));
  $("#open-sidebar-btn").addEventListener("click", openMobileSidebar);
  $("#close-sidebar-btn").addEventListener("click", closeMobileSidebar);
  $("#sidebar-backdrop").addEventListener("click", closeMobileSidebar);
  $("#open-settings-btn").addEventListener("click", openSettingsModal);

  // Conversation list delegation
  $("#conversation-list").addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-conv-del]");
    if (delBtn) {
      e.stopPropagation();
      const cid = Number(delBtn.dataset.convDel);
      await apiFetch(`/api/chat/conversations/${cid}`, { method: "DELETE" });
      if (state.activeConversationId === cid) {
        startNewConsultation();
      }
      await loadConversations();
      return;
    }
    const item = e.target.closest("[data-conv-id]");
    if (item) {
      await selectConversation(Number(item.dataset.convId));
    }
  });

  // Model filter chips
  $("#model-filter-chips").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-model]");
    if (!chip) return;
    const model = chip.dataset.model;
    if (model === "ALL") {
      state.selectedModels.clear();
    } else {
      if (state.selectedModels.has(model)) {
        state.selectedModels.delete(model);
      } else {
        state.selectedModels.add(model);
      }
    }
    renderModelFilterChips();
  });

  // Chat quick prompts & source toggles
  $("#chat-messages").addEventListener("click", (e) => {
    const qp = e.target.closest("[data-quick-prompt]");
    if (qp) {
      const idx = Number(qp.dataset.quickPrompt);
      if (QUICK_PROMPTS[idx]) {
        sendChatMessage(QUICK_PROMPTS[idx].prompt);
      }
      return;
    }
    const tog = e.target.closest("[data-toggle-sources]");
    if (tog) {
      const idx = tog.dataset.toggleSources;
      const panel = document.getElementById(`sources-panel-${idx}`);
      if (panel) {
        panel.classList.toggle("hidden");
        const isHidden = panel.classList.contains("hidden");
        tog.textContent = tog.textContent.replace(/[▾▴]/, isHidden ? "▾" : "▴");
      }
      return;
    }
    const pdfBtn = e.target.closest("[data-doc-view]");
    if (pdfBtn) {
      openPdfPreview(
        Number(pdfBtn.dataset.docView),
        pdfBtn.dataset.docName || "Hyundai Brochure.pdf",
        pdfBtn.dataset.docModel || ""
      );
    }
  });

  // Chat composer
  const chatInput = $("#chat-input");
  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 160)}px`;
  });
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("#chat-form").dispatchEvent(new Event("submit"));
    }
  });
  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage(chatInput.value);
  });

  // Upload & Document management
  const fileInput = $("#pdf-file-input");
  const dropzone = $("#dropzone");
  const uploadBtn = $("#upload-submit-btn");

  function setSelectedFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      alert("Please select a valid PDF file (.pdf).");
      return;
    }
    state.selectedFile = file;
    $("#dropzone-text").innerHTML = `<strong>${escapeHtml(file.name)}</strong> (${formatBytes(file.size)}) selected`;
    uploadBtn.disabled = false;
  }

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) setSelectedFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.[0]) setSelectedFile(e.dataTransfer.files[0]);
  });

  $("#vehicle-model-select").addEventListener("change", (e) => {
    $("#custom-model-wrap").classList.toggle("hidden", e.target.value !== "Custom");
  });

  $("#upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.selectedFile) return;

    const fb = $("#upload-feedback");
    fb.classList.remove("hidden");
    fb.textContent = "Uploading PDF brochure and starting RAG indexing...";
    uploadBtn.disabled = true;

    try {
      const fd = new FormData();
      fd.append("file", state.selectedFile);
      let modelVal = $("#vehicle-model-select").value;
      if (modelVal === "Custom") {
        modelVal = $("#custom-model-input").value.trim() || "Auto-detect";
      }
      fd.append("vehicle_model", modelVal);

      const doc = await apiFetch("/api/documents/upload", { method: "POST", body: fd });
      fb.textContent = `Uploaded "${doc.original_filename}" — indexing in background...`;
      state.selectedFile = null;
      fileInput.value = "";
      $("#dropzone-text").innerHTML = `<strong>Drag &amp; drop a Hyundai PDF brochure here</strong> or click to browse (max 35 MB)`;
      await loadDocuments();
    } catch (err) {
      fb.textContent = `Upload failed: ${err.message}`;
      uploadBtn.disabled = false;
    }
  });

  $("#seed-samples-btn").addEventListener("click", async () => {
    const fb = $("#upload-feedback");
    fb.classList.remove("hidden");
    fb.textContent = "Loading official Hyundai sample brochures (Alcazar, Creta, i20, Aura)...";
    await apiFetch("/api/documents/seed-samples", { method: "POST" });
    await loadDocuments();
  });

  $("#reprocess-all-btn").addEventListener("click", async () => {
    await apiFetch("/api/documents/reprocess-all", { method: "POST" });
    await loadDocuments();
  });

  $("#refresh-docs-btn").addEventListener("click", loadDocuments);

  $("#documents-tbody").addEventListener("click", async (e) => {
    const viewBtn = e.target.closest("[data-doc-view]");
    if (viewBtn) {
      const doc = state.documents.find((d) => d.id === Number(viewBtn.dataset.docView));
      if (doc) openPdfPreview(doc.id, doc.original_filename, doc.vehicle_model);
      return;
    }
    const reBtn = e.target.closest("[data-doc-reindex]");
    if (reBtn) {
      await apiFetch(`/api/documents/${Number(reBtn.dataset.docReindex)}/reprocess`, { method: "POST" });
      await loadDocuments();
      return;
    }
    const delBtn = e.target.closest("[data-doc-del]");
    if (delBtn) {
      const doc = state.documents.find((d) => d.id === Number(delBtn.dataset.docDel));
      if (!doc || !confirm(`Delete "${doc.original_filename}" and its indexed chunks?`)) return;
      await apiFetch(`/api/documents/${doc.id}`, { method: "DELETE" });
      await loadDocuments();
      await loadSettingsStatus();
    }
  });

  // Modals close
  $$("[data-close-modal]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.closeModal;
      document.getElementById(id).classList.add("hidden");
      if (id === "pdf-modal") {
        $("#pdf-iframe").src = "about:blank";
      }
    });
  });

  // Gemini Settings form
  $("#gemini-settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = $("#settings-feedback");
    const btn = $("#save-gemini-btn");
    fb.className = "alert-banner hidden";
    btn.disabled = true;
    try {
      const res = await apiFetch("/api/settings/gemini", {
        method: "POST",
        body: JSON.stringify({
          api_key: $("#gemini-key-input").value.trim(),
          chat_model: $("#gemini-model-select").value,
        }),
      });
      fb.className = "alert-banner success";
      fb.textContent = `Gemini API verified & saved! Re-indexing ${res.reindexing_documents} brochures with dense embeddings.`;
      $("#gemini-key-input").value = "";
      await Promise.all([loadSettingsStatus(), loadDocuments()]);
    } catch (err) {
      fb.className = "alert-banner";
      fb.textContent = err.message;
    } finally {
      fb.classList.remove("hidden");
      btn.disabled = false;
    }
  });

  // Restore existing session
  if (state.token) {
    try {
      const user = await apiFetch("/api/auth/me");
      state.user = user;
      $("#auth-screen").classList.add("hidden");
      $("#app-screen").classList.remove("hidden");
      renderUserProfile();
      await bootstrapWorkspace();
    } catch {
      logout(false);
    }
  }
});
