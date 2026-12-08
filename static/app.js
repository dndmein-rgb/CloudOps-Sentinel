const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );

const fmtTime = (iso) =>
  iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "—";
const fmtMs = (ms) => (ms == null ? "—" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const fmtBytes = (n) =>
  n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`;
const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);

const SUPPORT = {
  fully_supported: ["Fully supported", "ok"],
  partially_supported: ["Partially supported", "warn"],
  no_support: ["No support", "bad"],
  error: ["Error", "bad"],
};

const VIEWS = {
  copilot: {
    eyebrow: "COPILOT",
    title: "Incident copilot",
    sub: "Describe a production symptom. Answers come from your runbooks first, fall back to web search, and are checked for support before you see them.",
  },
  vault: {
    eyebrow: "VAULT",
    title: "Runbook vault",
    sub: "Every runbook the copilot can cite. Upload, inspect, reindex, or remove documents without touching the vector store by hand.",
  },
  audit: {
    eyebrow: "AUDIT",
    title: "Audit trail",
    sub: "A record of every question, the route it took, how well the answer was supported, and how long it took.",
  },
};

function newId() {
  const bytes = crypto.getRandomValues(new Uint8Array(8));
  return "s-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

const session = { threadId: newId(), busy: false };
const audit = { offset: 0, limit: 25, total: 0, selected: null };

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* non-JSON response */
  }
  if (!res.ok) {
    const d = body?.detail;
    throw new Error(typeof d === "string" ? d : d ? JSON.stringify(d) : `Request failed (${res.status})`);
  }
  return body;
}

const supportBadge = (status) => {
  if (!status) return "";
  const [label, cls] = SUPPORT[status] || [status, ""];
  return `<span class="badge ${cls}">${esc(label)}</span>`;
};
const routeBadge = (route) => `<span class="badge route">${esc(route || "—")}</span>`;

function sourceHtml(s) {
  const isWeb = s.type === "web";
  const label = esc(s.title || s.source || "Untitled");
  const link =
    isWeb && /^https?:\/\//.test(s.url || "")
      ? `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${label}</a>`
      : `<span>${label}</span>`;
  const page = s.page ? `<small>p.${Number(s.page)}</small>` : "";
  return `<div class="source"><span class="src-type ${isWeb ? "web" : ""}">${isWeb ? "WEB" : "RUNBOOK"}</span>${link}${page}</div>`;
}

/* ---------- Navigation ---------- */

function showView(name) {
  $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  const meta = VIEWS[name];
  $("#view-eyebrow").textContent = meta.eyebrow;
  $("#view-title").textContent = meta.title;
  $("#view-sub").textContent = meta.sub;
  if (name === "vault") loadRunbooks();
  if (name === "audit") {
    loadStats().catch(() => {});
    loadAudits();
  }
}

/* ---------- Health ---------- */

async function checkHealth() {
  const dot = $("#health-dot");
  const text = $("#health-text");
  try {
    await api("/api/health");
    dot.className = "dot";
    text.textContent = "Online";
  } catch {
    dot.className = "dot off";
    text.textContent = "Unreachable";
  }
}

/* ---------- Copilot ---------- */

function renderSessionId() {
  $("#session-id").textContent = session.threadId;
}

function appendMessage(kind, innerHtml) {
  const messages = $("#messages");
  const el = document.createElement("div");
  el.className = `message ${kind}`.trim();
  el.innerHTML = innerHtml;
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
  return el;
}

const avatar = (text = "CS", cls = "") => `<div class="avatar ${cls}">${text}</div>`;

const userInner = (text) =>
  `<div class="message-body"><div class="label">OPERATOR</div><div class="bubble user-bubble">${esc(text)}</div></div>`;

const thinkingInner = () =>
  `${avatar()}<div class="message-body"><div class="label">SENTINEL</div>` +
  `<div class="bubble thinking"><span></span><span></span><span></span><em>Searching runbooks and verifying evidence</em></div></div>`;

const errorInner = (msg) =>
  `${avatar("!", "err")}<div class="message-body"><div class="label">SENTINEL</div><div class="bubble error">${esc(msg)}</div></div>`;

function answerInner(d) {
  const sources = (d.sources || []).map(sourceHtml).join("");
  const trace = (d.trace || []).length
    ? `<details class="trace"><summary>Trace · ${d.trace.length} steps</summary><ol>${d.trace
        .map((t) => `<li>${esc(t)}</li>`)
        .join("")}</ol></details>`
    : "";
  const audited = d.audit_id ? ` · AUDIT #${Number(d.audit_id)}` : "";
  return `${avatar()}<div class="message-body">
    <div class="label">SENTINEL · ${fmtMs(d.latency_ms)}${audited}</div>
    <div class="bubble">${esc(d.answer)}</div>
    <div class="meta">
      <div class="badges">${routeBadge(d.route)}${supportBadge(d.support_status)}${
        d.used_web_search ? '<span class="badge web">Web fallback</span>' : ""
      }</div>
      ${sources ? `<div class="sources">${sources}</div>` : ""}
      ${trace}
    </div>
  </div>`;
}

function setComposerBusy(busy) {
  $("#send").disabled = busy;
  $("#question").disabled = busy;
}

async function send(question) {
  const text = question.trim();
  if (session.busy || text.length < 2) return;

  session.busy = true;
  setComposerBusy(true);
  $("#starters").hidden = true;
  appendMessage("user", userInner(text));
  const pending = appendMessage("", thinkingInner());

  try {
    const data = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text, thread_id: session.threadId }),
    });
    pending.innerHTML = answerInner(data);
  } catch (err) {
    pending.innerHTML = errorInner(err.message);
  } finally {
    session.busy = false;
    setComposerBusy(false);
    const messages = $("#messages");
    messages.scrollTop = messages.scrollHeight;
    $("#question").focus();
  }
}

$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const value = $("#question").value;
  if (value.trim().length < 2) return;
  $("#question").value = "";
  send(value);
});

$("#question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("#composer").requestSubmit();
  }
});

$("#starters").addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (btn) send(btn.textContent);
});

$("#new-session").addEventListener("click", () => {
  if (session.busy) return;
  session.threadId = newId();
  renderSessionId();
  $("#messages").innerHTML = "";
  $("#starters").hidden = false;
});

/* ---------- Runbook vault ---------- */

function setStatus(el, msg, kind = "") {
  el.textContent = msg;
  el.className = `status ${kind}`.trim();
}

function runbookRow(r) {
  const failed = r.status === "failed" ? '<span class="badge bad">Failed</span>' : "";
  return `<article class="rb-row" data-id="${esc(r.id)}">
    <div class="rb-main">
      <strong>${esc(r.title)}</strong>
      <small>${esc(r.filename)} · ${fmtBytes(r.size_bytes)} · added ${fmtTime(r.created_at)}</small>
    </div>
    <div class="rb-chunks">${failed}<span>${Number(r.chunk_count)}</span><small>chunks</small></div>
    <div class="rb-actions">
      <button class="btn-ghost" data-action="reindex" type="button">Reindex</button>
      <button class="btn-danger" data-action="delete" type="button">Delete</button>
    </div>
  </article>`;
}

async function loadRunbooks() {
  const list = $("#runbook-list");
  try {
    const items = await api("/api/runbooks");
    $("#vault-count").textContent = `${items.length} indexed`;
    list.innerHTML = items.length
      ? items.map(runbookRow).join("")
      : `<div class="empty">No runbooks yet. Upload one to make it searchable.</div>`;
  } catch (err) {
    list.innerHTML = `<div class="empty bad-text">${esc(err.message)}</div>`;
  }
}

$("#runbook-list").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-action]");
  if (!btn) return;
  const id = btn.closest(".rb-row").dataset.id;
  const status = $("#upload-status");

  if (btn.dataset.action === "delete") {
    if (!confirm("Remove this runbook and its vectors from the index?")) return;
    btn.disabled = true;
    try {
      await api(`/api/runbooks/${encodeURIComponent(id)}`, { method: "DELETE" });
      setStatus(status, "Runbook removed.", "ok");
      loadRunbooks();
    } catch (err) {
      setStatus(status, err.message, "bad");
      btn.disabled = false;
    }
    return;
  }

  btn.disabled = true;
  btn.textContent = "Reindexing…";
  try {
    const r = await api(`/api/runbooks/${encodeURIComponent(id)}/reindex`, { method: "POST" });
    setStatus(status, `Reindexed "${r.title}" · ${r.chunk_count} chunks.`, "ok");
    loadRunbooks();
  } catch (err) {
    setStatus(status, err.message, "bad");
    btn.disabled = false;
    btn.textContent = "Reindex";
  }
});

async function uploadFile(file) {
  const status = $("#upload-status");
  setStatus(status, `Indexing ${file.name}…`);
  const form = new FormData();
  form.append("file", file);
  try {
    const r = await api("/api/runbooks", { method: "POST", body: form });
    setStatus(
      status,
      r.duplicate
        ? `Already in the vault as "${r.title}".`
        : `Indexed "${r.title}" · ${r.chunk_count} chunks.`,
      "ok"
    );
    loadRunbooks();
  } catch (err) {
    setStatus(status, err.message, "bad");
  }
}

const dropzone = $("#dropzone");
$("#file-input").addEventListener("change", (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) uploadFile(file);
});
["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.add("over");
  })
);
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.remove("over");
  })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) uploadFile(file);
});

/* ---------- Audit trail ---------- */

async function loadStats() {
  const s = await api("/api/audits/stats");
  const cards = [
    ["Total runs", s.total ?? 0],
    ["Avg latency", fmtMs(s.avg_latency_ms == null ? null : Math.round(s.avg_latency_ms))],
    ["Web fallback", pct(s.web_rate)],
    ["Fully supported", pct(s.supported_rate)],
    ["Errors", s.errors ?? 0],
  ];
  $("#audit-stats").innerHTML = cards
    .map(([label, value]) => `<div class="stat"><small>${label}</small><strong>${esc(value)}</strong></div>`)
    .join("");
}

function auditRow(i) {
  return `<tr data-id="${Number(i.id)}" class="${i.id === audit.selected ? "selected" : ""}">
    <td class="nowrap">${fmtTime(i.created_at)}</td>
    <td class="q">${esc(i.question)}</td>
    <td>${routeBadge(i.route)}</td>
    <td>${supportBadge(i.support_status) || "—"}</td>
    <td class="num">${fmtMs(i.latency_ms)}</td>
  </tr>`;
}

async function loadAudits() {
  const params = new URLSearchParams({ limit: audit.limit, offset: audit.offset });
  const q = $("#audit-q").value.trim();
  const route = $("#audit-route").value;
  const status = $("#audit-status").value;
  if (q) params.set("q", q);
  if (route) params.set("route", route);
  if (status) params.set("status", status);

  try {
    const data = await api(`/api/audits?${params}`);
    audit.total = data.total;
    $("#audit-rows").innerHTML = data.items.length
      ? data.items.map(auditRow).join("")
      : `<tr><td colspan="5" class="empty">No records match these filters.</td></tr>`;

    const page = Math.floor(audit.offset / audit.limit) + 1;
    const pages = Math.max(1, Math.ceil(data.total / audit.limit));
    $("#page-info").textContent = `Page ${page} of ${pages} · ${data.total} records`;
    $("#prev").disabled = audit.offset === 0;
    $("#next").disabled = audit.offset + audit.limit >= data.total;
  } catch (err) {
    $("#audit-rows").innerHTML = `<tr><td colspan="5" class="bad-text">${esc(err.message)}</td></tr>`;
  }
}

function renderDetail(d) {
  const sources = d.sources?.length
    ? d.sources.map(sourceHtml).join("")
    : `<p class="muted">No sources were attached to this answer.</p>`;
  const trace = d.trace?.length
    ? `<ol class="trace-list">${d.trace.map((t) => `<li>${esc(t)}</li>`).join("")}</ol>`
    : `<p class="muted">No trace recorded.</p>`;

  $("#audit-detail").innerHTML = `
    <div class="label">AUDIT #${Number(d.id)} · ${fmtTime(d.created_at)}</div>
    <div class="badges">
      ${routeBadge(d.route)}
      ${supportBadge(d.support_status)}
      ${d.used_web ? '<span class="badge web">Web fallback</span>' : ""}
      <span class="badge">${fmtMs(d.latency_ms)}</span>
    </div>
    <h4>Question</h4>
    <div class="bubble">${esc(d.question)}</div>
    <h4>Answer</h4>
    <div class="bubble">${esc(d.answer || "No answer was produced.")}</div>
    <h4>Sources</h4>
    <div class="sources">${sources}</div>
    <h4>Trace</h4>
    ${trace}
    <p class="muted mono small">thread ${esc(d.thread_id || "—")}</p>`;
}

$("#audit-rows").addEventListener("click", async (e) => {
  const row = e.target.closest("tr[data-id]");
  if (!row) return;
  audit.selected = Number(row.dataset.id);
  $$("#audit-rows tr").forEach((r) => r.classList.toggle("selected", r === row));
  try {
    renderDetail(await api(`/api/audits/${audit.selected}`));
  } catch (err) {
    $("#audit-detail").innerHTML = `<div class="bubble error">${esc(err.message)}</div>`;
  }
});

let searchTimer;
$("#audit-q").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    audit.offset = 0;
    loadAudits();
  }, 300);
});
["#audit-route", "#audit-status"].forEach((sel) =>
  $(sel).addEventListener("change", () => {
    audit.offset = 0;
    loadAudits();
  })
);
$("#prev").addEventListener("click", () => {
  audit.offset = Math.max(0, audit.offset - audit.limit);
  loadAudits();
});
$("#next").addEventListener("click", () => {
  audit.offset += audit.limit;
  loadAudits();
});

/* ---------- Init ---------- */

$$(".nav-item").forEach((btn) => btn.addEventListener("click", () => showView(btn.dataset.view)));
renderSessionId();
checkHealth();
setInterval(checkHealth, 30000);
showView("copilot");