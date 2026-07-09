/* ═══════════════════════════════════════════════════════════════
   RAG Lab — frontend logic (vanilla JS, không dependency)
   - Gọi POST /api/query, đọc SSE stream qua fetch ReadableStream.
   - Render markdown tự viết (escape HTML trước → an toàn XSS).
   - Tabs Trả lời / Dẫn chứng / Chẩn đoán / Trace per message.
   ═══════════════════════════════════════════════════════════════ */

"use strict";

/* ── State ── */
const state = {
  meta: null,
  corpus: "",
  mode: "",
  modeB: "",
  compare: false,
  topK: 5,
  generate: true,
  running: false,
  abort: null,
};

/* ── DOM helpers ── */
const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const app = $("#app");
const chatEl = $("#chat");
const chatScroll = $("#chat-scroll");
const welcomeEl = $("#welcome");
const inputEl = $("#input");
const sendBtn = $("#btn-send");
const statusEl = $("#topbar-status");

/* ═══════════ THEME ═══════════ */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("raglab-theme", theme);
  $("#theme-label").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
}
function initTheme() {
  const saved = localStorage.getItem("raglab-theme");
  const prefers = window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(saved || (prefers ? "dark" : "light"));
}
function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
}
$("#btn-theme").addEventListener("click", toggleTheme);
$("#btn-theme-top").addEventListener("click", toggleTheme);
initTheme();

/* ═══════════ SIDEBAR ═══════════ */
function setSidebar(hidden) {
  app.classList.toggle("sidebar-hidden", hidden);
}
$("#btn-sidebar-open").addEventListener("click", () => setSidebar(app.classList.contains("sidebar-hidden") ? false : true));
$("#btn-sidebar-close").addEventListener("click", () => setSidebar(true));
$("#sidebar-backdrop").addEventListener("click", () => setSidebar(true));
if (window.innerWidth <= 900) setSidebar(true);

/* ═══════════ MARKDOWN (an toàn: escape trước, format sau) ═══════════ */
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function inlineMd(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}

function renderMarkdown(text) {
  const lines = escapeHtml(text || "").split(/\r?\n/);
  const out = [];
  let inCode = false, codeBuf = [], listType = null, inTable = false, tableBuf = [];

  const flushList = () => { if (listType) { out.push(`</${listType}>`); listType = null; } };
  const flushTable = () => {
    if (!inTable) return;
    const rows = tableBuf.filter((r) => !/^\s*\|?[\s:|-]+\|?\s*$/.test(r));
    if (rows.length) {
      const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => inlineMd(c.trim()));
      let html = "<table><thead><tr>";
      html += cells(rows[0]).map((c) => `<th>${c}</th>`).join("");
      html += "</tr></thead><tbody>";
      for (let i = 1; i < rows.length; i++) html += "<tr>" + cells(rows[i]).map((c) => `<td>${c}</td>`).join("") + "</tr>";
      out.push(html + "</tbody></table>");
    }
    inTable = false; tableBuf = [];
  };

  for (const raw of lines) {
    if (/^```/.test(raw.trim())) {
      if (inCode) { out.push(`<pre><code>${codeBuf.join("\n")}</code></pre>`); codeBuf = []; inCode = false; }
      else { flushList(); flushTable(); inCode = true; }
      continue;
    }
    if (inCode) { codeBuf.push(raw); continue; }

    const line = raw;
    if (/^\s*\|.*\|\s*$/.test(line)) { flushList(); inTable = true; tableBuf.push(line.trim()); continue; }
    flushTable();

    const h = line.match(/^(#{1,4})\s+(.*)$/);
    if (h) { flushList(); out.push(`<h${h[1].length}>${inlineMd(h[2])}</h${h[1].length}>`); continue; }
    if (/^\s*(---|\*\*\*)\s*$/.test(line)) { flushList(); out.push("<hr/>"); continue; }

    const bq = line.match(/^&gt;\s?(.*)$/);
    if (bq) { flushList(); out.push(`<blockquote>${inlineMd(bq[1])}</blockquote>`); continue; }

    const ul = line.match(/^\s*[-*+]\s+(.*)$/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (ul || ol) {
      const want = ul ? "ul" : "ol";
      if (listType !== want) { flushList(); out.push(`<${want}>`); listType = want; }
      out.push(`<li>${inlineMd((ul || ol)[1])}</li>`);
      continue;
    }
    flushList();

    if (line.trim() === "") continue;
    out.push(`<p>${inlineMd(line)}</p>`);
  }
  if (inCode) out.push(`<pre><code>${codeBuf.join("\n")}</code></pre>`);
  flushList(); flushTable();
  return out.join("\n");
}

/* Biến [c001] / [chunk_id] trong answer thành chip bấm được → mở tab Dẫn chứng */
function linkCitations(html, chunkIds) {
  if (!chunkIds || !chunkIds.length) return html;
  const known = new Set(chunkIds);
  return html.replace(/\[([A-Za-z0-9_\-]{2,40})\]/g, (m, id) =>
    known.has(id) ? `<button type="button" class="cite-chip" data-cite="${id}">${id}</button>` : m
  );
}

/* ═══════════ META / SETTINGS ═══════════ */
async function loadMeta() {
  const res = await fetch("/api/meta");
  state.meta = await res.json();

  const selCorpus = $("#sel-corpus");
  selCorpus.innerHTML = "";
  for (const c of state.meta.corpora) selCorpus.append(new Option(c, c));
  state.corpus = state.meta.corpora[0] || "";

  const groups = {};
  for (const m of state.meta.modes) (groups[m.group] ||= []).push(m);
  for (const sel of [$("#sel-mode"), $("#sel-mode-b")]) {
    sel.innerHTML = "";
    for (const [group, modes] of Object.entries(groups)) {
      const og = document.createElement("optgroup");
      og.label = group;
      for (const m of modes) og.append(new Option(m.label, m.label));
      sel.append(og);
    }
  }
  state.mode = state.meta.modes[0]?.label || "";
  state.modeB = state.meta.modes.find((m) => m.label === "Naive Dense")?.label || state.meta.modes[1]?.label || state.mode;
  $("#sel-mode").value = state.mode;
  $("#sel-mode-b").value = state.modeB;

  if (state.meta.answer_model) {
    $("#answer-model-hint").textContent = `Model: ${state.meta.answer_model}`;
  }

  renderSuggestions();
  renderModeGuide();
  updateTopbar();
  loadStats();
}

async function loadStats() {
  $("#data-chips").innerHTML = "";
  try {
    const res = await fetch(`/api/stats?corpus=${encodeURIComponent(state.corpus)}`);
    const data = await res.json();
    const c = data.counts || {};
    const chips = [
      [c.chunks, "chunks"], [c.entities, "entities"],
      [c.relations, "relations"], [c.communities, "communities"],
    ];
    const wrap = $("#data-chips");
    for (const [num, label] of chips) {
      const chip = el("span", "data-chip");
      chip.append(el("b", "", Number(num || 0).toLocaleString("vi-VN")), ` ${label}`);
      wrap.append(chip);
    }
  } catch { /* corpus stats là phụ trợ — bỏ qua lỗi */ }
}

function renderSuggestions() {
  const wrap = $("#suggestions");
  wrap.innerHTML = "";
  for (const s of state.meta.suggestions || []) {
    const btn = el("button", "suggestion-card");
    btn.type = "button";
    btn.innerHTML = `<svg viewBox="0 0 24 24"><path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z"/></svg>`;
    btn.append(el("span", "", s));
    btn.addEventListener("click", () => { inputEl.value = s; submit(); });
    wrap.append(btn);
  }
}

function renderModeGuide() {
  const guide = state.meta?.modes.find((m) => m.label === state.mode)?.guide || {};
  const g = $("#mode-guide");
  g.innerHTML = "";
  if (!guide.summary) { g.style.display = "none"; return; }
  g.style.display = "";
  g.append(el("strong", "", guide.summary));
  const flow = el("div", "g-row"); flow.append(el("span", "g-key", "Luồng: "), guide.flow || "");
  const best = el("div", "g-row"); best.append(el("span", "g-key", "Phù hợp: "), guide.best_for || "");
  g.append(flow, best);
}

function updateTopbar() {
  const label = state.compare ? `${state.mode} ⇄ ${state.modeB}` : state.mode;
  $("#topbar-mode").textContent = `${label} · top-${state.topK} · ${state.corpus}`;
  $("#composer-mode").textContent = label;
}

$("#sel-corpus").addEventListener("change", (e) => { state.corpus = e.target.value; updateTopbar(); loadStats(); });
$("#sel-mode").addEventListener("change", (e) => { state.mode = e.target.value; renderModeGuide(); updateTopbar(); });
$("#sel-mode-b").addEventListener("change", (e) => { state.modeB = e.target.value; updateTopbar(); });
$("#chk-compare").addEventListener("change", (e) => {
  state.compare = e.target.checked;
  $("#compare-b-wrap").classList.toggle("hidden", !state.compare);
  updateTopbar();
});
$("#chk-generate").addEventListener("change", (e) => { state.generate = e.target.checked; });

const rng = $("#rng-topk");
function syncRange() {
  state.topK = Number(rng.value);
  $("#topk-value").textContent = rng.value;
  rng.style.setProperty("--fill", `${((rng.value - rng.min) / (rng.max - rng.min)) * 100}%`);
  updateTopbar();
}
rng.addEventListener("input", syncRange);
syncRange();

/* CSS class .hidden dùng chung */
const style = document.createElement("style");
style.textContent = ".hidden{display:none!important}";
document.head.append(style);

/* ═══════════ COMPOSER ═══════════ */
inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 180) + "px";
});
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
});
$("#composer").addEventListener("submit", (e) => { e.preventDefault(); submit(); });

function setRunning(running) {
  state.running = running;
  sendBtn.classList.toggle("running", running);
  sendBtn.title = running ? "Dừng" : "Gửi (Enter)";
  statusEl.classList.toggle("busy", running);
  statusEl.innerHTML = `<span class="status-dot"></span>${running ? "Đang xử lý…" : "Sẵn sàng"}`;
}

function scrollToBottom() {
  chatScroll.scrollTo({ top: chatScroll.scrollHeight, behavior: "smooth" });
}

/* ═══════════ MESSAGE RENDERING ═══════════ */
function addUserMessage(text) {
  const msg = el("div", "msg msg-user");
  const av = el("div", "avatar avatar-user");
  av.innerHTML = `<svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3.6"/><path d="M5 20c.8-3.6 3.6-5.5 7-5.5s6.2 1.9 7 5.5"/></svg>`;
  const body = el("div", "msg-body");
  body.append(el("div", "bubble", text));
  msg.append(body, av);
  chatEl.append(msg);
}

function botAvatar() {
  const av = el("div", "avatar avatar-bot");
  av.innerHTML = `<svg viewBox="0 0 24 24"><path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4z"/></svg>`;
  return av;
}

function addAssistantShell(modes) {
  const msg = el("div", "msg msg-bot");
  msg.append(botAvatar());
  const body = el("div", "msg-body");
  const meta = el("div", "msg-meta");
  meta.append(el("b", "", modes.join(" ⇄ ")));
  body.append(meta);

  const slots = {};
  if (modes.length === 2) {
    const grid = el("div", "compare-grid");
    for (let i = 0; i < 2; i++) {
      const col = el("div", "compare-col");
      const head = el("div", `compare-head ${i === 0 ? "a" : "b"}`);
      head.append(el("span", `dot ${i === 0 ? "dot-a" : "dot-b"}`), modes[i]);
      const holder = el("div");
      holder.innerHTML = runStatusHtml("Đang khởi động…");
      col.append(head, holder);
      grid.append(col);
      slots[modes[i]] = { holder, side: i === 0 ? "a" : "b" };
    }
    body.append(grid);
  } else {
    const holder = el("div");
    holder.innerHTML = runStatusHtml("Đang khởi động…");
    body.append(holder);
    slots[modes[0]] = { holder, side: "a" };
  }
  msg.append(body);
  chatEl.append(msg);
  return slots;
}

function runStatusHtml(text) {
  return `<div class="answer-card"><div class="run-status"><span class="run-spinner"></span><span class="shimmer">${escapeHtml(text)}</span></div></div>`;
}

/* — Tabs — */
function buildTabs(card, panels) {
  const tabBar = el("div", "tabs");
  const bodyWrap = el("div");
  const entries = Object.entries(panels).filter(([, p]) => p);
  entries.forEach(([name, panel], i) => {
    const tab = el("button", "tab" + (i === 0 ? " active" : ""));
    tab.type = "button";
    tab.append(name);
    if (panel.dataset.count) {
      tab.append(el("span", "count", panel.dataset.count));
    }
    panel.classList.add("tab-panel");
    if (i === 0) panel.classList.add("active");
    tab.addEventListener("click", () => {
      tabBar.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      bodyWrap.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      panel.classList.add("active");
    });
    tabBar.append(tab);
    bodyWrap.append(panel);
  });
  card.append(tabBar, bodyWrap);
  return { tabBar, bodyWrap };
}

function fmtScore(v) {
  const f = Number(v || 0);
  return Math.abs(f) >= 100 ? f.toFixed(1) : f.toFixed(4);
}

/* — Panel: Trả lời — */
function buildAnswerPanel(result, chunkIds) {
  const panel = el("div");
  const gen = result.generated_answer || {};
  const answer = String(gen.answer || "").trim();
  const md = el("div", "md");

  if (answer) {
    md.innerHTML = linkCitations(renderMarkdown(answer), chunkIds);
  } else if (gen.error) {
    const err = el("div", "answer-error");
    err.innerHTML = `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.5"/></svg>`;
    err.append(el("span", "", `Không thể tạo câu trả lời: ${gen.error}`));
    panel.append(err);
  } else {
    const n = (result.retrieved_chunks || []).length;
    md.innerHTML = renderMarkdown(`Đã truy hồi **${n} đoạn** liên quan. Xem tab **Dẫn chứng** để đọc nội dung từng đoạn.`);
  }
  if (md.innerHTML) panel.append(md);

  if (answer && gen.error) {
    const warn = el("div", "answer-warning");
    warn.innerHTML = `<svg viewBox="0 0 24 24"><path d="M12 4L2.5 20h19z"/><path d="M12 10v4M12 17v.5"/></svg>`;
    warn.append(el("span", "", gen.error));
    panel.append(warn);
  }

  const assessment = gen.retrieval_assessment || {};
  if (assessment.confidence_label) {
    const conf = Number(assessment.confidence_score || 0);
    const row = el("div", "confidence-row");
    const meter = el("div", "conf-meter" + (assessment.uncertain ? " warn" : ""));
    const fill = el("i");
    meter.append(fill);
    requestAnimationFrame(() => { fill.style.width = `${Math.round(Math.min(1, Math.max(0, conf)) * 100)}%`; });
    row.append(
      el("span", "", "Độ tin cậy truy hồi:"),
      meter,
      el("b", "", `${assessment.confidence_label} · ${(conf).toFixed(3)}`),
    );
    if (assessment.uncertain && (assessment.reasons || []).length) {
      row.append(el("span", "", `— ${(assessment.reasons || []).join("; ")}`));
    }
    panel.append(row);
  }

  const cites = gen.evidence || [];
  if (cites.length) {
    const box = el("div", "evidence-cites");
    box.append(el("div", "evidence-cites-title", "Dẫn chứng được dùng"));
    for (const c of cites) {
      const item = el("div", "cite-item");
      item.append(el("b", "", `[${c.chunk_id || ""}]`), el("span", "", `${c.title || ""}: ${c.snippet || ""}`));
      box.append(item);
    }
    panel.append(box);
  }
  return panel;
}

/* — Panel: Dẫn chứng — */
function buildEvidencePanel(result) {
  const rows = result.retrieved_chunks || [];
  const panel = el("div");
  panel.dataset.count = String(rows.length);
  if (!rows.length) { panel.append(el("p", "md", "Không có evidence phù hợp.")); return panel; }

  const maxScore = Math.max(...rows.map((r) => Number(r.score || 0)), 1e-9);
  for (const item of rows) {
    const evi = el("div", "evi-item");
    evi.dataset.chunk = item.chunk_id || "";
    const head = el("button", "evi-head");
    head.type = "button";
    head.append(el("span", "evi-rank", String(item.rank ?? "")));

    const title = el("div", "evi-title");
    title.append(el("div", "evi-doc", item.doc_title || item.doc_id || "(không rõ tài liệu)"));
    const sec = [item.section_title, item.chunk_id].filter(Boolean).join(" · ");
    title.append(el("div", "evi-sec", sec));
    head.append(title);

    const scoreWrap = el("div", "evi-score-wrap");
    scoreWrap.append(el("span", "evi-score-num", fmtScore(item.score)));
    const bar = el("div", "evi-score-bar");
    const fill = el("i");
    fill.style.width = `${Math.max(4, Math.round((Number(item.score || 0) / maxScore) * 100))}%`;
    bar.append(fill);
    scoreWrap.append(bar);
    head.append(scoreWrap);

    const caret = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    caret.setAttribute("viewBox", "0 0 24 24");
    caret.setAttribute("class", "evi-caret");
    caret.innerHTML = `<path d="M6 9l6 6 6-6"/>`;
    head.append(caret);

    const bodyEl = el("div", "evi-body");
    const idLine = el("span", "evi-id", `chunk: ${item.chunk_id || "?"} · score: ${fmtScore(item.score)}`);
    bodyEl.append(idLine, document.createTextNode(item.text || item.preview || item.text_preview || "(không có nội dung)"));

    head.addEventListener("click", () => evi.classList.toggle("open"));
    evi.append(head, bodyEl);
    panel.append(evi);
  }
  return panel;
}

/* — Panel: Chẩn đoán — */
function diagTable(rows, columns) {
  const wrap = el("div", "diag-table-wrap");
  const table = el("table", "diag-table");
  const thead = el("thead");
  const trh = el("tr");
  for (const c of columns) trh.append(el("th", "", c));
  thead.append(trh);
  const tbody = el("tbody");
  for (const r of rows) {
    const tr = el("tr");
    for (const c of columns) {
      const v = r[c];
      tr.append(el("td", "", v === undefined || v === null ? "" : (typeof v === "number" ? fmtScore(v) : String(v))));
    }
    tbody.append(tr);
  }
  table.append(thead, tbody);
  wrap.append(table);
  return wrap;
}

function buildDiagnosticsPanel(result) {
  const panel = el("div");
  const rows = result.retrieved_chunks || [];
  const quality = result.retrieval_quality || {};
  const topScore = rows.length ? Number(rows[0].score || 0) : 0;

  const stats = [
    ["Candidates", String((result.candidate_chunks || rows).length)],
    ["Selected", String(rows.length)],
    ["Top score", fmtScore(topScore)],
    ["Scope", String(quality.query_scope || "local")],
    ["Coverage", `${Math.round(Number(quality.coverage_score || 0) * 100)}%`],
    ["Thời gian", `${Number(result.elapsed_seconds || 0).toFixed(1)}s`],
  ];
  const statRow = el("div", "stat-row");
  for (const [label, value] of stats) {
    const chip = el("div", "stat-chip");
    chip.append(el("div", "stat-label", label), el("div", "stat-value", value));
    statRow.append(chip);
  }
  panel.append(statRow);

  const qa = result.query_analysis || {};
  if ((qa.low_level_keywords || []).length || (qa.high_level_keywords || []).length) {
    const sec = el("div", "diag-section");
    sec.append(el("div", "diag-title", "Query decomposition"));
    const chips = el("div", "kw-chips");
    for (const k of qa.low_level_keywords || []) chips.append(el("span", "kw-chip", k));
    for (const k of qa.high_level_keywords || []) chips.append(el("span", "kw-chip hi", k));
    sec.append(chips);
    panel.append(sec);
  }

  const entities = result.detected_entities || [];
  if (entities.length) {
    const sec = el("div", "diag-section");
    sec.append(el("div", "diag-title", `Entities (${entities.length})`));
    const cols = [...new Set(entities.flatMap((e) => Object.keys(e)))].slice(0, 6);
    sec.append(diagTable(entities.slice(0, 12), cols));
    panel.append(sec);
  }

  const relations = result.selected_relations || [];
  if (relations.length) {
    const sec = el("div", "diag-section");
    sec.append(el("div", "diag-title", `Relations (${relations.length})`));
    const cols = [...new Set(relations.flatMap((e) => Object.keys(e)))].slice(0, 6);
    sec.append(diagTable(relations.slice(0, 12), cols));
    panel.append(sec);
  }

  const communities = result.selected_communities || [];
  if (communities.length) {
    const sec = el("div", "diag-section");
    sec.append(el("div", "diag-title", `Communities (${communities.length})`));
    const cols = [...new Set(communities.flatMap((e) => Object.keys(e)))].slice(0, 6);
    sec.append(diagTable(communities.slice(0, 12), cols));
    panel.append(sec);
  }

  if (rows.length) {
    const scoreRows = rows.map((item) => ({
      chunk: item.chunk_id || "",
      final: Number(item.score || 0),
      ...(item.score_breakdown || {}),
    }));
    const cols = [...new Set(scoreRows.flatMap((r) => Object.keys(r)))].slice(0, 8);
    const sec = el("div", "diag-section");
    sec.append(el("div", "diag-title", "Score breakdown"));
    sec.append(diagTable(scoreRows, cols));
    panel.append(sec);
  }
  return panel;
}

/* — Panel: Trace — */
function buildTracePanel(result) {
  const trace = result.trace || [];
  const panel = el("div");
  panel.dataset.count = String(trace.length);
  if (!trace.length) { panel.append(el("p", "md", "Không có trace.")); return panel; }
  trace.forEach((event, i) => {
    const item = el("div", "trace-item" + (i === 0 ? " open" : ""));
    const head = el("button", "trace-head");
    head.type = "button";
    head.append(el("span", "trace-idx", String(i + 1)));
    head.append(el("span", "", String(event.step || event.mode || event.event || `Bước ${i + 1}`)));
    const body = el("div", "trace-body");
    const pre = el("pre");
    pre.textContent = JSON.stringify(event, null, 2);
    body.append(pre);
    head.addEventListener("click", () => item.classList.toggle("open"));
    item.append(head, body);
    panel.append(item);
  });
  return panel;
}

/* — Card hoàn chỉnh cho 1 result — */
function buildResultCard(modeLabel, result, side) {
  const card = el("div", "answer-card" + (side === "b" ? " b-side" : ""));
  const chunkIds = (result.retrieved_chunks || []).map((r) => r.chunk_id).filter(Boolean);

  const panels = {
    "Trả lời": buildAnswerPanel(result, chunkIds),
    "Dẫn chứng": buildEvidencePanel(result),
    "Chẩn đoán": buildDiagnosticsPanel(result),
    "Trace": buildTracePanel(result),
  };
  buildTabs(card, panels);

  const foot = el("div", "card-foot");
  const gen = result.generated_answer || {};
  foot.append(el("span", "", modeLabel));
  foot.append(el("span", "sep", "·"));
  foot.append(el("span", "", `backend: ${result.backend || "?"}`));
  if (gen.model) { foot.append(el("span", "sep", "·"), el("span", "", gen.model)); }
  if (result.elapsed_seconds != null) {
    foot.append(el("span", "sep", "·"), el("span", "", `${Number(result.elapsed_seconds).toFixed(1)}s`));
  }
  const copyBtn = el("button", "copy-btn");
  copyBtn.type = "button";
  copyBtn.innerHTML = `<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>Sao chép`;
  copyBtn.addEventListener("click", async () => {
    const text = String(gen.answer || "").trim() || (result.retrieved_chunks || []).map((r) => r.text || "").join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.innerHTML = `<svg viewBox="0 0 24 24"><path d="M4.5 12.5l5 5 10-11"/></svg>Đã chép`;
      setTimeout(() => {
        copyBtn.innerHTML = `<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>Sao chép`;
      }, 1600);
    } catch { /* clipboard bị chặn — bỏ qua */ }
  });
  foot.append(copyBtn);
  card.append(foot);

  /* cite-chip → nhảy sang tab Dẫn chứng + mở đúng chunk */
  card.addEventListener("click", (e) => {
    const chip = e.target.closest(".cite-chip");
    if (!chip) return;
    const id = chip.dataset.cite;
    const tabs = card.querySelectorAll(".tab");
    tabs.forEach((t) => { if (t.textContent.includes("Dẫn chứng")) t.click(); });
    const evi = card.querySelector(`.evi-item[data-chunk="${CSS.escape(id)}"]`);
    if (evi) {
      evi.classList.add("open");
      evi.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  });
  return card;
}

/* ═══════════ SUBMIT / SSE ═══════════ */
async function submit() {
  if (state.running) { state.abort?.abort(); return; }
  const query = inputEl.value.trim();
  if (!query) return;

  inputEl.value = "";
  inputEl.style.height = "auto";
  welcomeEl.classList.add("hidden");

  const modes = state.compare ? [state.mode, state.modeB] : [state.mode];
  addUserMessage(query);
  const slots = addAssistantShell(modes);
  scrollToBottom();
  setRunning(true);

  const controller = new AbortController();
  state.abort = controller;

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        corpus: state.corpus,
        modes,
        top_k: state.topK,
        generate: state.generate,
      }),
      signal: controller.signal,
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        const line = part.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        let evt;
        try { evt = JSON.parse(line.slice(6)); } catch { continue; }
        handleEvent(evt, slots);
      }
    }
  } catch (err) {
    const aborted = err?.name === "AbortError";
    for (const mode of modes) {
      const slot = slots[mode];
      if (slot && slot.holder.querySelector(".run-status")) {
        slot.holder.innerHTML = "";
        const card = el("div", "answer-card");
        const box = el("div", "tab-panel active");
        const errEl = el("div", "answer-error");
        errEl.innerHTML = `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.5"/></svg>`;
        errEl.append(el("span", "", aborted ? "Đã dừng theo yêu cầu." : `Lỗi kết nối: ${err.message || err}`));
        box.append(errEl);
        card.append(box);
        slot.holder.append(card);
      }
    }
  } finally {
    setRunning(false);
    state.abort = null;
    scrollToBottom();
  }
}

function handleEvent(evt, slots) {
  if (evt.type === "status") {
    const slot = slots[evt.mode];
    if (slot && slot.holder.querySelector(".run-status")) {
      slot.holder.innerHTML = runStatusHtml(evt.message || "Đang xử lý…");
    }
  } else if (evt.type === "result") {
    const slot = slots[evt.mode];
    if (slot) {
      slot.holder.innerHTML = "";
      slot.holder.append(buildResultCard(evt.mode, evt.result || {}, slot.side));
      scrollToBottom();
    }
  } else if (evt.type === "error") {
    for (const slot of Object.values(slots)) {
      if (slot.holder.querySelector(".run-status")) {
        slot.holder.innerHTML = runStatusHtml(`Lỗi: ${evt.message}`);
      }
    }
  }
}

/* ═══════════ NEW CHAT ═══════════ */
$("#btn-new-chat").addEventListener("click", () => {
  state.abort?.abort();
  chatEl.innerHTML = "";
  welcomeEl.classList.remove("hidden");
  if (window.innerWidth <= 900) setSidebar(true);
  inputEl.focus();
});

/* ═══════════ INIT ═══════════ */
loadMeta().catch((err) => {
  statusEl.innerHTML = `<span class="status-dot" style="background:var(--critical)"></span>Không kết nối được server`;
  console.error(err);
});
inputEl.focus();
