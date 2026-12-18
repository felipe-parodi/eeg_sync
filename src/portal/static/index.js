// New-session page: step form, live checks, timeline preview, chunked upload.
const form = document.getElementById("upload-form");
const statusEl = document.getElementById("upload-status");
const progressEl = document.getElementById("upload-progress");
const CAMERAS = { camera_a: { label: "Video A", letter: "a" }, camera_b: { label: "Video B", letter: "b" } };
const TASK_COLORS = ["#0072b2", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#d55e00"];
const TIME_HINT = "Use seconds (90), M:SS (1:30) or H:MM:SS (1:01:30).";
const state = { videos: { camera_a: null, camera_b: null }, session: null, showAll: false };
let uploadInProgress = false;

// ---- Time helpers (mirror portal/jobs.py parse_timecode / format_clock) ----

function parseTime(raw) {
  const text = raw.trim();
  if (!text) return { error: "Time is empty." };
  const secRe = /^\d+(\.\d+)?$/, clkRe = /^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$/;
  if (text.startsWith("-") && (secRe.test(text.slice(1)) || clkRe.test(text.slice(1)))) {
    return { error: `"${text}" is negative. Times count from the start of the video.` };
  }
  if (secRe.test(text)) return { value: parseFloat(text) };
  const m = clkRe.exec(text);
  if (!m) return { error: `"${text}" is not a time. ${TIME_HINT}` };
  const s = parseFloat(m[3]), mins = parseInt(m[2], 10);
  if (s >= 60) return { error: `"${text}" has ${m[3].replace(/^0+(?=\d)/, "")} seconds. Seconds must be under 60.` };
  if (m[1] === undefined) return { value: mins * 60 + s };
  if (mins >= 60) return { error: `"${text}" has ${mins} minutes. Minutes must be under 60.` };
  return { value: parseInt(m[1], 10) * 3600 + mins * 60 + s };
}

function formatClock(totalSeconds) {
  const total = Math.round(totalSeconds * 10) / 10, whole = Math.floor(total);
  const frac = Math.round((total - whole) * 10) / 10;
  const h = Math.floor(whole / 3600), m = Math.floor((whole % 3600) / 60), s = whole % 60;
  const st = frac === 0 ? String(s).padStart(2, "0") : (s + frac).toFixed(1).padStart(4, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${st}` : `${m}:${st}`;
}

function formatLength(s) {
  if (s < 60) return `${Math.round(s * 10) / 10} s`;
  const m = Math.floor(s / 60), sec = Math.round(s - m * 60);
  return sec ? `${m} min ${sec} s` : `${m} min`;
}

function slug(v) {
  return v.trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
}

function splitTask(task, windows) {
  let frags = [[task.start, task.end]];
  for (const w of [...windows].sort((a, b) => a.start - b.start)) {
    const next = [];
    for (const [a, b] of frags) {
      const oa = Math.max(a, w.start), ob = Math.min(b, w.end);
      if (oa >= ob) { next.push([a, b]); continue; }
      if (oa - a >= 1e-9) next.push([a, oa]);
      if (b - ob >= 1e-9) next.push([ob, b]);
    }
    frags = next;
  }
  return frags.map(([start, end], i) => ({
    name: frags.length === 1 ? task.slug : `${task.slug}_part${i + 1}`,
    start, end, dropped: end - start < MIN_PART_S,
  }));
}

// ---- Rows -------------------------------------------------------------------

const fieldHtml = (label, cls, attrs = "") => {
  const id = `f${Math.random().toString(36).slice(2, 9)}`;
  return `<div class="row-field ${cls}-field"><label for="${id}">${label}</label><input id="${id}" class="${cls}" type="text" autocomplete="off" ${attrs}></div>`;
};

function addRow(list, values = {}) {
  const isTask = list.dataset.kind === "task";
  const row = document.createElement("div");
  row.className = "time-row";
  row.innerHTML = isTask
    ? fieldHtml("Task", "row-name", 'list="task-name-suggestions" placeholder="Name"') +
      fieldHtml("Start", "row-start", 'placeholder="M:SS"') + fieldHtml("End", "row-end", 'placeholder="M:SS"') +
      '<button type="button" class="button--quiet row-remove" aria-label="Remove this task">Remove</button><p class="field-error row-error" hidden></p><p class="field-note row-note" hidden></p>'
    : fieldHtml("Start", "row-start", 'placeholder="M:SS"') + fieldHtml("End", "row-end", 'placeholder="M:SS"') +
      fieldHtml("Reason", "row-reason", 'placeholder="Optional"') +
      '<button type="button" class="button--quiet row-remove" aria-label="Remove this window">Remove</button><p class="field-error row-error" hidden></p>';
  for (const [k, v] of Object.entries(values)) {
    const inp = row.querySelector(`.row-${k}`);
    if (inp) inp.value = v;
  }
  list.appendChild(row);
  return row;
}

const rowValues = (row) => {
  const g = (n) => (row.querySelector(`.row-${n}`) || { value: "" }).value;
  return { name: g("name"), start: g("start"), end: g("end"), reason: g("reason") };
};

function rowsFromText(list, text) {
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const p = line.split(",").map((s) => s.trim());
    addRow(list, list.dataset.kind === "task"
      ? { name: p[0] || "", start: p[1] || "", end: p[2] || "" }
      : { start: p[0] || "", end: p[1] || "", reason: p.slice(2).join(", ") });
  }
}

// ---- Checks -----------------------------------------------------------------

const videoHint = (end) => {
  const h = Math.floor(end / 3600), m = Math.floor((end % 3600) / 60);
  return h && end % 60 === 0 ? ` For ${h} minutes ${m} seconds, type ${h}:${String(m).padStart(2, "0")}.` : "";
};

function validateRange(startRaw, endRaw, errs) {
  const start = parseTime(startRaw), end = parseTime(endRaw);
  if (start.error) errs.push(`Start time: ${start.error}`);
  if (end.error) errs.push(`End time: ${end.error}`);
  if (!start.error && !end.error && end.value <= start.value) errs.push("The end must be after the start.");
  return { start, end };
}

function planCamera(cameraId) {
  const label = CAMERAS[cameraId].label, video = state.videos[cameraId];
  const plan = { tasks: [], windows: [], parts: [], errors: [] };
  const winRows = [...document.querySelectorAll(`#windows-${cameraId} .time-row`)];
  winRows.forEach((row, i) => {
    const v = rowValues(row), errs = [];
    if (v.start.trim() || v.end.trim() || v.reason.trim()) {
      const { start, end } = validateRange(v.start, v.end, errs);
      if (!errs.length) plan.windows.push({ row, start: start.value, end: end.value, text: v });
    }
    row.rowErrors = errs;
    row.errors = errs.map((e) => `${label} extra-person window ${i + 1}: ${e}`);
  });

  const seen = new Map();
  const taskRows = [...document.querySelectorAll(`#tasks-${cameraId} .time-row`)];
  taskRows.forEach((row) => {
    const v = rowValues(row), errs = [], notes = [];
    row.task = null;
    if (!(v.name.trim() || v.start.trim() || v.end.trim())) { row.rowErrors = []; row.rowNotes = []; return; }
    const name = v.name.trim(), safe = slug(name);
    if (!name) errs.push("Enter a task name.");
    else if (name.includes(",")) errs.push("Task names cannot contain commas.");
    else if (!safe) errs.push("Use at least one letter or number in the task name.");
    else if (seen.has(safe)) {
      const o = seen.get(safe);
      errs.push(o === name ? `Another ${label} task is also named "${name}". Give each task a different name.`
        : `"${o}" and "${name}" both become "${safe}" in file names. Give each task a different name.`);
    }
    if (safe) seen.set(safe, name);
    const { start, end } = validateRange(v.start, v.end, errs);
    if (!start.error && !end.error) {
      const len = end.value - start.value;
      if (len > 0 && len < MIN_PART_S) errs.push(`This task is only ${Math.round(len * 10) / 10} s long. Tasks must be at least ${MIN_PART_S} s.`);
      if (video && video.duration && end.value > video.duration + VIDEO_END_TOLERANCE_S) {
        errs.push(`Ends at ${formatClock(end.value)}, but ${label} is only ${formatClock(video.duration)} long.${videoHint(end.value)}`);
      }
    }
    row.rowErrors = errs;
    row.rowNotes = notes;
    if (!errs.length) {
      row.task = { row, name, slug: safe || "task", start: start.value, end: end.value, text: v };
      plan.tasks.push(row.task);
    }
  });

  const generated = new Map();
  plan.tasks.forEach((t, i) => {
    t.color = TASK_COLORS[i % TASK_COLORS.length];
    t.parts = splitTask(t, plan.windows);
    if (!t.parts.length) t.row.rowErrors.push("This task is entirely inside an extra-person window, so none of it can be analysed.");
    else if (t.parts.every((p) => p.dropped)) t.row.rowErrors.push(`Every piece left after the extra-person windows is shorter than ${MIN_PART_S} s.`);
    if (t.parts.length > 1) t.parts.forEach((p) => generated.set(p.name, t));
    t.parts.forEach((p) => plan.parts.push({ ...p, task: t }));
    for (let j = i + 1; j < plan.tasks.length; j += 1) {
      const o = plan.tasks[j];
      if (o.start < t.end && t.start < o.end) o.row.rowNotes.push(`Overlaps task "${t.name}". Both will be analysed, so these seconds count twice.`);
    }
  });
  plan.tasks.forEach((t) => {
    const owner = generated.get(t.slug);
    if (owner && owner !== t) t.row.rowErrors.push(`This name clashes with a piece of task "${owner.name}" (${t.slug}). Rename it.`);
  });
  taskRows.forEach((row) => {
    const v = rowValues(row);
    row.errors = (row.rowErrors || []).map((e) => `${label} task "${v.name.trim() || "(no name)"}": ${e}`);
  });
  [...taskRows, ...winRows].forEach((row) => plan.errors.push(...(row.errors || [])));
  if (video && !plan.tasks.length && !plan.errors.length) plan.errors.push(`Add at least one task for ${label}.`);
  return plan;
}

function showRowMessages(row) {
  const errEl = row.querySelector(".row-error"), noteEl = row.querySelector(".row-note");
  const errs = state.showAll || row.dataset.touched === "yes" ? row.rowErrors || [] : [];
  errEl.textContent = errs.join(" ");
  errEl.hidden = !errs.length;
  row.classList.toggle("has-error", errs.length > 0);
  if (noteEl) { noteEl.textContent = (row.rowNotes || []).join(" "); noteEl.hidden = !(row.rowNotes || []).length; }
}

function sessionErrors() {
  const id = document.getElementById("session_id").value.trim(), box = document.getElementById("session-exists");
  const replace = document.getElementById("replace_existing"), info = state.session, errs = [];
  box.hidden = !(info && info.valid && info.exists && !info.active_job);
  if (!box.hidden) document.getElementById("session-exists-text").textContent = `Session "${info.session_id}" already has results. Starting again under the same ID would mix old and new results.`;
  if (!id) errs.push("Enter a session ID.");
  else if (info && !info.valid) errs.push(info.message);
  else if (info && info.active_job) errs.push(`Session "${info.session_id}" is already being processed. Wait for that job to finish, or choose a new session ID.`);
  else if (info && info.exists && !replace.checked) errs.push(`Session "${info.session_id}" already has results. Tick "Replace the earlier results" or choose a new session ID.`);
  return errs;
}

const setFieldError = (id, errs, visible) => {
  const el = document.getElementById(id);
  el.textContent = visible ? errs.join(" ") : "";
  el.hidden = !(visible && errs.length);
};

// ---- Timeline, review & whole-form check ------------------------------------

const escapeHtml = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function renderTimeline(cameraId, plan) {
  const box = document.getElementById(`timeline-${cameraId}`), label = CAMERAS[cameraId].label, video = state.videos[cameraId];
  if (!plan.tasks.length) { box.innerHTML = `<p class="muted">The ${label} timeline appears here once a task has a start and an end.</p>`; return; }
  const last = Math.max(...plan.tasks.map((t) => t.end), ...plan.windows.map((w) => w.end));
  const len = video && video.duration ? Math.max(video.duration, last) : last * 1.05;
  const pct = (t) => `${((t / len) * 100).toFixed(3)}%`, w = (a, b) => `${(((b - a) / len) * 100).toFixed(3)}%`;
  let bars = plan.parts.map((p) => `<div class="${p.dropped ? "tl-part tl-part--dropped" : "tl-part"}" style="left:${pct(p.start)};width:${w(p.start, p.end)};${p.dropped ? "" : `background:${p.task.color};`}" title="${escapeHtml(p.name)}"></div>`).join("");
  bars += plan.windows.map((win) => `<div class="tl-window" style="left:${pct(win.start)};width:${w(win.start, Math.min(win.end, len))}" title="Extra-person window"></div>`).join("");
  if (video && video.duration && last > video.duration) bars += `<div class="tl-past" style="left:${pct(video.duration)};width:${w(video.duration, len)}" title="After the end of the video"></div>`;
  const endLabel = video && video.duration ? `${formatClock(video.duration)} (video end)` : `${formatClock(len)} (video length not known yet)`;
  const items = plan.parts.map((p) => {
    const span = `${formatClock(p.start)} to ${formatClock(p.end)} (${formatLength(p.end - p.start)})`;
    return p.dropped
      ? `<li class="tl-item tl-item--dropped"><span class="tl-swatch tl-swatch--dropped" aria-hidden="true"></span><span><strong>${escapeHtml(p.name)}</strong> ${span}. Skipped, shorter than ${MIN_PART_S} s.</span></li>`
      : `<li class="tl-item"><span class="tl-swatch" style="background:${p.task.color}" aria-hidden="true"></span><span><strong>${escapeHtml(p.name)}</strong> ${span}</span></li>`;
  }).join("");
  const splitNote = plan.tasks.some((t) => t.parts.length > 1)
    ? '<p class="muted">A task cut by an extra-person window is measured in pieces (_part1, _part2, ...). The pieces are joined back together in the task summary.</p>' : "";
  box.innerHTML = `<div class="tl-track" role="img" aria-label="${label} timeline: ${plan.parts.length} pieces, ${plan.windows.length} extra-person windows">${bars}</div>` +
    `<div class="tl-axis"><span>0:00</span><span>${endLabel}</span></div>` +
    `<div class="tl-legend"><span><span class="tl-swatch tl-swatch--window" aria-hidden="true"></span>Extra-person window (removed)</span><span><span class="tl-swatch tl-swatch--dropped" aria-hidden="true"></span>Too short, skipped</span></div>` +
    `<ul class="tl-list">${items}</ul>${splitNote}`;
}

function writeTextMirrors(plans) {
  for (const [cam, info] of Object.entries(CAMERAS)) {
    const has = Boolean(state.videos[cam]);
    const tLines = has ? [...document.querySelectorAll(`#tasks-${cam} .time-row`)].map(rowValues).filter((v) => v.name.trim() || v.start.trim() || v.end.trim()).map((v) => `${v.name.trim()},${v.start.trim()},${v.end.trim()}`) : [];
    const wLines = has ? plans[cam].windows.map((w) => `${w.text.start.trim()},${w.text.end.trim()},${w.text.reason.trim()}`) : [];
    document.getElementById(`blocks_text_${info.letter}`).value = tLines.join("\n");
    document.getElementById(`exclusions_text_${info.letter}`).value = wLines.join("\n");
  }
}

function renderReview(plans) {
  const info = state.session, id = document.getElementById("session_id").value.trim();
  let html = `<dt>Session</dt><dd>${id ? escapeHtml(info?.session_id || id) : "Not entered yet"}${info?.exists && document.getElementById("replace_existing").checked ? " (earlier results will be archived)" : ""}</dd>`;
  for (const [cam, meta] of Object.entries(CAMERAS)) {
    const v = state.videos[cam];
    if (!v) { html += `<dt>${meta.label}</dt><dd>Not used</dd>`; continue; }
    const p = plans[cam], kept = p.parts.filter((x) => !x.dropped), dropped = p.parts.length - kept.length;
    const total = kept.reduce((s, x) => s + x.end - x.start, 0);
    const pl = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
    html += `<dt>${meta.label}</dt><dd>${escapeHtml(v.name)}${v.duration ? ` (${formatClock(v.duration)} long)` : " (length could not be read in the browser; the server checks it after upload)"}. ${pl(p.tasks.length, "task")}, ${pl(kept.length, "piece")} to analyse, ${formatLength(total)} in total${dropped ? `, ${pl(dropped, "short piece")} skipped` : ""}.</dd>`;
  }
  document.getElementById("review").innerHTML = html + `<dt>Gaze</dt><dd>${form.include_gaze.checked ? "Yes" : "No"}</dd>`;
}

function checkForm() {
  const plans = {}, errors = [];
  const sErrs = sessionErrors();
  setFieldError("session_id-error", sErrs, state.showAll || document.getElementById("session_id").dataset.touched === "yes");
  errors.push(...sErrs);
  const vErrs = state.videos.camera_a || state.videos.camera_b ? [] : ["Choose at least one video."];
  setFieldError("videos-error", vErrs, state.showAll);
  errors.push(...vErrs);
  for (const cam of Object.keys(CAMERAS)) {
    const plan = (plans[cam] = planCamera(cam)), has = Boolean(state.videos[cam]);
    document.querySelectorAll(`#tasks-${cam} .time-row, #windows-${cam} .time-row`).forEach(showRowMessages);
    document.querySelector(`[data-no-video="${cam}"]`).hidden = has;
    const need = `Add at least one task for ${CAMERAS[cam].label}.`;
    setFieldError(`tasks-${cam}-error`, plan.errors.includes(need) ? [need] : [], state.showAll);
    if (has) errors.push(...plan.errors);
    renderTimeline(cam, plan);
  }
  writeTextMirrors(plans);
  renderReview(plans);
  document.getElementById("form-errors-list").innerHTML = errors.map((e) => `<li>${escapeHtml(e)}</li>`).join("");
  document.getElementById("form-errors").hidden = !(state.showAll && errors.length);
  return errors;
}

// ---- Session ID lookup & videos ---------------------------------------------

let sessionTimer = null;
async function lookUpSession() {
  const value = document.getElementById("session_id").value.trim();
  if (!value) { state.session = null; checkForm(); return; }
  try {
    const res = await fetch(`/sessions/${encodeURIComponent(value)}/exists`, { headers: { Accept: "application/json" }, credentials: "same-origin" });
    if (document.getElementById("session_id").value.trim() !== value) return;
    state.session = res.ok && !res.redirected ? await res.json() : null;
  } catch (e) { state.session = null; }
  checkForm();
}

function readDuration(file) {
  return new Promise((resolve) => {
    const probe = document.createElement("video"), url = URL.createObjectURL(file);
    const done = (v) => { URL.revokeObjectURL(url); resolve(Number.isFinite(v) && v > 0 ? v : null); };
    probe.preload = "metadata"; probe.muted = true;
    probe.addEventListener("loadedmetadata", () => done(probe.duration));
    probe.addEventListener("error", () => done(null));
    setTimeout(() => done(null), 15000);
    probe.src = url;
  });
}

async function setVideoFile(input) {
  const cam = input.id === "video_a" ? "camera_a" : "camera_b", file = input.files[0];
  const nameEl = document.getElementById(`${input.id}_selected`), durEl = document.getElementById(`${input.id}_duration`);
  if (!file) { state.videos[cam] = null; nameEl.textContent = "No file selected"; durEl.textContent = ""; checkForm(); return; }
  nameEl.textContent = file.name; durEl.textContent = "Reading the video length...";
  state.videos[cam] = { name: file.name, size: file.size, duration: null };
  checkForm();
  const dur = await readDuration(file);
  if (input.files[0] !== file) return;
  state.videos[cam].duration = dur;
  durEl.textContent = dur ? `Length ${formatClock(dur)}` : "This browser could not read the length. The server checks it after upload.";
  checkForm();
}

document.querySelectorAll(".file-drop-zone").forEach((zone) => {
  const inp = document.getElementById(zone.dataset.fileInput);
  inp.addEventListener("change", () => setVideoFile(inp));
  zone.addEventListener("click", () => inp.click());
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inp.click(); } });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault(); zone.classList.remove("dragover");
    if (!e.dataTransfer.files.length) return;
    const dt = new DataTransfer(); dt.items.add(e.dataTransfer.files[0]); inp.files = dt.files;
    setVideoFile(inp);
  });
});

document.querySelectorAll(".row-list").forEach((list) => {
  const l = CAMERAS[list.dataset.camera].letter;
  rowsFromText(list, document.getElementById(list.dataset.kind === "task" ? `blocks_text_${l}` : `exclusions_text_${l}`).value);
  if (list.dataset.kind === "task" && !list.children.length) addRow(list);
  list.addEventListener("input", checkForm);
  list.addEventListener("focusout", (e) => { const r = e.target.closest(".time-row"); if (r && e.target.value.trim()) r.dataset.touched = "yes"; checkForm(); });
  list.addEventListener("click", (e) => { if (e.target.classList.contains("row-remove")) { e.target.closest(".time-row").remove(); checkForm(); } });
});

document.querySelectorAll("[data-add-row]").forEach((btn) => btn.addEventListener("click", () => {
  addRow(document.getElementById(btn.dataset.addRow)).querySelector("input").focus();
  checkForm();
}));

document.getElementById("copy-tasks-a-to-b").addEventListener("click", () => {
  const src = [...document.querySelectorAll("#tasks-camera_a .time-row")].map(rowValues).filter((v) => v.name.trim() || v.start.trim() || v.end.trim());
  const target = document.getElementById("tasks-camera_b"), status = document.getElementById("copy-status");
  if (!src.length) { status.textContent = "Video A has no tasks to copy yet."; return; }
  const hasB = [...target.querySelectorAll(".time-row")].some((r) => Object.values(rowValues(r)).some((v) => v.trim()));
  if (hasB && !window.confirm("Replace the Video B tasks with a copy of the Video A tasks?")) return;
  target.innerHTML = "";
  src.forEach((v) => addRow(target, { name: v.name, start: v.start, end: v.end }));
  status.textContent = `Copied ${src.length} task${src.length === 1 ? "" : "s"}. Now change each time to match Video B's clock.`;
  target.querySelector(".row-start").focus();
  checkForm();
});

const sessionInput = document.getElementById("session_id");
sessionInput.addEventListener("input", () => {
  state.session = null; // Clear stale result during debounce.
  clearTimeout(sessionTimer);
  sessionTimer = setTimeout(lookUpSession, 400);
  checkForm();
});
sessionInput.addEventListener("blur", () => { if (sessionInput.value.trim()) sessionInput.dataset.touched = "yes"; checkForm(); });
document.getElementById("replace_existing").addEventListener("change", checkForm);
form.include_gaze.addEventListener("change", checkForm);

// ---- Chunked upload with retry & abort --------------------------------------

const formatBytes = (b) => b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(2)} GB` : `${(b / 1024 ** 2).toFixed(1)} MB`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function postFormData(url, formData) {
  const res = await fetch(url, { method: "POST", body: formData, headers: { "X-CSRF-Token": CSRF_TOKEN, Accept: "application/json" }, credentials: "same-origin" });
  if (Portal.authExpired(res)) throw new Error(Portal.RELOGIN_MSG);
  if (!res.ok) throw new Error(Portal.errorText(await res.text(), res.status));
  return await res.json();
}

function sendChunkOnce(url, formData, onProgress, uploadState) {
  return new Promise((resolve, reject) => {
    const req = new XMLHttpRequest();
    uploadState.xhrs.add(req);
    const done = () => uploadState.xhrs.delete(req);
    req.open("POST", url);
    req.withCredentials = true;
    req.setRequestHeader("X-CSRF-Token", CSRF_TOKEN);
    req.setRequestHeader("Accept", "application/json");
    req.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded); };
    req.onload = () => {
      done();
      if (req.status >= 200 && req.status < 300) { resolve(JSON.parse(req.responseText)); return; }
      const err = new Error(req.status === 401 ? Portal.RELOGIN_MSG : Portal.errorText(req.responseText, req.status));
      err.retryable = req.status === 408 || req.status === 429 || req.status >= 500;
      reject(err);
    };
    req.onerror = () => { done(); const err = new Error("The connection dropped during the upload."); err.retryable = true; reject(err); };
    req.onabort = () => { done(); reject(new Error("Upload cancelled.")); };
    req.send(formData);
  });
}

function updateProgress(cam, label, num, total, camBytes, u) {
  u[cam] = camBytes;
  const vis = u.camera_a + u.camera_b;
  progressEl.value = Math.round((vis / u.totalBytes) * 100);
  statusEl.textContent = `${label}: uploading part ${num} of ${total} (${formatBytes(vis)} of ${formatBytes(u.totalBytes)} total). Keep this tab open.`;
}

async function uploadCamera(jobId, cam, file, u) {
  const total = Math.max(1, Math.ceil(file.size / CHUNK_SIZE)), label = CAMERAS[cam].label;
  let uploaded = 0;
  for (let i = 0; i < total; i += 1) {
    if (u.aborted) return;
    const chunk = file.slice(i * CHUNK_SIZE, Math.min(file.size, (i + 1) * CHUNK_SIZE));
    for (let attempt = 0; ; attempt += 1) {
      if (u.aborted) return;
      const fd = new FormData();
      fd.append("camera_id", cam); fd.append("chunk_index", String(i));
      fd.append("total_chunks", String(total)); fd.append("chunk", chunk, file.name);
      try {
        await sendChunkOnce(`/uploads/${jobId}/chunk`, fd, (loaded) => updateProgress(cam, label, i + 1, total, uploaded + loaded, u), u);
        break;
      } catch (err) {
        if (!err.retryable || attempt >= 2 || u.aborted) {
          u.aborted = true;
          u.xhrs.forEach((x) => x.abort());
          throw err;
        }
        statusEl.textContent = `${label}: connection hiccup on part ${i + 1} of ${total}, retrying (${attempt + 2}/3)...`;
        await sleep(1000 * (attempt + 1));
      }
    }
    uploaded += chunk.size;
    updateProgress(cam, label, i + 1, total, uploaded, u);
  }
}

window.addEventListener("beforeunload", (e) => { if (!uploadInProgress) return; e.preventDefault(); e.returnValue = ""; });

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  state.showAll = true;
  if (checkForm().length) { document.getElementById("form-errors").focus(); return; }
  const btn = document.getElementById("submit-button");
  btn.disabled = true; btn.textContent = "Uploading...";
  uploadInProgress = true; document.title = "Uploading videos";
  progressEl.style.display = "block"; progressEl.value = 0;
  let startedJobId = null;
  try {
    const videoA = document.getElementById("video_a").files[0], videoB = document.getElementById("video_b").files[0];
    const initData = new FormData(form);
    initData.append("video_a_name", videoA ? videoA.name : ""); initData.append("video_b_name", videoB ? videoB.name : "");
    initData.append("video_a_size", videoA ? String(videoA.size) : "0"); initData.append("video_b_size", videoB ? String(videoB.size) : "0");
    initData.delete("video_a"); initData.delete("video_b");
    statusEl.textContent = "Checking the form on the server.";
    const init = await postFormData("/uploads/init", initData);
    startedJobId = init.job_id;
    const u = { camera_a: 0, camera_b: 0, totalBytes: (videoA?.size || 0) + (videoB?.size || 0), aborted: false, xhrs: new Set() };
    await Promise.all([videoA && uploadCamera(init.job_id, "camera_a", videoA, u), videoB && uploadCamera(init.job_id, "camera_b", videoB, u)].filter(Boolean));
    statusEl.textContent = "Upload complete. Checking the videos and starting the job.";
    document.title = "Processing queued";
    const finish = await postFormData(`/uploads/${init.job_id}/finish`, new FormData());
    startedJobId = null; uploadInProgress = false;
    window.location.href = finish.status_url;
  } catch (err) {
    if (startedJobId) {
      fetch(`/uploads/${startedJobId}/abort`, { method: "POST", headers: { "X-CSRF-Token": CSRF_TOKEN, Accept: "application/json" }, credentials: "same-origin" }).catch(() => {});
    }
    statusEl.textContent = `Could not start: ${err.message}`;
    btn.disabled = false; btn.textContent = "Start processing";
    uploadInProgress = false; document.title = "New session";
  }
});

window.portalForm = {
  setVideo(cam, name, dur) {
    state.videos[cam] = { name, size: 1, duration: dur };
    const l = CAMERAS[cam].letter;
    document.getElementById(`video_${l}_selected`).textContent = name;
    document.getElementById(`video_${l}_duration`).textContent = dur ? `Length ${formatClock(dur)}` : "";
    checkForm();
  },
  setSession(info) { state.session = info; checkForm(); },
  showAllErrors() { state.showAll = true; return checkForm(); },
  parseTime, splitTask,
};

checkForm();
