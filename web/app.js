// DronePano web UI
(() => {
  const $ = (s) => document.querySelector(s);
  const el = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k.nodeType ? k : document.createTextNode(k));
    return e;
  };
  const api = async (path, body) => {
    const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || `${r.status} ${r.statusText}`);
    return j;
  };
  const fmtTime = (s) => {
    if (s == null || !isFinite(s)) return "–";
    s = Math.round(s);
    return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  };
  const fmtBytes = (b) => b > 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : `${(b / 2 ** 20).toFixed(0)} MB`;
  const STAGE_LABEL = { load: "Reading files", develop: "Developing RAW", align: "Aligning frames", photometric: "Matching exposure",
    seams: "Finding seams", blend: "Blending", encode: "Writing file" };

  const state = { sys: null, browse: null, folder: null, info: null, outEdited: false, jobs: [], viewer: null };
  const isMac = () => state.sys && state.sys.platform === "darwin";

  // ------------------------------------------------------------------ system
  async function loadSystem() {
    state.sys = await api("/api/system");
    $("#version").textContent = "v" + state.sys.version;
    renderSys();
    buildSizeOptions();
    applyOptions(Object.assign({}, state.sys.defaults, state.sys.settings.options || {}));
  }
  function renderSys() {
    const s = state.sys;
    $("#sysinfo").replaceChildren(
      el("span", { class: "pill" }, `${s.ram_gb} GB RAM`),
      el("span", { class: "pill", title: s.cpu }, `${s.cpus} threads`),
      el("span", { class: "pill", title: s.cache_dir }, `cache ${s.cache_gb.toFixed(1)} GB`,
        el("button", { onclick: clearCache, title: "Delete developed RAW frames kept for quick re-renders" }, "clear")),
    );
  }
  async function clearCache() {
    if (!confirm("Delete cached RAW developments? Re-rendering a panorama will need to re-develop its RAW files.")) return;
    try { const r = await api("/api/cache/clear", {}); state.sys.cache_gb = r.cache_gb; renderSys(); }
    catch (e) { alert(e.message); }
  }

  // ------------------------------------------------------------------ output options
  const SIZES = [0, 16384, 12288, 8192, 6144, 4096];
  function estGB(w) { const s = state.sys; return s.base_memory_gb + w * (w / 2) * s.bytes_per_pixel / 2 ** 30; }
  function buildSizeOptions() {
    const sel = $("#opt-size"); sel.replaceChildren();
    const rec = state.sys.recommended_width;
    for (const w of SIZES) {
      const label = w === 0 ? "Full resolution (≈ 17,700 × 8,850)" : `${w.toLocaleString()} × ${(w / 2).toLocaleString()}`;
      const tag = (w === 0 ? 17664 : w) <= rec ? "" : "  — needs more RAM";
      sel.append(el("option", { value: w }, label + tag));
    }
    sel.append(el("option", { value: "custom" }, "Custom…"));
  }
  function currentWidth() {
    const v = $("#opt-size").value;
    if (v === "custom") return parseInt($("#opt-width").value) || 8192;
    return parseInt(v) || 0;
  }
  function updateMemNote() {
    const w = currentWidth() || 17664;
    const gb = estGB(w), ram = state.sys.ram_gb;
    const n = $("#mem-note");
    const mp = (w * w / 2 / 1e6).toFixed(0);
    const fmt = $("#opt-fmt").value;
    const bytes = w * w / 2 * 3 * (getDepth() === 16 && fmt !== "jpeg" ? 2 : 1);
    n.textContent = `${mp} MP · about ${fmtBytes(bytes * (fmt === "dng" ? 1 : 0.85))} file · needs ≈ ${gb.toFixed(1)} GB RAM`;
    n.className = "mem-note " + (gb < ram * 0.65 ? "ok" : gb < ram * 0.9 ? "warn" : "bad");
    if (gb >= ram * 0.9) n.textContent += ` — more than this computer has comfortably (${ram} GB); it will be very slow or fail`;
    else if (gb >= ram * 0.65) n.textContent += " — close other apps while rendering";
  }
  function getDepth() { const b = $("#opt-depth .on"); return b ? parseInt(b.dataset.v) : 16; }
  function setDepth(v) { for (const b of $("#opt-depth").children) b.classList.toggle("on", parseInt(b.dataset.v) === v); }
  function syncFmt() {
    const fmt = $("#opt-fmt").value;
    $("#opt-depth [data-v='16']").disabled = fmt === "jpeg";
    $("#opt-depth [data-v='8']").disabled = fmt === "dng";
    if (fmt === "jpeg") setDepth(8);
    if (fmt === "dng") setDepth(16);
  }
  function applyOptions(o) {
    if (o.width && !SIZES.includes(o.width)) { $("#opt-size").value = "custom"; $("#opt-width").value = o.width; }
    else $("#opt-size").value = String(o.width || (state.sys.recommended_width >= 17408 ? 0 : SIZES.find((w) => w && w <= state.sys.recommended_width) || 8192));
    $("#custom-width-row").classList.toggle("hidden", $("#opt-size").value !== "custom");
    $("#opt-fmt").value = o.fmt || "tiff";
    setDepth(o.bit_depth || 16);
    syncFmt();
    $("#opt-heading").value = String(Math.round(o.heading || 0) % 360);
    if (!$("#opt-heading").value) $("#opt-heading").value = "0";
    $("#opt-interp").value = o.interpolation || "bicubic";
    $("#opt-sky").value = ["blend", "solid"].includes(o.missing_sky) ? o.missing_sky : "black";
    $("#opt-levels").value = String(o.levels || 7);
    $("#opt-exposure").value = ["auto", "exif", "overlap", "none"].includes(o.exposure) ? o.exposure : "auto";
    $("#opt-highlights").value = o.highlights || "auto";
    $("#opt-ev").value = o.ev || 0; $("#ev-out").textContent = `${(+$("#opt-ev").value).toFixed(1)} EV`;
    updateMemNote();
  }
  function gatherOptions() {
    return {
      width: currentWidth() || null,
      fmt: $("#opt-fmt").value,
      bit_depth: getDepth(),
      heading: parseFloat($("#opt-heading").value) || 0,
      interpolation: $("#opt-interp").value,
      missing_sky: $("#opt-sky").value,
      levels: parseInt($("#opt-levels").value),
      exposure: $("#opt-exposure").value,
      highlights: $("#opt-highlights").value,
      ev: parseFloat($("#opt-ev").value) || 0,
    };
  }
  async function refreshOutPath() {
    if (!state.folder) return;
    if (!state.outEdited) {
      const r = await api(`/api/output_path?folder=${encodeURIComponent(state.folder)}&fmt=${$("#opt-fmt").value}&bit_depth=${getDepth()}&width=${currentWidth() || ""}`);
      $("#out-path").value = r.path;
    }
    checkOutPath();
  }
  let outTimer;
  function checkOutPath() {
    clearTimeout(outTimer);
    outTimer = setTimeout(async () => {
      const p = $("#out-path").value.trim();
      const w = $("#out-warn");
      if (!p) { w.classList.add("hidden"); return; }
      const r = await api(`/api/exists?path=${encodeURIComponent(p)}`);
      if (!r.dir_ok) { w.textContent = "That folder doesn't exist or isn't writable."; w.className = "note bad"; }
      else if (r.exists) { w.textContent = "A file with this name exists and will be replaced."; w.className = "note warn"; }
      else w.className = "note hidden";
    }, 250);
  }
  function bindOptions() {
    $("#opt-size").addEventListener("change", () => { $("#custom-width-row").classList.toggle("hidden", $("#opt-size").value !== "custom"); updateMemNote(); refreshOutPath(); });
    $("#opt-width").addEventListener("input", () => { updateMemNote(); refreshOutPath(); });
    $("#opt-fmt").addEventListener("change", () => { syncFmt(); updateMemNote(); refreshOutPath(); });
    $("#opt-depth").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b || b.disabled) return; setDepth(parseInt(b.dataset.v)); updateMemNote(); refreshOutPath(); });
    $("#opt-ev").addEventListener("input", () => { $("#ev-out").textContent = `${(+$("#opt-ev").value).toFixed(1)} EV`; });
    $("#out-path").addEventListener("input", () => { state.outEdited = true; checkOutPath(); });
    $("#btn-stitch").addEventListener("click", () => submit([state.folder]));
  }

  // ------------------------------------------------------------------ folder browser
  const FOLDER_SVG = () => { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("width", "16"); s.setAttribute("height", "16"); s.innerHTML = '<path fill="currentColor" d="M3 6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'; return s; };
  async function browse(path) {
    let r;
    try { r = await api("/api/browse" + (path ? `?path=${encodeURIComponent(path)}` : "")); }
    catch (e) { alert(e.message); return; }
    state.browse = r;
    $("#path-input").value = r.path;
    const roots = $("#roots"); roots.replaceChildren(el("option", { value: "" }, "⌂"));
    for (const x of r.roots) roots.append(el("option", { value: x.path }, x.name));
    const list = $("#folder-list"); list.replaceChildren();
    if (!r.dirs.length) list.append(el("div", { class: "folder muted" }, "No sub-folders"));
    for (const d of r.dirs) {
      const row = el("div", { class: "folder" + (d.dng_count ? " has-dng" : "") + (d.path === state.folder ? " selected" : ""), role: "option", tabindex: 0, title: d.path },
        FOLDER_SVG(), el("span", { class: "name" }, d.name), d.dng_count ? el("span", { class: "badge" }, `${d.dng_count} DNG`) : null);
      row.addEventListener("click", async () => {  // open it; auto-select folders that look like a pano set
        await browse(d.path);
        if (d.dng_count >= 10) selectFolder(d.path);
      });
      row.addEventListener("keydown", (e) => { if (e.key === "Enter") row.click(); });
      list.append(row);
    }
    renderFolderActions();
  }
  function renderFolderActions() {
    const r = state.browse; if (!r) return;
    const acts = $("#folder-actions"); acts.replaceChildren();
    if (r.dng_count >= 2 && r.path !== state.folder) acts.append(el("button", { class: "secondary small", onclick: () => selectFolder(r.path) }, `Use this folder (${r.dng_count} DNG)`));
    else if (r.dng_count >= 2) acts.append(el("span", { class: "muted", style: "font-size:12px" }, `✓ Selected · ${r.dng_count} DNG files`));
    const panoDirs = r.dirs.filter((d) => d.dng_count >= 2);
    if (panoDirs.length >= 2) acts.append(el("button", { class: "secondary small", onclick: () => queueAll(panoDirs) }, `Stitch all ${panoDirs.length} panoramas here`));
  }
  async function queueAll(dirs) {
    if (!confirm(`Queue ${dirs.length} panoramas with the current output settings?\nEach is saved inside its own folder.`)) return;
    await submit(dirs.map((d) => d.path), true);
  }
  function bindBrowser() {
    $("#btn-up").addEventListener("click", () => state.browse && state.browse.parent && browse(state.browse.parent));
    $("#path-input").addEventListener("keydown", (e) => { if (e.key === "Enter") browse($("#path-input").value.trim()); });
    $("#roots").addEventListener("change", (e) => { if (e.target.value) browse(e.target.value); e.target.value = ""; });
  }

  // ------------------------------------------------------------------ selection
  async function selectFolder(path) {
    state.folder = path; state.outEdited = false;
    for (const f of document.querySelectorAll(".folder")) f.classList.toggle("selected", f.title === path);
    renderFolderActions();
    $("#selection-empty").classList.add("hidden");
    $("#selection").classList.remove("hidden");
    $("#sel-name").textContent = path.split(/[\\/]/).filter(Boolean).pop();
    $("#sel-chips").replaceChildren(el("span", { class: "chip" }, "reading…"));
    $("#sel-warnings").replaceChildren(); $("#shotmap").replaceChildren();
    let info;
    try { info = await api(`/api/inspect?path=${encodeURIComponent(path)}`); }
    catch (e) { $("#sel-chips").replaceChildren(el("span", { class: "chip warn" }, e.message)); return; }
    if (state.folder !== path) return;
    state.info = info;
    renderSelection(info);
    await refreshOutPath();
    updateStitchButton();
  }
  function renderSelection(info) {
    const chips = [el("span", { class: "chip" }, `${info.n_frames} frames`)];
    if (info.models) chips.push(el("span", { class: "chip" }, info.models.join(", ")));
    if (info.ev_spread != null) chips.push(el("span", { class: "chip " + (info.exposure_varied ? "warn" : "ok") },
      info.exposure_varied ? `variable exposure (${info.ev_spread.toFixed(1)} EV spread)` : "locked exposure"));
    if (info.pitch_range) chips.push(el("span", { class: "chip" }, `pitch ${Math.round(info.pitch_range[0])}° … +${Math.round(info.pitch_range[1])}°`));
    if (info.note) chips.push(el("span", { class: "chip warn" }, info.note));
    $("#sel-chips").replaceChildren(...chips);
    $("#sel-warnings").replaceChildren(...info.warnings.map((w) => el("div", { class: "note " + (info.ok ? "warn" : "bad") }, w)));
    const map = $("#shotmap"); map.replaceChildren();
    map.append(el("span", { class: "lbl", style: "top:3%" }, "sky"), el("span", { class: "lbl", style: "top:47%" }, "horizon"),
      el("span", { class: "lbl", style: "top:97%" }, "ground"));
    for (const f of info.frames.filter((x) => x.ok)) {
      let yaw = ((f.yaw + 180) % 360 + 360) % 360 - 180;
      const x = (yaw + 180) / 360 * 100, y = (90 - Math.max(-84, Math.min(84, f.pitch))) / 180 * 100;
      const img = el("img", { loading: "lazy", alt: f.name, src: `/api/thumb?folder=${encodeURIComponent(info.folder)}&name=${encodeURIComponent(f.name)}` });
      const exp = f.exposure_time ? `1/${Math.round(1 / f.exposure_time)}s ISO${f.iso}` : "";
      map.append(el("div", { class: "frame", style: `left:${x}%;top:${y}%`, title: `${f.name}\nyaw ${f.yaw.toFixed(1)}°, pitch ${f.pitch.toFixed(1)}°\n${exp}` },
        img, el("span", {}, f.name.replace(/\D/g, "").slice(-2))));
    }
  }
  function updateStitchButton() {
    const ok = state.info && state.info.ok;
    $("#btn-stitch").disabled = !ok;
    $("#stitch-hint").textContent = !state.folder ? "Choose a folder with DNG files first."
      : ok ? "The panorama is saved where shown above. You can queue more folders while one renders."
        : "This folder can't be stitched — see the warnings.";
  }

  // ------------------------------------------------------------------ jobs
  async function submit(folders, batch = false) {
    const options = gatherOptions();
    for (const folder of folders) {
      const body = { folder, options };
      if (!batch && folder === state.folder) body.out_path = $("#out-path").value.trim();
      try { await api("/api/jobs", body); }
      catch (e) { alert(`${folder}\n${e.message}`); }
    }
  }
  function connectEvents() {
    const es = new EventSource("/api/events");
    es.onmessage = (e) => { const d = JSON.parse(e.data); state.jobs = d.jobs; renderJobs(); };
    es.onerror = () => { $("#jobs-empty") && ($("#jobs-empty").textContent = "Lost connection to the DronePano server — is it still running?"); };
  }
  const jobEls = new Map();
  function renderJobs() {
    const box = $("#jobs");
    const jobs = [...state.jobs].reverse();
    if (!jobs.length) { box.replaceChildren(el("p", { class: "muted", id: "jobs-empty" }, "No jobs yet.")); jobEls.clear(); return; }
    const seen = new Set();
    let prev = null;
    for (const j of jobs) {
      seen.add(j.id);
      let node = jobEls.get(j.id);
      const sig = j.status + (j.result ? "r" : "");
      if (!node || node.dataset.sig !== sig) {
        const fresh = buildJob(j); fresh.dataset.sig = sig;
        if (node) node.replaceWith(fresh); jobEls.set(j.id, fresh); node = fresh;
      }
      updateJob(node, j);
      if (prev ? prev.nextSibling !== node : box.firstChild !== node) prev ? prev.after(node) : box.prepend(node);
      prev = node;
    }
    for (const [id, n] of jobEls) if (!seen.has(id)) { n.remove(); jobEls.delete(id); }
    const empty = $("#jobs-empty"); if (empty) empty.remove();
    const nDone = jobs.filter((j) => ["done", "error", "cancelled"].includes(j.status)).length;
    if (state.sys && nDone !== state.nDone) {  // refresh cache size only when a job finishes
      state.nDone = nDone;
      api("/api/system").then((s) => { state.sys.cache_gb = s.cache_gb; renderSys(); }).catch(() => {});
    }
  }
  function buildJob(j) {
    const o = j.options;
    const sizeTxt = o.width ? `${o.width}×${o.width / 2}` : "full size";
    const n = el("div", { class: "job" },
      el("div", { class: "job-head" },
        el("div", { style: "min-width:0" },
          el("div", { class: "job-title" }, j.name),
          el("div", { class: "job-sub", title: j.out_path }, `${sizeTxt} · ${o.fmt === "jpeg" ? "JPEG" : o.fmt === "dng" ? "16-bit DNG" : o.bit_depth + "-bit TIFF"} → ${j.out_path}`)),
        el("span", { class: "status " + j.status }, j.status)),
    );
    if (j.status === "running" || j.status === "queued") {
      n.append(el("div", { class: "bar" }, el("div", { class: "fill" })),
        el("div", { class: "job-meta" }, el("span", { class: "stage" }), el("span", { class: "eta" })),
        el("div", { class: "job-log" }),
        el("div", { class: "job-actions" }, el("button", { class: "ghost small", onclick: () => api(`/api/jobs/${j.id}/cancel`, {}) }, "Cancel")));
    } else if (j.status === "done" && j.result) {
      const r = j.result;
      const thumb = el("div", { class: "thumb", title: "Open 360° preview", onclick: () => openViewer(j) },
        el("img", { src: `/api/jobs/${j.id}/preview?t=${j.finished}`, alt: "Panorama preview" }), el("span", { class: "play" }, "360° view"));
      const total = Object.values(r.timings || {}).reduce((a, b) => a + b, 0);
      const stats = el("dl", { class: "stats" },
        el("dt", {}, "Size"), el("dd", {}, `${r.size[0].toLocaleString()} × ${r.size[1].toLocaleString()}`),
        el("dt", {}, "File"), el("dd", {}, fmtBytes(r.file_size)),
        el("dt", {}, "Time"), el("dd", {}, fmtTime(total)),
        el("dt", {}, "Alignment"), el("dd", {}, `${r.align_rms_px.toFixed(2)} px rms · ${r.n_points.toLocaleString()} points`),
        el("dt", {}, "Exposure"), el("dd", {}, (r.exposure_varied ? "variable (matched)" : "locked")
          + (r.light_drift_corrected ? ` · light changed ${r.light_drift_ev > 0 ? "+" : ""}${r.light_drift_ev.toFixed(2)} EV during capture (evened out)` : "")
          + ((r.odd_frames || []).length ? ` · ${r.odd_frames.length === 1 ? "1 odd frame" : r.odd_frames.length + " odd frames"} evened out (${r.odd_frames.map(o => o.name.replace(/\.dng$/i, "") + " " + (o.ev > 0 ? "+" : "") + o.ev.toFixed(2)).join(", ")} EV)` : "")),
      );
      if (r.unconnected && r.unconnected.length) stats.append(el("dt", {}, "Note"), el("dd", {}, `${r.unconnected.length} frame(s) placed by gimbal data only`));
      n.append(el("div", { class: "result" }, thumb, stats),
        el("div", { class: "job-actions" },
          el("button", { class: "secondary small", onclick: () => openViewer(j) }, "Open 360° viewer"),
          el("button", { class: "secondary small", onclick: () => api("/api/reveal", { job: j.id }).catch((e) => alert(e.message)) }, isMac() ? "Show in Finder" : "Show in Explorer"),
          el("button", { class: "ghost small", onclick: () => toggleLog(n, j) }, "Log"),
          el("button", { class: "ghost small", onclick: () => api(`/api/jobs/${j.id}/remove`, {}) }, "Remove from list")));
    } else {
      if (j.error) n.append(el("div", { class: "err" }, j.error));
      n.append(el("div", { class: "job-actions" },
        el("button", { class: "ghost small", onclick: () => toggleLog(n, j) }, "Log"),
        el("button", { class: "ghost small", onclick: () => api(`/api/jobs/${j.id}/remove`, {}) }, "Remove from list")));
    }
    return n;
  }
  function updateJob(n, j) {
    const fill = n.querySelector(".fill"); if (fill) fill.style.width = `${(j.progress * 100).toFixed(1)}%`;
    const st = n.querySelector(".stage");
    if (st) st.textContent = j.status === "queued" ? "waiting for the current job" : `${STAGE_LABEL[j.stage] || "Starting"} · ${(j.progress * 100).toFixed(0)}%`;
    const eta = n.querySelector(".eta"); if (eta) eta.textContent = j.status === "running" ? (j.eta != null ? `about ${fmtTime(j.eta)} left` : "estimating time…") : "";
    const lg = n.querySelector(".job-log:not(.full)"); if (lg) { lg.textContent = (j.log_tail || []).join("\n"); lg.scrollTop = lg.scrollHeight; }
  }
  async function toggleLog(n, j) {
    const ex = n.querySelector(".job-log.full");
    if (ex) { ex.remove(); return; }
    const d = await api(`/api/jobs/${j.id}`);
    const box = el("div", { class: "job-log full" }, d.log.join("\n"));
    n.append(box); box.scrollTop = box.scrollHeight;
  }

  // ------------------------------------------------------------------ viewer
  function openViewer(j) {
    const modal = $("#viewer-modal");
    modal.classList.remove("hidden");
    $("#viewer-title").textContent = `${j.name} — preview (the full-resolution file is ${j.result.size[0]} px wide)`;
    const url = `/api/jobs/${j.id}/preview?t=${j.finished}`;
    $("#flat-img").src = url;
    if (!state.viewer) {
      state.viewer = new PanoViewer($("#viewer-canvas"));
      state.viewer.onInteract = () => { $("#viewer-help").style.opacity = 0; };
    }
    setViewerMode(state.viewer.ok ? "360" : "flat");
    if (state.viewer.ok) state.viewer.load(url).catch(() => setViewerMode("flat"));
    $("#viewer-help").style.opacity = 1;
  }
  function setViewerMode(m) {
    for (const b of $("#viewer-mode").children) b.classList.toggle("on", b.dataset.v === m);
    $("#viewer-canvas").classList.toggle("hidden", m !== "360");
    $("#flat-wrap").classList.toggle("hidden", m !== "flat");
    $("#viewer-help").classList.toggle("hidden", m !== "360");
    if (m === "360" && state.viewer) requestAnimationFrame(() => state.viewer.draw());
  }
  function bindViewer() {
    $("#viewer-close").addEventListener("click", () => $("#viewer-modal").classList.add("hidden"));
    $("#viewer-mode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setViewerMode(b.dataset.v); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#viewer-modal").classList.add("hidden"); });
  }

  // ------------------------------------------------------------------ init
  (async function init() {
    bindOptions(); bindBrowser(); bindViewer();
    try { await loadSystem(); }
    catch (e) { document.body.prepend(el("div", { class: "note bad", style: "margin:16px" }, "Cannot reach the DronePano server: " + e.message)); return; }
    const last = state.sys.settings.last_folder;
    await browse(last ? last.replace(/[\\/][^\\/]+[\\/]?$/, "") : null);
    if (last) selectFolder(last).catch(() => {});
    connectEvents();
  })();
})();
