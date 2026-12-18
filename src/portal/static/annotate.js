// Parent/child anchor labeling page.
(function () {
  const form = document.getElementById("annotate-form");
  const CSRF_TOKEN = form.dataset.csrfToken;
  const JOB_ID = form.dataset.jobId;
  const SVG_NS = "http://www.w3.org/2000/svg";
  const cards = Array.from(document.querySelectorAll(".anchor-card"));
  const progress = document.getElementById("annotate-progress");
  const state = {};

  const svgEl = (tag, attrs) => {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  };

  function updateProgress() {
    const all = Object.values(state).flatMap((cam) => Object.values(cam));
    const skipped = all.filter((e) => e.skipped).length;
    progress.textContent = `${all.length} of ${cards.length} labeled` + (skipped ? ` (${skipped} skipped)` : "");
  }

  function markParentBox(card, btn) {
    const svg = card.querySelector(".anchor-frame svg");
    const img = card.querySelector(".anchor-frame img");
    if (!svg || !img) return;
    svg.replaceChildren();
    if (!btn || !btn.dataset.bbox) return;
    if (!img.naturalWidth) {
      img.addEventListener("load", () => { if (btn.classList.contains("chosen")) markParentBox(card, btn); }, { once: true });
      return;
    }
    const [x1, y1, x2, y2] = btn.dataset.bbox.split(",").map(Number);
    const size = Math.round(img.naturalHeight / 18);
    svg.setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
    const label = svgEl("text", { class: "box-parent-label", x: x1 + 6, y: y1 + size + 4, "font-size": size });
    label.textContent = "PARENT";
    svg.append(svgEl("rect", { class: "box-parent", x: x1, y: y1, width: x2 - x1, height: y2 - y1 }), label);
  }

  cards.forEach((c) => c.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false")));

  form.addEventListener("click", (ev) => {
    const btn = ev.target.closest(".track-btn, .skip-btn");
    if (!btn) return;
    const card = btn.closest(".anchor-card");
    const cam = btn.dataset.camera;
    const idx = btn.dataset.anchor;
    const skipped = btn.classList.contains("skip-btn");
    state[cam] = state[cam] || {};
    if (skipped) {
      state[cam][idx] = { anchor_idx: parseInt(idx, 10), skipped: true };
    } else {
      const parent = parseInt(btn.dataset.parent, 10);
      const others = Array.from(card.querySelectorAll(".track-btn")).map((b) => parseInt(b.dataset.parent, 10)).filter((t) => t !== parent);
      state[cam][idx] = { anchor_idx: parseInt(idx, 10), parent_track_id: parent, child_track_id: others[0] };
    }
    Portal.setToggleGroup(card.querySelectorAll("button"), btn);
    card.classList.toggle("is-labeled", !skipped);
    card.classList.toggle("is-skipped", skipped);
    card.querySelector(".anchor-state").textContent = skipped ? "Skipped" : "Parent: track " + btn.dataset.parent;
    markParentBox(card, skipped ? null : btn);
    updateProgress();
  });

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const submit = form.querySelector("button[type=submit]");
    const payload = Object.fromEntries(Object.entries(state).map(([cam, v]) => [cam, Object.values(v)]));
    submit.disabled = true;
    try {
      const res = await fetch(ev.target.action, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json", "x-csrf-token": CSRF_TOKEN },
        credentials: "same-origin",
        body: JSON.stringify({ annotations: payload }),
      });
      if (Portal.authExpired(res)) {
        alert(Portal.RELOGIN_MSG);
      } else if (res.ok) {
        window.location = "/jobs/" + JOB_ID;
        return;
      } else {
        alert(Portal.errorText(await res.text(), res.status));
      }
    } catch (err) {
      alert("Could not reach the portal. Your labels are still on this page — please try submitting again.");
    }
    submit.disabled = false;
  });
})();
