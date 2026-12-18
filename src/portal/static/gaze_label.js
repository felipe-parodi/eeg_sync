// Gaze labeling page. Reads its data from the #gaze-data JSON block.
(function () {
  const D = JSON.parse(document.getElementById("gaze-data").textContent);
  const COLORS = { parent: "#1f8a4c", child: "#d9730d" };
  const NAMES = { parent: "Parent", child: "Child" };
  const CAMERAS = { camera_a: "Video A", camera_b: "Video B" };
  const state = {};
  for (const [cam, labels] of Object.entries(D.existing || {})) {
    for (const l of labels) state[`${cam}|${l.frame_idx}|${l.person}`] = { target: l.target, point: l.point };
  }
  const labelerEl = document.getElementById("labeler");
  if (D.labeler && !labelerEl.value) labelerEl.value = D.labeler;
  let armed = null;
  const cards = document.getElementById("cards");

  const progress = () => {
    const total = Object.values(D.items).reduce((n, a) => n + a.length * 2, 0);
    const done = Object.values(state).filter((v) => v.target).length;
    document.getElementById("progress").textContent = `${done} of ${total} answers`;
  };

  const refreshCard = (card, cam, frame) => {
    const answered = ["parent", "child"].filter((p) => state[`${cam}|${frame}|${p}`]?.target).length;
    card.classList.toggle("is-labeled", answered === 2);
    card.classList.toggle("is-partial", answered === 1);
  };

  for (const [cam, items] of Object.entries(D.items)) {
    cards.append(Portal.el("h3", { text: CAMERAS[cam] || cam }));
    items.forEach((it, i) => {
      const canvas = Portal.el("canvas");
      const img = new Image();
      img.src = D.frames_url + cam + "/" + it.image_name;
      const draw = () => {
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const c = canvas.getContext("2d");
        c.drawImage(img, 0, 0);
        for (const p of ["parent", "child"]) {
          const b = it.boxes[p];
          if (!b) continue;
          c.strokeStyle = COLORS[p];
          c.lineWidth = 3;
          c.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
          const pt = state[`${cam}|${it.frame_idx}|${p}`]?.point;
          if (!pt) continue;
          c.fillStyle = COLORS[p];
          c.beginPath();
          c.arc(pt[0] * canvas.width, pt[1] * canvas.height, 7, 0, 2 * Math.PI);
          c.fill();
          c.strokeStyle = "#fff";
          c.lineWidth = 2;
          c.stroke();
        }
      };
      img.onload = draw;
      const cap = Portal.el("div", {
        class: "gcard__caption",
        text: `${CAMERAS[cam] || cam}, frame ${i + 1} of ${items.length} (${it.block}, ${Portal.formatClock(it.timestamp_s)})`,
      });
      const card = Portal.el("div", { class: "gcard" }, cap, canvas);
      canvas.addEventListener("click", (ev) => {
        if (!armed || armed.card !== card) return;
        const r = canvas.getBoundingClientRect();
        const clamp = (v) => Math.min(1, Math.max(0, v));
        const key = `${cam}|${it.frame_idx}|${armed.person}`;
        (state[key] = state[key] || {}).point = [clamp((ev.clientX - r.left) / r.width), clamp((ev.clientY - r.top) / r.height)];
        armed.button.classList.remove("armed");
        armed = null;
        draw();
      });
      for (const p of ["parent", "child"]) {
        const key = `${cam}|${it.frame_idx}|${p}`;
        const btns = [];
        const row = Portal.el("div", { class: "grow" }, Portal.el("strong", { class: "person person--" + p, text: NAMES[p] + " is looking at:" }));
        for (const [value, text] of Object.entries(D.targets)) {
          const chosen = Boolean(state[key] && state[key].target === value);
          const b = Portal.el("button", { type: "button", class: chosen ? "chosen" : "", "aria-pressed": chosen ? "true" : "false", text });
          b.onclick = () => {
            (state[key] = state[key] || {}).target = value;
            Portal.setToggleGroup(btns, b);
            refreshCard(card, cam, it.frame_idx);
            progress();
          };
          btns.push(b);
          row.append(b);
        }
        const mark = Portal.el("button", { type: "button", class: "mark-btn", text: "Mark spot" });
        mark.onclick = () => {
          if (armed) armed.button.classList.remove("armed");
          armed = { card, person: p, button: mark };
          mark.classList.add("armed");
        };
        row.append(mark);
        card.append(row);
      }
      refreshCard(card, cam, it.frame_idx);
      cards.append(card);
    });
  }
  progress();

  document.getElementById("save").onclick = async () => {
    const labels = {};
    for (const [key, v] of Object.entries(state)) {
      if (!v.target) continue;
      const [cam, frame, person] = key.split("|");
      const it = (D.items[cam] || []).find((x) => String(x.frame_idx) === frame);
      if (!it) continue;
      (labels[cam] = labels[cam] || []).push({
        frame_idx: Number(frame),
        timestamp_s: it.timestamp_s,
        person,
        target: v.target,
        point: v.point || null,
      });
    }
    const status = document.getElementById("save-status");
    status.textContent = "Saving...";
    try {
      const res = await fetch(D.save_url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json", "x-csrf-token": D.csrf },
        credentials: "same-origin",
        body: JSON.stringify({ labeler: document.getElementById("labeler").value, labels }),
      });
      if (Portal.authExpired(res)) status.textContent = Portal.RELOGIN_MSG;
      else status.textContent = res.ok ? "Saved. Thank you!" : "Save failed: " + Portal.errorText(await res.text(), res.status);
    } catch (err) {
      status.textContent = "Save failed: could not reach the portal. Your answers are still on this page — please try again.";
    }
  };
})();
