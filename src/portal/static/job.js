// Job page: poll /jobs/<id>/status.json while active; reload on state change.
(function () {
  const root = document.getElementById("job");
  if (!root) return;
  const url = "/jobs/" + encodeURIComponent(root.dataset.jobId) + "/status.json";
  const STATE_TEXT = { done: " (done)", current: " (now)", failed: " (stopped here)", todo: "" };

  function render(job) {
    document.getElementById("job-message").textContent = job.message;
    job.stages.forEach((s) => {
      const li = root.querySelector('.stage[data-stage="' + s.key + '"]');
      if (!li) return;
      li.className = "stage stage--" + s.status;
      li.querySelector(".stage__state").textContent = STATE_TEXT[s.status] || "";
    });
    const cams = document.getElementById("job-cameras");
    cams.replaceChildren(...job.cameras.map((c) => Portal.el("li", { text: c.message })));
    cams.hidden = job.cameras.length === 0;
  }

  async function poll() {
    try {
      const res = await fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } });
      if (Portal.authExpired(res)) {
        window.location.href = "/login";
        return;
      }
      if (res.ok) {
        const job = await res.json();
        if (!job.polling || job.state !== root.dataset.state) {
          window.location.reload();
          return;
        }
        render(job);
      }
    } catch (e) {
      // Transient network error: retry next tick.
    }
    setTimeout(poll, 4000);
  }
  setTimeout(poll, 4000);
})();
