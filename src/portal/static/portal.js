// Shared portal helpers + header Log out button (loaded on authenticated pages).
window.Portal = (function () {
  const RELOGIN_MSG =
    "Your session expired. Open /login in another tab to sign in again, then click Save again — your answers on this page are still here.";

  function errorText(text, status) {
    try {
      const detail = JSON.parse(text).detail;
      if (typeof detail === "string") return detail;
    } catch (e) {
      // Non-JSON response body.
    }
    return text || `Request failed (${status}).`;
  }

  function el(tag, attrs, ...kids) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else if (v != null) node.setAttribute(k, v);
    }
    for (const kid of kids) if (kid != null) node.append(kid);
    return node;
  }

  function formatClock(t) {
    const total = Math.max(0, Math.round(t));
    return Math.floor(total / 60) + ":" + String(total % 60).padStart(2, "0");
  }

  function setToggleGroup(btns, chosen) {
    btns.forEach((b) => {
      b.classList.toggle("chosen", b === chosen);
      b.setAttribute("aria-pressed", b === chosen ? "true" : "false");
    });
  }

  function authExpired(res) {
    return res.status === 401 || res.redirected;
  }

  const logout = document.getElementById("logout-button");
  if (logout) {
    logout.addEventListener("click", async () => {
      await fetch("/logout", {
        method: "POST",
        headers: { "X-CSRF-Token": logout.dataset.csrfToken, Accept: "application/json" },
        credentials: "same-origin",
      });
      window.location.href = "/login";
    });
  }

  return { RELOGIN_MSG, errorText, el, formatClock, setToggleGroup, authExpired };
})();
