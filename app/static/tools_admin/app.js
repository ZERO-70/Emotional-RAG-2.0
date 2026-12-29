/* Character tools admin. Vanilla JS, no build step.
 * Every string that comes from a server is put into the page with
 * textContent (via h()), never innerHTML. */
(function () {
  "use strict";

  const API = "/tools-admin/api";
  const state = { servers: [], characters: [], redirect_uri: "", sandbox: "bwrap", sandbox_available: true, selected: null };
  const $ = (sel, root) => (root || document).querySelector(sel);

  // ---------- helpers ----------
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (v === true) el.setAttribute(k, "");
      else el.setAttribute(k, v);
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  class ApiError extends Error {
    constructor(status, message) { super(message); this.status = status; }
  }

  async function api(method, path, body) {
    const opts = { method, credentials: "same-origin", headers: { "X-Requested-With": "mcp-admin" } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let res;
    try {
      res = await fetch(API + path, opts);
    } catch (e) {
      throw new ApiError(0, "Couldn't reach the server. Check your connection and try again.");
    }
    let data = null;
    try { data = await res.json(); } catch (e) { /* not JSON */ }
    if (res.status === 401 && path !== "/login") {
      showLogin();
      throw new ApiError(401, "Your session ended. Sign in again.");
    }
    if (!res.ok) {
      const detail = data && (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
      throw new ApiError(res.status, detail || `Request failed (HTTP ${res.status})`);
    }
    return data;
  }

  let toastTimer;
  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 3200);
  }

  async function busy(btn, label, fn) {
    const old = btn.textContent;
    const hadFocus = document.activeElement === btn;
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    btn.replaceChildren(h("span", { class: "spinner", "aria-hidden": "true" }), label);
    try { return await fn(); }
    finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      btn.textContent = old;
      // Disabling the button dropped focus to <body>; put it back if it's still on the page.
      if (hadFocus && btn.isConnected) btn.focus();
    }
  }

  function upsert(server) {
    const i = state.servers.findIndex((s) => s.id === server.id);
    if (i >= 0) state.servers[i] = server; else state.servers.push(server);
    state.servers.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base" }));
  }

  function current() { return state.servers.find((s) => s.id === state.selected) || null; }

  function charName(id) {
    if (id === "*") return "All characters";
    const c = state.characters.find((x) => x.id === id);
    return c ? c.name : id;
  }

  // ---------- status wording ----------
  function statusOf(s) {
    const enabledTools = s.tools.filter((t) => t.enabled).length;
    if (!s.enabled) return { mark: "off", short: "Switched off", line: `${s.name} is switched off.`, more: "Characters can't see it. Switch it back on in Settings below." };
    switch (s.status) {
      case "connected": {
        const who = s.access.length === 0 ? "No character can use it yet. Choose who can, below."
          : s.access.includes("*") ? "Every character can use it."
          : `${s.access.map(charName).join(", ")} can use it.`;
        return { mark: "ok", short: `Connected, ${enabledTools} of ${s.tools.length} tools on`, line: `${s.name} is connected.`, more: `${enabledTools} of ${s.tools.length} tools are switched on. ${who}` };
      }
      case "needs_oauth": return { mark: "act", short: "Needs sign-in", line: `Sign in to connect ${s.name}.`, more: s.status_detail && !/signs in with OAuth/.test(s.status_detail) ? s.status_detail : "It uses a sign-in page, so there's no token to copy. You'll approve access in a new window." };
      case "needs_client": return { mark: "act", short: "Needs an app registration", line: `${s.name} needs an app registered with its provider.`, more: "This provider doesn't let apps register themselves. Create an OAuth app in its developer settings, give it the callback address below, then paste the client ID and secret." };
      case "needs_token": return { mark: "act", short: "Needs a token", line: `${s.name} needs a token or API key.`, more: s.status_detail || "" };
      case "token_rejected": return { mark: "bad", short: "Token refused", line: `${s.name} didn't accept that token.`, more: (s.status_detail || "") + "\nCheck it hasn't expired and has the right permissions, then paste it again." };
      case "needs_env": return { mark: "act", short: "Needs settings", line: `${s.name} needs a setting before it can start.`, more: "Its output mentions a key or token. Add it as an environment variable in Settings below, then save." };
      case "error": return { mark: "bad", short: "Can't connect", line: `Couldn't connect to ${s.name}.`, more: "" };
      default: return { mark: "wait", short: "Checking", line: `Checking ${s.name}.`, more: "" };
    }
  }

  // ---------- roster ----------
  function renderRoster() {
    const list = $("#server-list");
    list.replaceChildren(...state.servers.map((s) => {
      const st = statusOf(s);
      return h("li", {},
        h("button", { type: "button", "aria-current": s.id === state.selected ? "true" : null, onclick: () => select(s.id) },
          h("span", { class: `mark ${st.mark}`, "aria-hidden": "true" }),
          h("span", { class: "s-name", translate: "no", text: s.name }),
          h("span", { class: "s-state", text: st.short })));
    }));
    $("#empty-roster").hidden = state.servers.length > 0;
  }

  function select(id, focusDetail = true) {
    state.selected = id;
    history.replaceState(null, "", id ? `#server-${id}` : "#");
    renderRoster();
    renderDetail();
    $(".layout").classList.toggle("show-detail", !!id);
    if (focusDetail && id) {
      const title = $(".server-title");
      if (title) { title.setAttribute("tabindex", "-1"); title.focus({ preventScroll: false }); }
    }
  }

  // ---------- detail ----------
  function renderDetail() {
    const box = $("#detail");
    const s = current();
    if (!s) {
      box.replaceChildren(h("div", { class: "panel placeholder" },
        h("h2", { text: state.servers.length ? "Pick a server" : "Give characters new abilities" }),
        h("p", { text: state.servers.length
          ? "Choose a server on the left to see its tools and who can use it."
          : "Connect an MCP server (GitHub, Notion, Linear, a local tool) and choose which characters may use it. Characters only load a server's tools when they actually need them." }),
        h("button", { type: "button", class: "btn primary", onclick: openAdd, text: "Add a server" })));
      return;
    }
    box.replaceChildren(
      h("div", { class: "panel" },
        h("button", { type: "button", class: "btn ghost small back-btn", onclick: () => select(null, false), text: "Back to all servers" }),
        h("div", { class: "head-row" },
          h("div", {},
            h("h2", { class: "server-title", translate: "no", text: s.name }),
            h("p", { class: "where", text: s.kind === "stdio" ? `Runs: ${s.command.join(" ")}` : s.url }))),
        statusBlock(s)),
      accessPanel(s),
      toolsPanel(s),
      settingsPanel(s));
  }

  function statusBlock(s) {
    const st = statusOf(s);
    const wrap = h("div", { class: `status ${st.mark}` },
      h("p", { class: "status-line", text: st.line }),
      st.more ? h("p", { class: "status-more", text: st.more.trim() }) : null);
    const actions = h("div", { class: "status-actions" });
    if (!s.enabled) return wrap;

    if (s.status === "needs_oauth") {
      actions.append(
        h("button", { type: "button", class: "btn connect", onclick: (e) => connectOAuth(s, e.currentTarget), text: `Connect ${s.name}` }),
        h("button", { type: "button", class: "link-btn", onclick: () => { wrap.append(tokenForm(s, true)); } , text: "Use a token or API key instead" }));
      wrap.append(actions);
    } else if (s.status === "needs_client") {
      wrap.append(clientForm(s));
    } else if (s.status === "needs_token" || s.status === "token_rejected") {
      wrap.append(tokenForm(s, true));
    } else if (s.status === "needs_env") {
      if (s.status_detail) wrap.append(h("pre", { class: "log", text: s.status_detail }));
      actions.append(h("button", { type: "button", class: "btn primary", onclick: () => { const el = $("#env-editor"); if (!el) return; if (!$(".env-row", el)) $(".env-rows", el).append(envRow("", "", false)); el.scrollIntoView({ block: "center" }); $("input", el).focus(); }, text: "Add environment variables" }));
      wrap.append(actions);
    } else if (s.status === "error" || s.status === "pending") {
      if (s.status_detail) wrap.append(h("pre", { class: "log", text: s.status_detail }));
      actions.append(h("button", { type: "button", class: "btn primary", onclick: (e) => recheck(s, e.currentTarget), text: "Try again" }));
      if (s.kind === "remote") actions.append(h("button", { type: "button", class: "link-btn", onclick: () => wrap.append(tokenForm(s, true)), text: "It needs a token" }));
      wrap.append(actions);
    } else if (s.status === "connected") {
      actions.append(h("button", { type: "button", class: "btn small", onclick: (e) => recheck(s, e.currentTarget), text: "Check connection" }));
      if (s.auth_kind === "oauth" && s.token_info && s.token_info.expires_at) {
        actions.append(h("span", { class: "muted", text: s.token_info.has_refresh_token ? "Signed in. The sign-in renews itself." : "Signed in. It will need signing in again when it expires." }));
      }
      wrap.append(actions);
    }
    return wrap;
  }

  function tokenForm(s, autofocus) {
    const existing = $("#token-form");
    if (existing) { existing.querySelector("input[type=password]").focus(); return document.createTextNode(""); }
    const id = `tok-${s.id}`;
    const form = h("form", { class: "status-form", id: "token-form", novalidate: true });
    const modeBearer = h("input", { type: "radio", name: "mode", value: "bearer", checked: s.auth_kind !== "header" });
    const modeHeader = h("input", { type: "radio", name: "mode", value: "header", checked: s.auth_kind === "header" });
    const headerWrap = h("div", { hidden: s.auth_kind !== "header" },
      h("label", { for: `${id}-hn`, text: "Header name" }),
      h("input", { id: `${id}-hn`, name: "header_name", value: s.header_name || "", placeholder: "X-API-Key", spellcheck: "false", autocapitalize: "off" }));
    const toggle = () => { headerWrap.hidden = !modeHeader.checked; };
    modeBearer.addEventListener("change", toggle);
    modeHeader.addEventListener("change", toggle);
    const err = h("p", { class: "field-error", role: "alert" });
    const submit = h("button", { type: "submit", class: "btn primary", text: "Save and connect" });
    form.append(
      h("fieldset", { class: "segmented" },
        h("legend", { text: "How it's sent" }),
        h("label", {}, modeBearer, "As a bearer token"),
        h("label", {}, modeHeader, "In a custom header")),
      headerWrap,
      h("label", { for: id, text: "Token or API key" }),
      h("input", { id, type: "password", name: "token", autocomplete: "off", spellcheck: "false", required: true }),
      h("p", { class: "hint", text: "Stored encrypted on the server. It's never shown again." }),
      err,
      h("div", { class: "row-actions" }, submit));
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      err.textContent = "";
      const body = { mode: modeHeader.checked ? "header" : "bearer", token: form.token.value, header_name: form.header_name.value };
      if (!body.token.trim()) { err.textContent = "Paste the token first."; form.token.focus(); return; }
      try {
        const server = await busy(submit, "Connecting…", () => api("POST", `/servers/${s.id}/credentials`, body));
        upsert(server); select(server.id);
        toast(server.status === "connected" ? `${server.name} connected` : statusOf(server).line);
      } catch (ex) { err.textContent = ex.message; }
    });
    if (autofocus) setTimeout(() => $(`#${id}`) && $(`#${id}`).focus(), 0);
    return form;
  }

  function clientForm(s) {
    const id = `cl-${s.id}`;
    const err = h("p", { class: "field-error", role: "alert" });
    const submit = h("button", { type: "submit", class: "btn connect", text: `Connect ${s.name}` });
    const redirect = h("input", { id: `${id}-r`, readonly: true, value: state.redirect_uri || "(set MCP_PUBLIC_BASE_URL)" });
    const form = h("form", { class: "status-form", novalidate: true },
      h("label", { for: `${id}-r`, text: "Callback URL to give the provider" }),
      h("div", { class: "copy-row" }, redirect,
        h("button", { type: "button", class: "btn small", onclick: async () => {
          try { await navigator.clipboard.writeText(redirect.value); toast("Callback URL copied"); }
          catch (e) { redirect.select(); toast("Select the text and copy it"); }
        }, text: "Copy" })),
      h("label", { for: `${id}-id`, text: "Client ID" }),
      h("input", { id: `${id}-id`, name: "client_id", required: true, spellcheck: "false", autocapitalize: "off" }),
      h("label", { for: `${id}-sec`, text: "Client secret" }),
      h("input", { id: `${id}-sec`, name: "client_secret", type: "password", autocomplete: "off" }),
      h("p", { class: "hint", text: "Leave the secret empty if the provider issued a public client." }),
      err,
      h("div", { class: "row-actions" }, submit,
        h("button", { type: "button", class: "link-btn", onclick: (e) => { e.currentTarget.closest(".status").append(tokenForm(s, true)); }, text: "Use a token or API key instead" })));
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      err.textContent = "";
      if (!form.client_id.value.trim()) { err.textContent = "Paste the client ID."; form.client_id.focus(); return; }
      connectOAuth(s, submit, { client_id: form.client_id.value, client_secret: form.client_secret.value }, err);
    });
    return form;
  }

  let oauthWatch = null;
  async function connectOAuth(s, btn, client, errEl) {
    // Open the window now, inside the click, so pop-up blockers allow it.
    const popup = window.open("about:blank", "mcp-oauth", "width=560,height=720");
    try {
      const res = await busy(btn, "Opening sign-in…", () => api("POST", `/servers/${s.id}/oauth/start`, client || {}));
      if (res.need_client) {
        if (popup) popup.close();
        upsert(res.server); select(res.server.id);
        return;
      }
      let safe = false;
      try { safe = ["https:", "http:"].includes(new URL(res.authorize_url).protocol); } catch (e) { /* invalid */ }
      if (!safe) {
        if (popup) popup.close();
        throw new Error("The server's sign-in address isn't a web address, so it wasn't opened.");
      }
      if (popup && !popup.closed) {
        popup.location.href = res.authorize_url;
      } else {
        window.location.href = res.authorize_url; // blocked pop-up: go in this tab
        return;
      }
      toast("Finish signing in in the new window");
      clearInterval(oauthWatch);
      oauthWatch = setInterval(async () => {
        if (popup.closed) { clearInterval(oauthWatch); await reload(); }
      }, 800);
    } catch (ex) {
      if (popup) popup.close();
      if (errEl) errEl.textContent = ex.message; else toast(ex.message);
    }
  }

  window.addEventListener("message", async (e) => {
    if (e.origin !== location.origin || !e.data || e.data.type !== "mcp-oauth") return;
    clearInterval(oauthWatch);
    await reload();
    const s = current();
    toast(e.data.ok ? `${s ? s.name : "Server"} connected` : "Sign-in didn't finish. Try again.");
  });

  async function recheck(s, btn) {
    try {
      const server = await busy(btn, "Checking…", () => api("POST", `/servers/${s.id}/detect`));
      upsert(server); select(server.id, false);
      toast(statusOf(server).line);
    } catch (ex) { toast(ex.message); }
  }

  // ---------- access ----------
  function accessChips(container, selected, onChange, idPrefix) {
    const all = selected.includes("*");
    const allBox = h("input", { type: "checkbox", value: "*", checked: all, id: `${idPrefix}-all` });
    const chips = [h("label", { class: "chip all", for: `${idPrefix}-all` }, allBox, h("span", { class: "tick", "aria-hidden": "true" }), "All characters")];
    const ids = new Set(state.characters.map((c) => c.id));
    const list = state.characters.slice();
    for (const x of selected) if (x !== "*" && !ids.has(x)) list.push({ id: x, name: x });
    for (const c of list) {
      const cid = `${idPrefix}-${c.id.replace(/[^A-Za-z0-9_-]/g, "_")}`;
      chips.push(h("label", { class: "chip", for: cid, title: c.id },
        h("input", { type: "checkbox", value: c.id, id: cid, checked: selected.includes(c.id), disabled: all }),
        h("span", { class: "tick", "aria-hidden": "true" }), c.name));
    }
    container.replaceChildren(...chips);
    container.addEventListener("change", (e) => {
      if (e.target === allBox) {
        container.querySelectorAll("input:not([value='*'])").forEach((i) => { i.disabled = allBox.checked; });
      }
      if (onChange) onChange(readChips(container));
    });
  }

  function readChips(container) {
    const all = container.querySelector("input[value='*']");
    if (all && all.checked) return ["*"];
    return [...container.querySelectorAll("input:checked")].map((i) => i.value);
  }

  function accessPanel(s) {
    const chips = h("div", { class: "chips" });
    let saveTimer;
    accessChips(chips, s.access, (chars) => {
      clearTimeout(saveTimer);
      saveTimer = setTimeout(async () => {
        try {
          const res = await api("PUT", `/servers/${s.id}/access`, { characters: chars });
          s.access = res.access;
          renderRoster();
          const line = $(".status-more");
          if (line && s.status === "connected") line.textContent = statusOf(s).more;
          toast(chars.length ? "Access saved" : "No character can use it now");
        } catch (ex) { toast(ex.message); }
      }, 250);
    }, `acc-${s.id}`);
    const custom = h("input", { id: `acc-new-${s.id}`, placeholder: "session id, e.g. bird9922", spellcheck: "false", autocapitalize: "off" });
    const addCustom = h("form", { class: "copy-row", style: "margin-top:12px;max-width:420px", novalidate: true },
      custom, h("button", { type: "submit", class: "btn small", text: "Add" }));
    addCustom.addEventListener("submit", async (e) => {
      e.preventDefault();
      const v = custom.value.trim();
      if (!v) return;
      const next = [...new Set([...s.access.filter((x) => x !== "*"), v])];
      try {
        const res = await api("PUT", `/servers/${s.id}/access`, { characters: next });
        s.access = res.access; upsert(s); renderDetail(); renderRoster();
        toast(`${v} can use it now`);
      } catch (ex) { toast(ex.message); }
    });
    return h("div", { class: "panel" },
      h("h3", { text: "Who can use it" }),
      h("p", { class: "muted", text: "Only these characters see this server. Everyone else's replies stay exactly as they are." }),
      h("fieldset", {}, h("legend", { class: "sr-only", style: "position:absolute;left:-9999px", text: "Characters" }), chips),
      h("details", { style: "margin-top:10px" },
        h("summary", { class: "summary", text: "Add a character by session id" }),
        h("label", { for: `acc-new-${s.id}`, text: "Session id" }), addCustom));
  }

  // ---------- tools ----------
  function toolsPanel(s) {
    const panel = h("div", { class: "panel" });
    const on = s.tools.filter((t) => t.enabled).length;
    const refresh = h("button", { type: "button", class: "btn small", text: "Refresh list" });
    refresh.addEventListener("click", async () => {
      try {
        const server = await busy(refresh, "Refreshing…", () => api("POST", `/servers/${s.id}/refresh`));
        upsert(server); select(server.id, false); toast(`${server.tools.length} tools found`);
      } catch (ex) { toast(ex.message); }
    });
    panel.append(h("div", { class: "tool-summary" },
      h("div", {},
        h("h3", { text: "Tools" }),
        h("p", { class: "muted", text: s.tools.length
          ? `${on} of ${s.tools.length} switched on. Characters only see switched-on tools, and only after they open this server.`
          : "No tools yet. They appear once the server is connected." })),
      s.status === "connected" ? refresh : null));
    if (!s.tools.length) return panel;
    const list = h("ul", { class: "tool-list" });
    for (const t of s.tools) list.append(toolRow(s, t));
    panel.append(list);
    return panel;
  }

  function toolRow(s, t) {
    const sid = `tool-${s.id}-${t.name.replace(/[^A-Za-z0-9_-]/g, "_")}`;
    const box = h("input", { type: "checkbox", id: sid, checked: t.enabled, "aria-describedby": `${sid}-d` });
    box.addEventListener("change", async () => {
      try {
        const server = await api("PUT", `/servers/${s.id}/tools`, { tools: { [t.name]: box.checked } });
        upsert(server);
        Object.assign(s, server);
        renderRoster();
        toast(`${t.name} ${box.checked ? "switched on" : "switched off"}`);
      } catch (ex) { box.checked = !box.checked; toast(ex.message); }
    });
    const tryBtn = h("button", { type: "button", class: "btn small ghost", "aria-expanded": "false", text: "Try it" });
    const li = h("li", { class: "tool" },
      h("div", { class: "tool-row" },
        h("label", { class: "switch", title: `Allow ${t.name}` }, box, h("span", { class: "track", "aria-hidden": "true" }),
          h("span", { style: "position:absolute;left:-9999px", text: `Allow ${t.name}` })),
        h("div", {},
          h("div", { class: "tool-name" }, h("span", { translate: "no", text: t.title || t.name }),
            t.read_only ? h("span", { class: "tag", text: "read only" }) : null,
            (t.destructive || !t.default_enabled) ? h("span", { class: "tag risk", text: "can delete or change things" }) : null,
            t.schema_error ? h("span", { class: "tag risk", text: "unusable" }) : null),
          h("p", { class: "tool-desc", id: `${sid}-d`, text: t.description || (t.title ? t.name : "") }),
          t.schema_error ? h("p", { class: "tool-desc", text: `Characters can't use this tool: the server describes its inputs incorrectly (${t.schema_error}).` }) : null),
        s.status === "connected" ? tryBtn : null));
    tryBtn.addEventListener("click", async () => {
      const open = $(".try-box", li);
      if (open) { open.remove(); tryBtn.setAttribute("aria-expanded", "false"); return; }
      tryBtn.setAttribute("aria-expanded", "true");
      li.append(await tryBox(s, t));
    });
    return li;
  }

  function exampleArgs(schema) {
    const out = {};
    const props = (schema && schema.properties) || {};
    const req = new Set((schema && schema.required) || []);
    for (const [k, p] of Object.entries(props)) {
      if (!req.has(k) && Object.keys(props).length > 4) continue;
      const type = Array.isArray(p.type) ? p.type[0] : p.type;
      out[k] = p.default !== undefined ? p.default
        : p.enum ? p.enum[0]
        : type === "number" || type === "integer" ? 0
        : type === "boolean" ? false
        : type === "array" ? []
        : type === "object" ? {}
        : "";
    }
    return out;
  }

  async function tryBox(s, t) {
    const id = `try-${s.id}-${t.name.replace(/[^A-Za-z0-9_-]/g, "_")}`;
    let schema = {};
    try { schema = (await api("GET", `/servers/${s.id}/tools/${encodeURIComponent(t.name)}/schema`)).schema; } catch (e) { /* fine */ }
    const area = h("textarea", { id, spellcheck: "false" });
    area.value = JSON.stringify(exampleArgs(schema), null, 2);
    const out = h("pre", { class: "log", hidden: true, "aria-live": "polite" });
    const run = h("button", { type: "button", class: "btn small primary", text: "Run" });
    run.addEventListener("click", async () => {
      let args;
      try { args = JSON.parse(area.value || "{}"); } catch (e) { out.hidden = false; out.textContent = "That isn't valid JSON."; return; }
      try {
        const res = await busy(run, "Running…", () => api("POST", `/servers/${s.id}/try`, { tool: t.name, arguments: args }));
        out.hidden = false;
        out.textContent = (res.ok ? "" : "Error: ") + res.text;
      } catch (ex) { out.hidden = false; out.textContent = ex.message; }
    });
    return h("div", { class: "try-box" },
      h("label", { for: id, text: "Arguments (JSON)" }), area,
      h("p", { class: "hint", text: "This runs the tool for real, as the admin, even when it's switched off." }),
      h("div", { style: "margin-top:8px" }, run), out);
  }

  // ---------- settings ----------
  function envRow(key, value, isExisting) {
    const k = h("input", { value: key || "", placeholder: "NAME", "aria-label": "Variable name", autocomplete: "off", spellcheck: "false", autocapitalize: "characters" });
    const v = h("input", { type: "password", value: value || "", placeholder: isExisting ? "unchanged" : "value", "aria-label": "Variable value", autocomplete: "off" });
    v.dataset.existing = isExisting ? "1" : "";
    const row = h("div", { class: "env-row" }, k, v,
      h("button", { type: "button", class: "icon-btn", "aria-label": "Remove variable", onclick: () => row.remove() },
        h("span", { "aria-hidden": "true", text: "×", style: "font-size:1.4rem;line-height:1" })));
    return row;
  }

  function readEnv(container) {
    const env = {};
    for (const row of container.querySelectorAll(".env-row")) {
      const [k, v] = row.querySelectorAll("input");
      const key = k.value.trim();
      if (!key) continue;
      env[key] = (v.dataset.existing && v.value === "") ? null : v.value;
    }
    return env;
  }

  function settingsPanel(s) {
    const id = `set-${s.id}`;
    const err = h("p", { class: "field-error", role: "alert" });
    const save = h("button", { type: "submit", class: "btn primary", text: "Save changes" });
    const enabled = h("input", { type: "checkbox", id: `${id}-en`, checked: s.enabled });
    const form = h("form", { novalidate: true },
      h("label", { for: `${id}-name`, text: "Name" }),
      h("input", { id: `${id}-name`, name: "name", value: s.name, maxlength: "60", required: true }),
      h("label", { for: `${id}-desc` }, "What it's for ", h("span", { class: "optional", text: "(shown to characters)" })),
      h("input", { id: `${id}-desc`, name: "description", value: s.description, maxlength: "200", placeholder: s.instructions ? s.instructions.slice(0, 80) : "" }));
    let envBox = null;
    if (s.kind === "remote") {
      const sel = h("select", { id: `${id}-tr`, name: "transport" },
        ...[["auto", "Work it out"], ["http", "Streamable HTTP"], ["sse", "Legacy SSE"]].map(([v, l]) => h("option", { value: v, selected: s.transport === v || (v === "auto" && !s.transport) }, l)));
      form.append(
        h("label", { for: `${id}-url`, text: "Server URL" }),
        h("input", { id: `${id}-url`, name: "url", type: "url", value: s.url, spellcheck: "false" }),
        h("label", { for: `${id}-tr`, text: "Connection type" }), sel);
    } else {
      envBox = h("div", { class: "env-rows" }, ...s.env_keys.map((k) => envRow(k, "", true)));
      var shownCommand = s.command.map((a) => /\s/.test(a) ? JSON.stringify(a) : a).join(" ");
      form.append(
        h("label", { for: `${id}-cmd`, text: "Command" }),
        h("input", { id: `${id}-cmd`, name: "command", value: shownCommand, spellcheck: "false", autocapitalize: "off" }),
        h("div", { class: "env-block", id: "env-editor" },
          h("span", { class: "label-like", text: "Environment variables" }),
          h("p", { class: "hint", text: "Saved values aren't shown. Leave a value empty to keep it." }),
          envBox,
          h("button", { type: "button", class: "btn small ghost", onclick: () => { const r = envRow("", "", false); envBox.append(r); $("input", r).focus(); }, text: "Add a variable" })));
    }
    form.append(
      h("div", { class: "switch-row" },
        h("span", { class: "switch" }, enabled, h("span", { class: "track", "aria-hidden": "true" })),
        h("label", { for: `${id}-en`, text: "Switched on (characters can use it)" })),
      err, h("div", { class: "save-row" }, save));

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      err.textContent = "";
      const body = { name: form.name.value, description: form.description.value, enabled: enabled.checked };
      if (s.kind === "remote") {
        if (form.url.value !== s.url) body.url = form.url.value;
        if (form.transport.value !== (s.transport || "auto")) body.transport = form.transport.value;
      } else {
        const cmd = form.command.value;
        if (cmd !== shownCommand) body.command = cmd;
        const env = readEnv(envBox);
        const changed = Object.values(env).some((v) => v !== null) || Object.keys(env).sort().join() !== s.env_keys.slice().sort().join();
        if (changed) body.env = env;
      }
      try {
        const server = await busy(save, "Saving…", () => api("PATCH", `/servers/${s.id}`, body));
        upsert(server); select(server.id, false); toast("Saved");
      } catch (ex) { err.textContent = ex.message; }
    });

    const danger = h("div", { class: "danger-zone" });
    if (s.kind === "remote" && (s.has_token || s.auth_kind === "oauth")) {
      danger.append(h("button", { type: "button", class: "btn", onclick: async (e) => {
        if (!confirm(`Forget the saved sign-in or token for ${s.name}?`)) return;
        try {
          const server = await busy(e.currentTarget, "Disconnecting…", () => api("POST", `/servers/${s.id}/disconnect`));
          upsert(server); select(server.id, false); toast(`${server.name} disconnected`);
        } catch (ex) { toast(ex.message); }
      }, text: "Disconnect" }));
    }
    danger.append(h("button", { type: "button", class: "btn danger", onclick: async (e) => {
      if (!confirm(`Delete ${s.name}? Characters lose access to its tools right away.`)) return;
      try {
        await busy(e.currentTarget, "Deleting…", () => api("DELETE", `/servers/${s.id}`));
        state.servers = state.servers.filter((x) => x.id !== s.id);
        select(null, false); toast(`${s.name} deleted`);
      } catch (ex) { toast(ex.message); }
    }, text: "Delete server" }));

    return h("div", { class: "panel" }, h("h3", { text: "Settings" }), form, danger);
  }

  // ---------- add dialog ----------
  function openAdd() {
    const dlg = $("#add-dialog");
    const form = $("#add-form");
    form.reset();
    $("#add-error").textContent = "";
    $("#add-env").replaceChildren();
    accessChips($("#add-access"), [], null, "add-acc");
    setKind("remote");
    dlg.showModal();
    $("#add-name").focus();
  }

  function setKind(kind) {
    document.querySelectorAll("#add-form [data-kind]").forEach((el) => { el.hidden = el.dataset.kind !== kind; });
    const sub = $("#add-submit");
    sub.textContent = kind === "stdio" ? "Add and start" : "Add and check";
  }

  function bindAdd() {
    const form = $("#add-form");
    form.querySelectorAll("input[name=kind]").forEach((r) => r.addEventListener("change", () => setKind(r.value)));
    $("#add-env-row").addEventListener("click", () => { const r = envRow("", "", false); $("#add-env").append(r); $("input", r).focus(); });
    document.querySelectorAll("#add-dialog [data-close]").forEach((b) => b.addEventListener("click", () => $("#add-dialog").close()));
    // Name from URL host as a convenience.
    $("#add-url").addEventListener("blur", () => {
      const name = $("#add-name");
      if (name.value.trim()) return;
      try {
        const host = new URL($("#add-url").value).hostname.replace(/^(www|mcp|api)\./, "").split(".")[0];
        if (host) name.value = host.charAt(0).toUpperCase() + host.slice(1);
      } catch (e) { /* not a URL yet */ }
    });
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const err = $("#add-error");
      err.textContent = "";
      const kind = form.kind.value;
      const body = { name: form.name.value.trim(), kind, description: form.description.value, characters: readChips($("#add-access")) };
      if (!body.name) { err.textContent = "Give the server a name."; form.name.focus(); return; }
      if (kind === "remote") {
        body.url = form.url.value.trim();
        if (!/^https?:\/\//.test(body.url)) { err.textContent = "Enter the full server URL, starting with https://"; form.url.focus(); return; }
      } else {
        body.command = form.command.value.trim();
        if (!body.command) { err.textContent = "Enter the command that starts the server."; form.command.focus(); return; }
        body.env = readEnv($("#add-env"));
      }
      const sub = $("#add-submit");
      try {
        const server = await busy(sub, kind === "stdio" ? "Starting (first run can take a minute)…" : "Checking what it needs…", () => api("POST", "/servers", body));
        $("#add-dialog").close();
        upsert(server); select(server.id);
        toast(statusOf(server).line);
      } catch (ex) { err.textContent = ex.message; }
    });
  }

  // ---------- boot ----------
  function showLogin() {
    $("#app-view").hidden = true;
    $("#topbar").hidden = true;
    $("#login-view").hidden = false;
    $("#login-password").focus();
  }

  async function reload() {
    const data = await api("GET", "/state");
    Object.assign(state, { servers: data.servers, characters: data.characters, redirect_uri: data.redirect_uri,
      sandbox: data.sandbox, sandbox_available: data.sandbox_available });
    if (state.selected && !current()) state.selected = null;
    renderRoster();
    renderDetail();
  }

  async function showApp() {
    $("#login-view").hidden = true;
    $("#app-view").hidden = false;
    $("#topbar").hidden = false;
    await reload();
    const m = location.hash.match(/^#server-(\d+)$/);
    if (m && state.servers.some((s) => s.id === Number(m[1]))) select(Number(m[1]), false);
  }

  async function boot() {
    bindAdd();
    $("#add-btn").addEventListener("click", openAdd);
    $("#logout-btn").addEventListener("click", async () => { await api("POST", "/logout").catch(() => {}); showLogin(); });
    $("#login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const err = $("#login-error");
      err.textContent = "";
      const btn = $("#login-form button[type=submit]");
      try {
        await busy(btn, "Signing in…", () => api("POST", "/login", { password: $("#login-password").value }));
        $("#login-password").value = "";
        await showApp();
      } catch (ex) { err.textContent = ex.message; $("#login-password").focus(); }
    });
    try {
      const s = await api("GET", "/session");
      if (s.signed_in) await showApp(); else showLogin();
    } catch (ex) {
      document.body.prepend(h("p", { class: "panel", style: "margin:16px", role: "alert", text: ex.message }));
    }
  }

  boot();
})();
