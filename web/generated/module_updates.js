// frontend/src/module_updates.ts
function mountModuleUpdates(root, options) {
  const document = root.ownerDocument;
  const host = document.createElement("section");
  host.className = "alexz-update-planner";
  host.setAttribute("aria-label", "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F \u043C\u043E\u0434\u0443\u043B\u0435\u0439 \u0441 \u043F\u0440\u043E\u0432\u0435\u0440\u043A\u043E\u0439 \u0437\u0430\u0432\u0438\u0441\u0438\u043C\u043E\u0441\u0442\u0435\u0439");
  host.hidden = true;
  const actions = document.createElement("div");
  actions.className = "alexz-update-planner-actions";
  const summary = options.alertText;
  options.alert.classList.add("alexz-update-summary");
  summary.classList.add("alexz-update-planner-summary");
  summary.setAttribute("role", "status");
  const results = document.createElement("div");
  host.append(results, actions);
  let waitingDirectory = "";
  options.alert.append(host);
  const backups = document.createElement("details");
  backups.className = "alexz-update-backups";
  const heading = document.createElement("summary");
  heading.textContent = "\u0420\u0435\u0437\u0435\u0440\u0432\u043D\u044B\u0435 \u043A\u043E\u043F\u0438\u0438 \u043E\u043A\u0440\u0443\u0436\u0435\u043D\u0438\u044F Conda";
  const content = document.createElement("div");
  const notice = document.createElement("div");
  notice.setAttribute("role", "status");
  backups.append(heading, notice, content);
  options.alert.after(backups);
  let loadingBackups = false;
  backups.ontoggle = () => {
    if (backups.open && !pending) void loadBackups();
  };
  let disposed = false;
  let pending = false;
  let queued = false;
  let state = null;
  let selectedCard = null;
  let selectedModule = "";
  let applying = false;
  const frozenControls = /* @__PURE__ */ new Map();
  let refreshStarted = false;
  let completedPlanId = "";
  let timer = null;
  const controller = new AbortController();
  const confirm = options.confirm ?? ((message) => window.confirm(message));
  function button(parent, text, action) {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "alexz-mod-picker-btn-small";
    node.textContent = text;
    node.onclick = async (event) => {
      event.stopPropagation();
      if (pending || disposed || queued && node.dataset.cancel !== "1" && node.dataset.status !== "1") return;
      pending = true;
      syncDisabled();
      try {
        await action();
      } catch (error) {
        if (!disposed) showError(error);
      } finally {
        pending = false;
        if (!disposed) syncDisabled();
      }
    };
    parent.append(node);
    return node;
  }
  function unlock() {
    root.inert = false;
    root.removeAttribute("aria-busy");
    for (const [node, disabled] of frozenControls) node.disabled = disabled;
    frozenControls.clear();
  }
  function syncDisabled() {
    unlock();
    for (const control of backups.querySelectorAll("select, button")) {
      control.disabled = pending || queued || loadingBackups || state?.phase === "checking";
    }
    options.refreshButton.disabled = pending || queued || state?.phase === "checking";
    updateButton.hidden = state?.phase !== "ready" || !state.plan || pending || queued;
    updateButton.textContent = `\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C \u043C\u043E\u0434\u0443\u043B\u0438 (${state?.plan?.batch_count ?? 0})`;
    updateButton.disabled = pending || queued || !state?.plan || state.plan.batch_count === 0 || Boolean(state.plan.batch_error) || Date.now() / 1e3 > state.plan.expires_at;
    updateButton.title = updateButton.disabled ? "\u041D\u0435\u0442 \u043F\u0440\u043E\u0432\u0435\u0440\u0435\u043D\u043D\u044B\u0445 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0439; \u043F\u043E\u0434\u0440\u043E\u0431\u043D\u043E\u0441\u0442\u0438 \u0432 \u043A\u043E\u043D\u0441\u043E\u043B\u0438 ComfyUI" : "";
    const individual = selectedCard?.querySelector(".alexz-module-update-button");
    if (individual) individual.disabled = pending || queued || state?.phase !== "ready" || !state.plan || individual.dataset.checked !== "1" || Date.now() / 1e3 > state.plan.expires_at;
    if (applying || queued && state?.execution?.phase !== "waiting_for_shutdown") {
      for (const node of root.querySelectorAll("input, select, button, textarea")) {
        frozenControls.set(node, node.disabled);
        node.disabled = true;
      }
      root.inert = true;
      root.setAttribute("aria-busy", "true");
    }
  }
  function showError(error) {
    console.error("[ALEXZ_tools] \u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u043C\u043E\u0434\u0443\u043B\u0435\u0439:", error);
    summary.textContent = "\u041E\u0448\u0438\u0431\u043A\u0430. \u041F\u043E\u0434\u0440\u043E\u0431\u043D\u043E\u0441\u0442\u0438 \u0432 \u043A\u043E\u043D\u0441\u043E\u043B\u0438 ComfyUI.";
  }
  async function request(route, payload) {
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(route === "backups" ? payload ? 181e4 : 12e4 : 15e3)]);
    const response = await options.fetchApi(`/alexz_tools/update_plan_${route}`, {
      signal,
      cache: "no-store",
      ...payload ? {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Alexz-Update": "1" },
        body: JSON.stringify(payload)
      } : {}
    });
    if (response.status === 404) throw new Error("\u041D\u043E\u0432\u044B\u0435 backend routes \u0435\u0449\u0451 \u043D\u0435 \u0437\u0430\u0433\u0440\u0443\u0436\u0435\u043D\u044B. \u041F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI.");
    const data = await response.json();
    if (!response.ok || data.error) throw new Error(String(data.error ?? `HTTP ${response.status}`));
    return data;
  }
  async function loadBackups(payload) {
    if (loadingBackups || disposed) return;
    loadingBackups = true;
    syncDisabled();
    try {
      if (payload) {
        notice.textContent = "\u0412\u044B\u043F\u043E\u043B\u043D\u044F\u0435\u0442\u0441\u044F \u043E\u043F\u0435\u0440\u0430\u0446\u0438\u044F \u0441 \u0440\u0435\u0437\u0435\u0440\u0432\u043D\u043E\u0439 \u043A\u043E\u043F\u0438\u0435\u0439\u2026";
        await request("backups", payload);
      }
      notice.textContent = "\u041F\u043E\u0434\u0441\u0447\u0451\u0442 \u0440\u0430\u0437\u043C\u0435\u0440\u0430 \u043A\u043E\u043F\u0438\u0439\u2026";
      const data = await request("backups");
      if (disposed) return;
      content.replaceChildren();
      const items = data.items;
      const modes = document.createElement("select");
      modes.setAttribute("aria-label", "\u0425\u0440\u0430\u043D\u0435\u043D\u0438\u0435 \u0440\u0435\u0437\u0435\u0440\u0432\u043D\u044B\u0445 \u043A\u043E\u043F\u0438\u0439");
      for (const [value, label] of Object.entries({
        delete_on_success: "\u0423\u0434\u0430\u043B\u044F\u0442\u044C \u043F\u043E\u0441\u043B\u0435 \u0443\u0441\u043F\u0435\u0445\u0430 \u0438\u043B\u0438 \u043F\u0440\u043E\u0432\u0435\u0440\u0435\u043D\u043D\u043E\u0433\u043E \u043E\u0442\u043A\u0430\u0442\u0430",
        manual: "\u0423\u0434\u0430\u043B\u044F\u0442\u044C \u0432\u0440\u0443\u0447\u043D\u0443\u044E",
        keep_last: "\u0425\u0440\u0430\u043D\u0438\u0442\u044C \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u044E\u044E \u0443\u0441\u043F\u0435\u0448\u043D\u0443\u044E",
        keep_3_days: "\u0425\u0440\u0430\u043D\u0438\u0442\u044C 3 \u0434\u043D\u044F",
        keep_7_days: "\u0425\u0440\u0430\u043D\u0438\u0442\u044C 7 \u0434\u043D\u0435\u0439"
      })) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        modes.append(option);
      }
      modes.value = String(data.policy);
      content.append(modes);
      button(content, "\u041F\u0440\u0438\u043C\u0435\u043D\u0438\u0442\u044C", async () => {
        if (modes.value === data.policy) return;
        const rule = modes.value === "manual" ? "\u0410\u0432\u0442\u043E\u043C\u0430\u0442\u0438\u0447\u0435\u0441\u043A\u0430\u044F \u043E\u0447\u0438\u0441\u0442\u043A\u0430 \u0431\u0443\u0434\u0435\u0442 \u043E\u0442\u043A\u043B\u044E\u0447\u0435\u043D\u0430." : modes.value === "delete_on_success" ? "\u041A\u043E\u043F\u0438\u044F \u0442\u0435\u043A\u0443\u0449\u0435\u0433\u043E \u0437\u0430\u0434\u0430\u043D\u0438\u044F \u0431\u0443\u0434\u0435\u0442 \u0443\u0434\u0430\u043B\u0435\u043D\u0430 \u043F\u043E\u0441\u043B\u0435 \u0443\u0441\u043F\u0435\u0445\u0430 \u0438\u043B\u0438 \u043F\u0440\u043E\u0432\u0435\u0440\u0435\u043D\u043D\u043E\u0433\u043E \u043E\u0442\u043A\u0430\u0442\u0430, \u0434\u043E \u043F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u043A\u0430 ComfyUI. \u0420\u0430\u043D\u0435\u0435 \u0441\u043E\u0437\u0434\u0430\u043D\u043D\u044B\u0435 \u043A\u043E\u043F\u0438\u0438 \u0441\u043E\u0445\u0440\u0430\u043D\u044F\u0442\u0441\u044F." : modes.value === "keep_last" ? "\u0421\u0442\u0430\u0440\u044B\u0435 \u0443\u0441\u043F\u0435\u0448\u043D\u044B\u0435 \u043A\u043E\u043F\u0438\u0438 \u0431\u0443\u0434\u0443\u0442 \u0443\u0434\u0430\u043B\u0435\u043D\u044B \u043F\u043E\u0441\u043B\u0435 \u0441\u043E\u0437\u0434\u0430\u043D\u0438\u044F \u043D\u043E\u0432\u043E\u0439 \u0443\u0441\u043F\u0435\u0448\u043D\u043E\u0439 \u043A\u043E\u043F\u0438\u0438." : "\u041F\u0440\u0438 \u0437\u0430\u043F\u0443\u0441\u043A\u0435 ComfyUI \u0438 \u043F\u043E\u0441\u043B\u0435 \u0443\u0441\u043F\u0435\u0448\u043D\u044B\u0445 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0439 \u0443\u0434\u0430\u043B\u044F\u044E\u0442\u0441\u044F \u0432\u0441\u0435 \u0443\u0441\u043F\u0435\u0448\u043D\u044B\u0435 \u043A\u043E\u043F\u0438\u0438 \u0441\u0442\u0430\u0440\u0448\u0435 \u0432\u044B\u0431\u0440\u0430\u043D\u043D\u043E\u0433\u043E \u0441\u0440\u043E\u043A\u0430, \u0432\u043A\u043B\u044E\u0447\u0430\u044F \u043F\u043E\u0441\u043B\u0435\u0434\u043D\u044E\u044E.";
        if (confirm(modes.selectedOptions[0].textContent + "\n" + rule)) {
          await loadBackups({ action: "policy", policy: modes.value, confirmed: true });
        } else modes.value = String(data.policy);
      });
      notice.textContent = items.length ? "\u041F\u0440\u0438 \u043D\u0435\u043F\u043E\u043B\u043D\u043E\u043C \u043E\u0442\u043A\u0430\u0442\u0435 \u0441\u043E\u0445\u0440\u0430\u043D\u0438\u0442\u0435 \u043A\u043E\u043F\u0438\u044E \u0434\u043E \u0432\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F." : "\u0420\u0435\u0437\u0435\u0440\u0432\u043D\u044B\u0445 \u043A\u043E\u043F\u0438\u0439 \u043D\u0435\u0442.";
      for (const item of items) {
        const row = document.createElement("div");
        const date = new Date(item.timestamp * 1e3).toLocaleString("ru-RU");
        const size = (item.bytes / 2 ** 30).toLocaleString("ru-RU", { maximumFractionDigits: 2 });
        const failed = item.phase === "error";
        row.textContent = `${item.modules.join(", ")} \xB7 ${date} \xB7 \u2248 ${size} \u0413\u0438\u0411 \xB7 ${failed ? "\u041E\u0448\u0438\u0431\u043A\u0430 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F" : "\u0423\u0441\u043F\u0435\u0448\u043D\u043E"}`;
        button(row, "\u0423\u0434\u0430\u043B\u0438\u0442\u044C \u0440\u0435\u0437\u0435\u0440\u0432\u043D\u0443\u044E \u043A\u043E\u043F\u0438\u044E", async () => {
          const warning = failed ? "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0437\u0430\u0432\u0435\u0440\u0448\u0438\u043B\u043E\u0441\u044C \u043E\u0448\u0438\u0431\u043A\u043E\u0439. \u041A\u043E\u043F\u0438\u044F \u043C\u043E\u0436\u0435\u0442 \u043F\u043E\u043D\u0430\u0434\u043E\u0431\u0438\u0442\u044C\u0441\u044F \u0434\u043B\u044F \u0432\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F!\n" : "";
          if (confirm(warning + `\u0411\u0435\u0437\u0432\u043E\u0437\u0432\u0440\u0430\u0442\u043D\u043E \u0443\u0434\u0430\u043B\u0438\u0442\u044C \u043A\u043E\u043F\u0438\u044E Conda \u0434\u043B\u044F ${item.modules.join(", ")} \u043E\u0442 ${date}?
${item.id}`)) {
            await loadBackups({ action: "delete", id: item.id, confirmed: true });
          }
        });
        content.append(row);
      }
    } catch (error) {
      notice.textContent = String(error);
    } finally {
      loadingBackups = false;
      if (!disposed) syncDisabled();
    }
  }
  function showShutdownSteps(directory) {
    if (waitingDirectory === directory) {
      const cancel2 = actions.querySelector('[data-cancel="1"]');
      if (cancel2) cancel2.disabled = false;
      return;
    }
    waitingDirectory = directory;
    const steps = document.createElement("ol");
    const command = document.createElement("code");
    command.textContent = "tail -f -- '" + directory.replaceAll("'", "'\\''") + "/worker.log'";
    const first = document.createElement("li");
    first.append("\u0412 \u043E\u0442\u0434\u0435\u043B\u044C\u043D\u043E\u043C \u0442\u0435\u0440\u043C\u0438\u043D\u0430\u043B\u0435 \u043E\u0442\u043A\u0440\u043E\u0439\u0442\u0435 \u0436\u0443\u0440\u043D\u0430\u043B. \u041E\u0441\u0442\u0430\u0432\u044C\u0442\u0435 \u0435\u0433\u043E \u043E\u0442\u043A\u0440\u044B\u0442\u044B\u043C.", command);
    const second = document.createElement("li");
    second.textContent = "\u0421\u043E\u0445\u0440\u0430\u043D\u0438\u0442\u0435 workflow. \u0412 \u0442\u0435\u0440\u043C\u0438\u043D\u0430\u043B\u0435 \u0437\u0430\u043F\u0443\u0441\u043A\u0430 ComfyUI \u043D\u0430\u0436\u043C\u0438\u0442\u0435 Ctrl+C. \u041D\u0435 \u043F\u0440\u0435\u0440\u044B\u0432\u0430\u0439\u0442\u0435 tail \u0438 \u043D\u0435 \u0438\u0441\u043F\u043E\u043B\u044C\u0437\u0443\u0439\u0442\u0435 Restart \u0432 Manager.";
    const third = document.createElement("li");
    third.textContent = "\u0423\u0441\u0442\u0430\u043D\u043E\u0432\u043A\u0430 \u043D\u0430\u0447\u043D\u0451\u0442\u0441\u044F \u043F\u043E\u0441\u043B\u0435 \u043E\u0441\u0442\u0430\u043D\u043E\u0432\u043A\u0438 \u0441\u0435\u0440\u0432\u0435\u0440\u0430. \u0414\u043E\u0436\u0434\u0438\u0442\u0435\u0441\u044C [done] \u0432 \u0436\u0443\u0440\u043D\u0430\u043B\u0435 \u0438 \u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI. \u041F\u0440\u0438 [error] \u043F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 \u0436\u0443\u0440\u043D\u0430\u043B.";
    steps.append(first, second, third);
    results.replaceChildren(steps);
    actions.replaceChildren();
    const copy = button(actions, "\u041A\u043E\u043F\u0438\u0440\u043E\u0432\u0430\u0442\u044C \u043A\u043E\u043C\u0430\u043D\u0434\u0443", async () => {
      try {
        await navigator.clipboard.writeText(command.textContent ?? "");
        copy.textContent = "\u041A\u043E\u043C\u0430\u043D\u0434\u0430 \u0441\u043A\u043E\u043F\u0438\u0440\u043E\u0432\u0430\u043D\u0430";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(command);
        const selection = document.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
        copy.textContent = "\u041D\u0430\u0436\u043C\u0438\u0442\u0435 Ctrl+C \u0434\u043B\u044F \u043A\u043E\u043F\u0438\u0440\u043E\u0432\u0430\u043D\u0438\u044F";
      }
    });
    copy.dataset.status = "1";
    const cancel = button(actions, "\u041E\u0442\u043C\u0435\u043D\u0438\u0442\u044C \u043E\u0436\u0438\u0434\u0430\u044E\u0449\u0435\u0435 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435", async () => {
      await request("cancel", { plan_id: directory.split(/[\/]/).pop() });
      await poll();
    });
    cancel.dataset.cancel = "1";
    options.alert.scrollIntoView({ block: "nearest" });
  }
  async function poll() {
    if (timer) clearTimeout(timer);
    const data = await request("status");
    if (disposed) return;
    state = data;
    if (refreshStarted && state.phase === "ready" && state.plan && completedPlanId !== state.plan.id) {
      completedPlanId = state.plan.id;
      pending = true;
      syncDisabled();
      try {
        await options.onPlanReady();
      } finally {
        pending = false;
      }
      if (disposed) return;
    }
    options.onModulesUpdated?.(state.updated_modules ?? [], state.plan?.results ?? []);
    render();
    if (state.phase === "checking" || state.execution && !["done", "error", "cancelled"].includes(state.execution.phase)) {
      const refreshStatus = () => {
        poll().catch((error) => {
          if (disposed) return;
          if (!waitingDirectory) return showError(error);
          summary.textContent = "\u0421\u0432\u044F\u0437\u044C \u0441 ComfyUI \u043F\u0440\u0435\u0440\u0432\u0430\u043D\u0430. \u0421\u043B\u0435\u0434\u0438\u0442\u0435 \u0437\u0430 \u0436\u0443\u0440\u043D\u0430\u043B\u043E\u043C \u0432 \u0442\u0435\u0440\u043C\u0438\u043D\u0430\u043B\u0435.";
          const cancel = actions.querySelector('[data-cancel="1"]');
          if (cancel) cancel.disabled = true;
          timer = setTimeout(refreshStatus, 5e3);
        });
      };
      timer = setTimeout(refreshStatus, 2e3);
    }
  }
  async function check() {
    if (timer) clearTimeout(timer);
    options.alert.style.display = "block";
    summary.textContent = "\u041F\u0440\u043E\u0432\u0435\u0440\u043A\u0430 upstream \u0438 \u0437\u0430\u0432\u0438\u0441\u0438\u043C\u043E\u0441\u0442\u0435\u0439\u2026";
    refreshStarted = true;
    await request("check", {});
    await poll();
  }
  async function apply(module) {
    const plan = state?.plan;
    if (!plan || Date.now() / 1e3 > plan.expires_at) throw new Error("\u041F\u043B\u0430\u043D \u0443\u0441\u0442\u0430\u0440\u0435\u043B. \u041F\u043E\u0432\u0442\u043E\u0440\u0438\u0442\u0435 \u043F\u0440\u043E\u0432\u0435\u0440\u043A\u0443.");
    const changes = (module?.additions ?? plan.batch.additions).map((item) => `${item.name}==${item.version}`).join(", ");
    const selection = module ? module.module : `${plan.batch_count} \u043C\u043E\u0434\u0443\u043B\u0435\u0439`;
    const reinstall = module?.status === "reinstall";
    const replacements = module?.replacements ?? [];
    const upgrade = module?.status === "conditional" || reinstall && replacements.length > 0;
    if (upgrade && !replacements.length) throw new Error("\u041D\u0435\u0442 \u043F\u0440\u043E\u0432\u0435\u0440\u0435\u043D\u043D\u043E\u0433\u043E \u0441\u043F\u0438\u0441\u043A\u0430 \u0437\u0430\u043C\u0435\u043D");
    const details = upgrade ? "\u0417\u0430\u043C\u0435\u043D\u0430 \u043F\u0430\u043A\u0435\u0442\u043E\u0432 \u0432 \u043E\u0431\u0449\u0435\u043C \u043E\u043A\u0440\u0443\u0436\u0435\u043D\u0438\u0438:\n" + replacements.map((item) => `${item.name}: ${item.before} \u2192 ${item.version}`).join("\n") + "\n\u041F\u043E\u0442\u0440\u0435\u0431\u0443\u0435\u0442\u0441\u044F \u043E\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u044C ComfyUI. \u0411\u0443\u0434\u0435\u0442 \u0441\u043E\u0437\u0434\u0430\u043D\u0430 \u043A\u043E\u043F\u0438\u044F Conda. \u0412\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u043E\u043A\u0440\u0443\u0436\u0435\u043D\u0438\u044F \u0432\u0440\u0443\u0447\u043D\u0443\u044E." : reinstall ? "\u041F\u0435\u0440\u0435\u0443\u0441\u0442\u0430\u043D\u043E\u0432\u043A\u0430 \u043D\u0430\u0447\u043D\u0451\u0442\u0441\u044F \u0441\u0440\u0430\u0437\u0443. \u041D\u0435 \u0437\u0430\u043F\u0443\u0441\u043A\u0430\u0439\u0442\u0435 \u0433\u0435\u043D\u0435\u0440\u0430\u0446\u0438\u044E. \u041F\u043E\u0441\u043B\u0435 \u0437\u0430\u0432\u0435\u0440\u0448\u0435\u043D\u0438\u044F \u043F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI." : "\u041F\u043E\u0441\u043B\u0435 \u0437\u0430\u0432\u0435\u0440\u0448\u0435\u043D\u0438\u044F \u043F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI.";
    const question = reinstall ? `\u041F\u0435\u0440\u0435\u0443\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u044C \u043C\u043E\u0434\u0443\u043B\u044C ${selection}?
\u0418\u0441\u0442\u043E\u0440\u0438\u044F \u0440\u0435\u043F\u043E\u0437\u0438\u0442\u043E\u0440\u0438\u044F \u0438\u0437\u043C\u0435\u043D\u0435\u043D\u0430. \u041E\u0431\u0449\u0435\u0433\u043E \u043F\u0440\u0435\u0434\u043A\u0430 \u043D\u0435\u0442.
${module?.before?.slice(0, 12)} \u2192 ${module?.target?.slice(0, 12)}
\u041F\u0440\u0435\u0436\u043D\u0438\u0439 \u043A\u0430\u0442\u0430\u043B\u043E\u0433 \u0431\u0443\u0434\u0435\u0442 \u0441\u043E\u0445\u0440\u0430\u043D\u0451\u043D \u0446\u0435\u043B\u0438\u043A\u043E\u043C. \u041C\u043E\u0434\u0435\u043B\u0438 \u0438 \u043D\u0430\u0441\u0442\u0440\u043E\u0439\u043A\u0438 \u043E\u0441\u0442\u0430\u043D\u0443\u0442\u0441\u044F \u0432 \u0440\u0435\u0437\u0435\u0440\u0432\u043D\u043E\u0439 \u043A\u043E\u043F\u0438\u0438.` : `\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C ${selection}?`;
    if (!confirm(`${question}
\u0414\u043E\u0431\u0430\u0432\u043B\u0435\u043D\u0438\u0435 \u043F\u0430\u043A\u0435\u0442\u043E\u0432: ${changes || "\u043D\u0435 \u0442\u0440\u0435\u0431\u0443\u0435\u0442\u0441\u044F"}.
${details}`)) return;
    applying = true;
    syncDisabled();
    try {
      await request("apply", {
        plan_id: plan.id,
        module: module?.module,
        mode: reinstall ? "reinstall" : upgrade ? "upgrade" : "checked",
        ...reinstall ? { confirm_target: module?.target } : {},
        confirmed: true,
        ...upgrade ? { confirm_replacements: replacements } : {}
      });
      queued = true;
      await poll();
    } finally {
      applying = false;
      syncDisabled();
    }
  }
  function render() {
    if (!state) return;
    options.alert.style.display = "block";
    const waiting = state.execution?.phase === "waiting_for_shutdown";
    options.alert.classList.toggle("alexz-waiting-shutdown", waiting);
    host.hidden = !waiting;
    if (!waiting && waitingDirectory) {
      waitingDirectory = "";
      actions.replaceChildren();
      results.replaceChildren();
    }
    summary.textContent = state.phase === "checking" ? state.message : state.phase === "error" ? "\u041E\u0448\u0438\u0431\u043A\u0430 \u043F\u0440\u043E\u0432\u0435\u0440\u043A\u0438. \u041F\u043E\u0434\u0440\u043E\u0431\u043D\u043E\u0441\u0442\u0438 \u0432 \u043A\u043E\u043D\u0441\u043E\u043B\u0438 ComfyUI." : "\u041F\u0440\u043E\u0432\u0435\u0440\u043A\u0430 \u0435\u0449\u0451 \u043D\u0435 \u0437\u0430\u043F\u0443\u0441\u043A\u0430\u043B\u0430\u0441\u044C";
    if (state.plan) {
      const changed = state.plan.results.filter((item) => item.before && item.target && item.before !== item.target).length;
      const conditional = state.plan.results.filter((item) => item.status === "conditional").length;
      const rewritten = state.plan.results.filter((item) => item.history_changed).map((item) => item.module);
      summary.textContent = `\u041D\u0430\u0439\u0434\u0435\u043D\u043E \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0439: ${changed} \u043C\u043E\u0434\u0443\u043B\u0435\u0439.` + (conditional ? ` \u041E\u0442\u0434\u0435\u043B\u044C\u043D\u043E \u0441 \u0437\u0430\u043C\u0435\u043D\u043E\u0439 \u043F\u0430\u043A\u0435\u0442\u043E\u0432: ${conditional}.` : "") + (rewritten.length ? `
\u0418\u0441\u0442\u043E\u0440\u0438\u044F \u0440\u0435\u043F\u043E\u0437\u0438\u0442\u043E\u0440\u0438\u044F \u0438\u0437\u043C\u0435\u043D\u0435\u043D\u0430 \u2014 ${rewritten.join(", ")}` : "");
    }
    queued = Boolean(state.execution && !["done", "error", "cancelled"].includes(state.execution.phase));
    if (state.execution && !(state.plan && state.execution.phase === "done")) {
      summary.textContent = state.execution.phase === "done" ? "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0437\u0430\u0432\u0435\u0440\u0448\u0435\u043D\u043E. \u041F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI." : state.execution.phase === "error" ? "\u041E\u0448\u0438\u0431\u043A\u0430 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F. \u041F\u043E\u0434\u0440\u043E\u0431\u043D\u043E\u0441\u0442\u0438 \u0432 \u043A\u043E\u043D\u0441\u043E\u043B\u0438 ComfyUI." : state.execution.phase === "cancelled" ? "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u043E\u0442\u043C\u0435\u043D\u0435\u043D\u043E." : "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0432\u044B\u043F\u043E\u043B\u043D\u044F\u0435\u0442\u0441\u044F. \u0425\u043E\u0434 \u0440\u0430\u0431\u043E\u0442\u044B \u2014 \u0432 \u043A\u043E\u043D\u0441\u043E\u043B\u0438 ComfyUI.";
      if (state.execution.phase === "done" && state.execution.reinstalled_module) {
        summary.textContent = `\u2705 \u041C\u043E\u0434\u0443\u043B\u044C ${state.execution.reinstalled_module} \u043F\u0435\u0440\u0435\u0443\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D. \u041F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI.`;
      }
      if (state.execution.phase === "waiting_for_shutdown") {
        summary.textContent = "\u26A0 \u0422\u0440\u0435\u0431\u0443\u0435\u0442\u0441\u044F \u0434\u0435\u0439\u0441\u0442\u0432\u0438\u0435 \u2014 \u043E\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u0435 ComfyUI";
        showShutdownSteps(state.execution.directory);
      }
    }
    if (state.execution?.phase === "rollback") summary.textContent = "\u041E\u0448\u0438\u0431\u043A\u0430 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F. \u0412\u043E\u0441\u0441\u0442\u0430\u043D\u0430\u0432\u043B\u0438\u0432\u0430\u044E\u0442\u0441\u044F \u043A\u043E\u0434 \u0438 \u043F\u0430\u043A\u0435\u0442\u044B\u2026";
    if (state.execution?.phase === "cleanup") summary.textContent = "\u041E\u0447\u0438\u0441\u0442\u043A\u0430 \u043A\u043E\u043F\u0438\u0439 Conda\u2026";
    if (state.execution?.phase === "error" && state.execution.rollback) {
      summary.textContent = state.execution.rollback === "verified" ? "\u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u043D\u0435 \u0443\u0434\u0430\u043B\u043E\u0441\u044C. \u0418\u0441\u0445\u043E\u0434\u043D\u043E\u0435 \u0441\u043E\u0441\u0442\u043E\u044F\u043D\u0438\u0435 \u0432\u043E\u0441\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u043E \u0438 \u043F\u0440\u043E\u0432\u0435\u0440\u0435\u043D\u043E." : "\u041E\u0442\u043A\u0430\u0442 \u043D\u0435 \u043F\u043E\u0434\u0442\u0432\u0435\u0440\u0436\u0434\u0451\u043D. \u041F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 worker.log \u043F\u0435\u0440\u0435\u0434 \u043F\u043E\u0432\u0442\u043E\u0440\u043D\u044B\u043C \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435\u043C.";
      if (state.execution.backup_retained) summary.textContent += " \u041A\u043E\u043F\u0438\u044F Conda \u0441\u043E\u0445\u0440\u0430\u043D\u0435\u043D\u0430.";
    }
    if (state.execution?.phase === "done" && state.execution.message.includes("\u041E\u0448\u0438\u0431\u043A\u0430 \u043E\u0447\u0438\u0441\u0442\u043A\u0438")) {
      summary.textContent += " \u041E\u0448\u0438\u0431\u043A\u0430 \u043E\u0447\u0438\u0441\u0442\u043A\u0438 \u043A\u043E\u043F\u0438\u0439 Conda. \u041F\u0440\u043E\u0432\u0435\u0440\u044C\u0442\u0435 worker.log.";
    }
    renderSelectedCard();
    syncDisabled();
  }
  function renderConflict(card, item) {
    const issue = item.conflict;
    const panel = document.createElement("div");
    panel.className = "alexz-version-conflict";
    panel.onclick = (event) => event.stopPropagation();
    const lines = ["\u041A\u043E\u043D\u0444\u043B\u0438\u043A\u0442 \u0437\u0430\u0432\u0438\u0441\u0438\u043C\u043E\u0441\u0442\u0435\u0439"];
    if (issue) {
      lines.push(
        `\u0422\u0440\u0435\u0431\u0443\u0435\u0442\u0441\u044F ${issue.name}${issue.required}, \u0443\u0441\u0442\u0430\u043D\u043E\u0432\u043B\u0435\u043D\u043E ${issue.installed}`,
        `${issue.owner} ${issue.owner_version} \u0442\u0440\u0435\u0431\u0443\u0435\u0442 ${issue.name}${issue.constraint}`,
        `\u0417\u0430\u0432\u0438\u0441\u0438\u043C\u044B\u0445 Python-\u043F\u0430\u043A\u0435\u0442\u043E\u0432 \u2014 ${issue.consumers.length}` + (issue.consumers.length ? " (" + issue.consumers.join(", ") + ")" : ""),
        `\u0418\u043C\u043F\u043E\u0440\u0442\u043E\u0432 \u0432 \u043D\u043E\u0434\u0430\u0445 \u2014 ${issue.imports.length}` + (issue.partial ? " (\u043D\u0435\u043F\u043E\u043B\u043D\u044B\u0439 \u043F\u043E\u0438\u0441\u043A)" : "")
      );
      for (const use of issue.imports.slice(0, 5)) {
        lines.push(`${use.path}:${use.line} \u2014 ${use.guarded ? "\u0441 \u043E\u0431\u0440\u0430\u0431\u043E\u0442\u043A\u043E\u0439 ImportError" : "\u043F\u0440\u044F\u043C\u043E\u0439 \u0438\u043C\u043F\u043E\u0440\u0442"}`);
      }
      if (issue.imports.length > 5) lines.push(`\u0415\u0449\u0451 \u0438\u043C\u043F\u043E\u0440\u0442\u043E\u0432 \u2014 ${issue.imports.length - 5}`);
      if (!issue.partial && !issue.consumers.length && issue.imports.every((use) => use.guarded)) {
        lines.push("\u0412\u043E\u0437\u043C\u043E\u0436\u043D\u043E, \u043F\u0430\u043A\u0435\u0442 \u043D\u0435 \u0438\u0441\u043F\u043E\u043B\u044C\u0437\u0443\u0435\u0442\u0441\u044F. \u0421\u0442\u0430\u0442\u0438\u0447\u0435\u0441\u043A\u0438\u0439 \u043F\u043E\u0438\u0441\u043A \u043D\u0435 \u0433\u0430\u0440\u0430\u043D\u0442\u0438\u0440\u0443\u0435\u0442 \u0431\u0435\u0437\u043E\u043F\u0430\u0441\u043D\u043E\u0441\u0442\u044C \u0443\u0434\u0430\u043B\u0435\u043D\u0438\u044F.");
      }
    } else {
      lines.push(item.reasons.join("\n").slice(0, 400));
    }
    const candidate = item.compatible;
    if (candidate) lines.push(`\u0421\u043E\u0432\u043C\u0435\u0441\u0442\u0438\u043C\u0430\u044F \u0432\u0435\u0440\u0441\u0438\u044F \u2014 ${candidate.version || "\u0431\u0435\u0437 \u043D\u043E\u043C\u0435\u0440\u0430"} (${candidate.target.slice(0, 10)})`);
    panel.textContent = lines.join("\n");
    card.append(panel);
  }
  async function applyCompatible(item) {
    const plan = state?.plan;
    const candidate = item.compatible;
    if (!plan || !candidate || Date.now() / 1e3 > plan.expires_at) throw new Error("\u041F\u043E\u0432\u0442\u043E\u0440\u0438\u0442\u0435 \u043F\u0440\u043E\u0432\u0435\u0440\u043A\u0443.");
    const label = [candidate.version, candidate.target.slice(0, 12)].filter(Boolean).join(" \xB7 ");
    if (!confirm(`\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C ${item.module} \u0434\u043E \u0441\u043E\u0432\u043C\u0435\u0441\u0442\u0438\u043C\u043E\u0439 \u0432\u0435\u0440\u0441\u0438\u0438 ${label}?
\u041F\u0430\u043A\u0435\u0442\u044B Python \u043E\u0441\u0442\u0430\u043D\u0443\u0442\u0441\u044F \u0431\u0435\u0437 \u0438\u0437\u043C\u0435\u043D\u0435\u043D\u0438\u0439. \u041F\u043E\u0441\u043B\u0435\u0434\u043D\u044F\u044F \u0432\u0435\u0440\u0441\u0438\u044F \u043F\u043E-\u043F\u0440\u0435\u0436\u043D\u0435\u043C\u0443 \u0437\u0430\u0431\u043B\u043E\u043A\u0438\u0440\u043E\u0432\u0430\u043D\u0430. \u041F\u043E\u0441\u043B\u0435 \u043E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u044F \u043F\u0435\u0440\u0435\u0437\u0430\u043F\u0443\u0441\u0442\u0438\u0442\u0435 ComfyUI.`)) return;
    applying = true;
    syncDisabled();
    try {
      await request("apply", {
        plan_id: plan.id,
        module: item.module,
        mode: "compatible",
        confirm_target: candidate.target,
        confirmed: true
      });
      queued = true;
      await poll();
    } finally {
      applying = false;
      syncDisabled();
    }
  }
  function renderSelectedCard() {
    selectedCard?.querySelector(".alexz-module-update-button")?.remove();
    selectedCard?.querySelector(".alexz-version-conflict")?.remove();
    if (!selectedCard?.isConnected) return;
    const status = selectedCard.querySelector(".alexz-module-runtime-status");
    if (status) {
      if (!status.dataset.originalHtml) {
        status.dataset.originalHtml = status.innerHTML;
        status.dataset.originalClass = status.className;
      }
      if (state?.restart_required_modules?.includes(selectedModule)) {
        status.classList.remove("ok", "unknown");
        status.classList.add("warn");
        const value = status.querySelector("span:last-child");
        if (value) value.textContent = "\u0422\u0440\u0435\u0431\u0443\u0435\u0442\u0441\u044F \u043F\u0435\u0440\u0435\u0437\u0430\u0433\u0440\u0443\u0437\u043A\u0430";
      } else {
        status.innerHTML = status.dataset.originalHtml;
        status.className = status.dataset.originalClass ?? status.className;
      }
    }
    const item = state?.plan?.results.find((item2) => item2.module === selectedModule);
    if (!item?.before || !item.target || item.before === item.target) return;
    if (item.status === "risk" && (item.conflict || item.compatible)) {
      renderConflict(selectedCard, item);
      if (item.compatible) {
        const action2 = button(selectedCard, "\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C \u0434\u043E \u0441\u043E\u0432\u043C\u0435\u0441\u0442\u0438\u043C\u043E\u0439 \u0432\u0435\u0440\u0441\u0438\u0438", () => applyCompatible(item));
        action2.classList.add("alexz-module-update-button");
        action2.dataset.checked = "1";
        return;
      }
    }
    const conditional = item.status === "conditional";
    const reinstall = item.status === "reinstall";
    const action = button(selectedCard, reinstall ? "\u041F\u0435\u0440\u0435\u0443\u0441\u0442\u0430\u043D\u043E\u0432\u0438\u0442\u044C \u043C\u043E\u0434\u0443\u043B\u044C" : conditional ? "\u{1F7E1} \u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C \u0441 \u0437\u0430\u043C\u0435\u043D\u043E\u0439 \u043F\u0430\u043A\u0435\u0442\u043E\u0432" : "\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C \u043C\u043E\u0434\u0443\u043B\u044C", () => apply(item));
    action.classList.add("alexz-module-update-button");
    action.dataset.checked = item.status === "safe" || conditional || reinstall ? "1" : "0";
    if (conditional || reinstall) action.title = item.reasons.join("\n");
    else if (item.status !== "safe") {
      action.textContent = item.status === "unknown" ? "\u041F\u0440\u043E\u0432\u0435\u0440\u043A\u0430 \u043D\u0435 \u0437\u0430\u0432\u0435\u0440\u0448\u0435\u043D\u0430" : "\u{1F534} \u041E\u0431\u043D\u043E\u0432\u043B\u0435\u043D\u0438\u0435 \u0437\u0430\u0431\u043B\u043E\u043A\u0438\u0440\u043E\u0432\u0430\u043D\u043E";
      action.title = item.reasons.join("\n") || "\u041F\u043E\u0434\u0440\u043E\u0431\u043D\u043E\u0441\u0442\u0438 \u0432 \u043A\u043E\u043D\u0441\u043E\u043B\u0438 ComfyUI";
    }
  }
  const updateButton = button(options.alert, "\u041E\u0431\u043D\u043E\u0432\u0438\u0442\u044C \u043C\u043E\u0434\u0443\u043B\u0438 (0)", () => apply());
  options.alert.style.display = "block";
  syncDisabled();
  const renderModuleCard = (container, module) => {
    if (disposed) return;
    selectedCard = container;
    selectedModule = module;
    container?.querySelector(".alexz-module-update")?.remove();
    renderSelectedCard();
    syncDisabled();
  };
  const refresh = async () => {
    if (pending || queued || disposed || state?.phase === "checking") return;
    pending = true;
    syncDisabled();
    try {
      await check();
    } catch (error) {
      if (!disposed) showError(error);
    } finally {
      pending = false;
      if (!disposed) syncDisabled();
    }
  };
  const dispose = () => {
    disposed = true;
    controller.abort();
    if (timer) clearTimeout(timer);
    updateButton.remove();
    unlock();
    selectedCard?.querySelector(".alexz-module-update")?.remove();
    selectedCard?.querySelector(".alexz-module-update-button")?.remove();
    selectedCard?.querySelector(".alexz-version-conflict")?.remove();
    options.alert.classList.remove("alexz-update-summary", "alexz-waiting-shutdown");
    backups.remove();
    host.remove();
  };
  void poll().catch((error) => {
    if (!disposed) showError(error);
  });
  return { refresh, dispose, renderModuleCard };
}
export {
  mountModuleUpdates
};
//# sourceMappingURL=module_updates.js.map
