/** Dependency-aware update controls for the existing Module Node Picker. */

type ModuleStatus = "safe" | "conditional" | "reinstall" | "risk" | "unknown" | "blocked" | "up_to_date";
interface Addition { name: string; version: string }
interface Conflict {
  name: string;
  installed: string;
  required: string;
  owner: string;
  owner_version: string;
  constraint: string;
  consumers: string[];
  imports: { path: string; line: number; guarded: boolean }[];
  partial: boolean;
}
interface ModulePlan {
  conflict?: Conflict;
  compatible?: { target: string; version: string };
  module: string;
  status: ModuleStatus;
  reasons: string[];
  requirements_changed: boolean | null;
  history_changed?: boolean;
  additions: Addition[];
  replacements?: (Addition & { before: string })[];
  before?: string;
  target?: string;
  diff: string;
}
interface UpdatePlan {
  id: string;
  expires_at: number;
  results: ModulePlan[];
  counts: Record<ModuleStatus, number>;
  batch_count: number;
  batch_error: string;
  batch: { additions: Addition[] };
  baseline: string[];
}
interface Backup { id: string; timestamp: number; modules: string[]; phase: "done" | "error"; bytes: number }
interface PlanState {
  phase: "idle" | "checking" | "ready" | "error";
  message: string;
  plan: UpdatePlan | null;
  updated_modules?: string[];
  restart_required_modules?: string[];
  execution?: { phase: string; message: string; directory: string; reinstalled_module?: string; rollback?: "verified" | "incomplete"; backup_retained?: boolean };
}
interface Options {
  fetchApi: (route: string, options?: RequestInit) => Promise<Response>;
  refreshButton: HTMLButtonElement;
  alert: HTMLElement;
  alertText: HTMLElement;
  onPlanReady: () => Promise<unknown>;
  onModulesUpdated?: (modules: string[], results: ModulePlan[]) => void;
  confirm?: (message: string) => boolean;
}
/** Mount isolated controls, retaining no global state and starting no update on load. */
export function mountModuleUpdates(root: HTMLElement, options: Options): { refresh: () => Promise<void>; dispose: () => void; renderModuleCard: (container: HTMLElement | null, module: string) => void } {
  const document = root.ownerDocument;
  const host = document.createElement("section");
  host.className = "alexz-update-planner";
  host.setAttribute("aria-label", "Обновления модулей с проверкой зависимостей");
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
  heading.textContent = "Резервные копии окружения Conda";
  const content = document.createElement("div");
  const notice = document.createElement("div");
  notice.setAttribute("role", "status");
  backups.append(heading, notice, content);
  options.alert.after(backups);
  let loadingBackups = false;
  backups.ontoggle = () => { if (backups.open && !pending) void loadBackups(); };

  let disposed = false;
  let pending = false;
  let queued = false;
  let state: PlanState | null = null;
  let selectedCard: HTMLElement | null = null;
  let selectedModule = "";
  let applying = false;
  const frozenControls = new Map<HTMLInputElement | HTMLSelectElement | HTMLButtonElement, boolean>();
  let refreshStarted = false;
  let completedPlanId = "";
  let timer: ReturnType<typeof setTimeout> | null = null;
  const controller = new AbortController();
  const confirm = options.confirm ?? ((message: string) => window.confirm(message));

  /** Create an action with compact failure feedback. */
  function button(parent: HTMLElement, text: string, action: () => Promise<void>): HTMLButtonElement {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "alexz-mod-picker-btn-small";
    node.textContent = text;
    node.onclick = async (event) => {
      event.stopPropagation();
      if (pending || disposed || (queued && node.dataset.cancel !== "1" && node.dataset.status !== "1")) return;
      pending = true;
      syncDisabled();
      try { await action(); }
      catch (error) {
        if (!disposed) showError(error);
      } finally {
        pending = false;
        if (!disposed) syncDisabled();
      }
    };
    parent.append(node);
    return node;
  }

  /** Restore existing control states before applying the next update lock. */
  function unlock(): void {
    root.inert = false;
    root.removeAttribute("aria-busy");
    for (const [node, disabled] of frozenControls) node.disabled = disabled;
    frozenControls.clear();
  }

  /** Freeze the entire picker during an update, including module selection. */
  function syncDisabled(): void {
    unlock();
    for (const control of backups.querySelectorAll<HTMLSelectElement | HTMLButtonElement>("select, button")) {
      control.disabled = pending || queued || loadingBackups || state?.phase === "checking";
    }
    options.refreshButton.disabled = pending || queued || state?.phase === "checking";
    updateButton.hidden = state?.phase !== "ready" || !state.plan || pending || queued;
    updateButton.textContent = `Обновить модули (${state?.plan?.batch_count ?? 0})`;
    updateButton.disabled = pending || queued || !state?.plan || state.plan.batch_count === 0
      || Boolean(state.plan.batch_error) || Date.now() / 1000 > state.plan.expires_at;
    updateButton.title = updateButton.disabled ? "Нет проверенных обновлений; подробности в консоли ComfyUI" : "";
    const individual = selectedCard?.querySelector<HTMLButtonElement>(".alexz-module-update-button");
    if (individual) individual.disabled = pending || queued || state?.phase !== "ready" || !state.plan
      || individual.dataset.checked !== "1" || Date.now() / 1000 > state.plan.expires_at;
    if (applying || (queued && state?.execution?.phase !== "waiting_for_shutdown")) {
      for (const node of root.querySelectorAll<HTMLInputElement | HTMLSelectElement | HTMLButtonElement>("input, select, button, textarea")) {
        frozenControls.set(node, node.disabled);
        node.disabled = true;
      }
      root.inert = true;
      root.setAttribute("aria-busy", "true");
    }
  }

  /** Keep technical error details in the console instead of the picker. */
  function showError(error: unknown): void {
    console.error("[ALEXZ_tools] Обновление модулей:", error);
    summary.textContent = "Ошибка. Подробности в консоли ComfyUI.";
  }

  /** Use ComfyUI's transport and a bounded request with explicit mutation headers. */
  async function request(route: string, payload?: object): Promise<Record<string, unknown>> {
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(route === "backups" ? (payload ? 1810000 : 120000) : 15000)]);
    const response = await options.fetchApi(`/alexz_tools/update_plan_${route}`, {
      signal, cache: "no-store",
      ...(payload ? { method: "POST", headers: { "Content-Type": "application/json", "X-Alexz-Update": "1" },
        body: JSON.stringify(payload) } : {}),
    });
    if (response.status === 404) throw new Error("Новые backend routes ещё не загружены. Перезапустите ComfyUI.");
    const data = await response.json() as Record<string, unknown>;
    if (!response.ok || data.error) throw new Error(String(data.error ?? `HTTP ${response.status}`));
    return data;
  }

  /** Read clone sizes on demand and refresh after a confirmed operation. */
  async function loadBackups(payload?: object): Promise<void> {
    if (loadingBackups || disposed) return;
    loadingBackups = true;
    syncDisabled();
    try {
      if (payload) {
        notice.textContent = "Выполняется операция с резервной копией…";
        await request("backups", payload);
      }
      notice.textContent = "Подсчёт размера копий…";
      const data = await request("backups");
      if (disposed) return;
      content.replaceChildren();
      const items = data.items as Backup[];
      const modes = document.createElement("select");
      modes.setAttribute("aria-label", "Хранение резервных копий");
      for (const [value, label] of Object.entries({
        delete_on_success: "Удалять после успеха или проверенного отката",
        manual: "Удалять вручную", keep_last: "Хранить последнюю успешную",
        keep_3_days: "Хранить 3 дня", keep_7_days: "Хранить 7 дней",
      })) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = label;
        modes.append(option);
      }
      modes.value = String(data.policy);
      content.append(modes);
      button(content, "Применить", async () => {
        if (modes.value === data.policy) return;
        const rule = modes.value === "manual" ? "Автоматическая очистка будет отключена."
          : modes.value === "delete_on_success" ? "Копия текущего задания будет удалена после успеха или проверенного отката, до перезапуска ComfyUI. Ранее созданные копии сохранятся."
          : modes.value === "keep_last" ? "Старые успешные копии будут удалены после создания новой успешной копии."
          : "При запуске ComfyUI и после успешных обновлений удаляются все успешные копии старше выбранного срока, включая последнюю.";
        if (confirm(modes.selectedOptions[0].textContent + "\n" + rule)) {
          await loadBackups({ action: "policy", policy: modes.value, confirmed: true });
        } else modes.value = String(data.policy);
      });
      notice.textContent = items.length ? "При неполном откате сохраните копию до восстановления." : "Резервных копий нет.";
      for (const item of items) {
        const row = document.createElement("div");
        const date = new Date(item.timestamp * 1000).toLocaleString("ru-RU");
        const size = (item.bytes / 2 ** 30).toLocaleString("ru-RU", { maximumFractionDigits: 2 });
        const failed = item.phase === "error";
        row.textContent = `${item.modules.join(", ")} · ${date} · ≈ ${size} ГиБ · ${failed ? "Ошибка обновления" : "Успешно"}`;
        button(row, "Удалить резервную копию", async () => {
          const warning = failed ? "Обновление завершилось ошибкой. Копия может понадобиться для восстановления!\n" : "";
          if (confirm(warning + `Безвозвратно удалить копию Conda для ${item.modules.join(", ")} от ${date}?\n${item.id}`)) {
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

  /** Keep the command selectable across polls until the waiting job changes. */
  function showShutdownSteps(directory: string): void {
    if (waitingDirectory === directory) {
      const cancel = actions.querySelector<HTMLButtonElement>('[data-cancel="1"]');
      if (cancel) cancel.disabled = false;
      return;
    }
    waitingDirectory = directory;
    const steps = document.createElement("ol");
    const command = document.createElement("code");
    command.textContent = "tail -f -- '" + directory.replaceAll("'", "'\\''") + "/worker.log'";
    const first = document.createElement("li");
    first.append("В отдельном терминале откройте журнал. Оставьте его открытым.", command);
    const second = document.createElement("li");
    second.textContent = "Сохраните workflow. В терминале запуска ComfyUI нажмите Ctrl+C. Не прерывайте tail и не используйте Restart в Manager.";
    const third = document.createElement("li");
    third.textContent = "Установка начнётся после остановки сервера. Дождитесь [done] в журнале и запустите ComfyUI. При [error] проверьте журнал.";
    steps.append(first, second, third);
    results.replaceChildren(steps);
    actions.replaceChildren();
    const copy = button(actions, "Копировать команду", async () => {
      try {
        await navigator.clipboard.writeText(command.textContent ?? "");
        copy.textContent = "Команда скопирована";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(command);
        const selection = document.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
        copy.textContent = "Нажмите Ctrl+C для копирования";
      }
    });
    copy.dataset.status = "1";
    const cancel = button(actions, "Отменить ожидающее обновление", async () => {
      await request("cancel", { plan_id: directory.split(/[\/]/).pop() });
      await poll();
    });
    cancel.dataset.cancel = "1";
    options.alert.scrollIntoView({ block: "nearest" });
  }

  /** Refresh progress, rescheduling only while this panel is alive. */
  async function poll(): Promise<void> {
    if (timer) clearTimeout(timer);
    const data = await request("status");
    if (disposed) return;
    state = data as unknown as PlanState;
    if (refreshStarted && state.phase === "ready" && state.plan && completedPlanId !== state.plan.id) {
      completedPlanId = state.plan.id;
      pending = true;
      syncDisabled();
      try { await options.onPlanReady(); }
      finally { pending = false; }
      if (disposed) return;
    }
    options.onModulesUpdated?.(state.updated_modules ?? [], state.plan?.results ?? []);
    render();
    if (state.phase === "checking" || (state.execution && !["done", "error", "cancelled"].includes(state.execution.phase))) {
      const refreshStatus = () => {
        poll().catch((error: Error) => {
          if (disposed) return;
          if (!waitingDirectory) return showError(error);
          summary.textContent = "Связь с ComfyUI прервана. Следите за журналом в терминале.";
          const cancel = actions.querySelector<HTMLButtonElement>('[data-cancel="1"]');
          if (cancel) cancel.disabled = true;
          timer = setTimeout(refreshStatus, 5000);
        });
      };
      timer = setTimeout(refreshStatus, 2000);
    }
  }

  /** Start an explicit network and requirements check without installing anything. */
  async function check(): Promise<void> {
    if (timer) clearTimeout(timer);

    options.alert.style.display = "block";
    summary.textContent = "Проверка upstream и зависимостей…";
    refreshStarted = true;
    await request("check", {});
    await poll();
  }

  /** Execute a checked module or batch while locking all picker interactions. */
  async function apply(module?: ModulePlan): Promise<void> {
    const plan = state?.plan;
    if (!plan || Date.now() / 1000 > plan.expires_at) throw new Error("План устарел. Повторите проверку.");
    const changes = (module?.additions ?? plan.batch.additions).map(item => `${item.name}==${item.version}`).join(", ");
    const selection = module ? module.module : `${plan.batch_count} модулей`;
    const reinstall = module?.status === "reinstall";
    const replacements = module?.replacements ?? [];
    const upgrade = module?.status === "conditional" || (reinstall && replacements.length > 0);
    if (upgrade && !replacements.length) throw new Error("Нет проверенного списка замен");
    const details = upgrade
      ? "Замена пакетов в общем окружении:\n" + replacements.map(item => `${item.name}: ${item.before} → ${item.version}`).join("\n")
        + "\nПотребуется остановить ComfyUI. Будет создана копия Conda. Восстановление окружения вручную."
      : reinstall ? "Переустановка начнётся сразу. Не запускайте генерацию. После завершения перезапустите ComfyUI."
        : "После завершения перезапустите ComfyUI.";
    const question = reinstall
      ? `Переустановить модуль ${selection}?\nИстория репозитория изменена. Общего предка нет.\n`
        + `${module?.before?.slice(0, 12)} → ${module?.target?.slice(0, 12)}\n`
        + "Прежний каталог будет сохранён целиком. Модели и настройки останутся в резервной копии."
      : `Обновить ${selection}?`;
    if (!confirm(`${question}\nДобавление пакетов: ${changes || "не требуется"}.\n${details}`)) return;
    applying = true;
    syncDisabled();
    try {
      await request("apply", { plan_id: plan.id, module: module?.module, mode: reinstall ? "reinstall" : upgrade ? "upgrade" : "checked",
        ...(reinstall ? { confirm_target: module?.target } : {}),
        confirmed: true, ...(upgrade ? { confirm_replacements: replacements } : {}) });
      queued = true;
      await poll();
    } finally {
      applying = false;
      syncDisabled();
    }
  }

  /** Render only a compact summary, keeping diagnostics in the main console. */
  function render(): void {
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
    summary.textContent = state.phase === "checking" ? state.message
      : state.phase === "error" ? "Ошибка проверки. Подробности в консоли ComfyUI."
      : "Проверка ещё не запускалась";
    if (state.plan) {
      const changed = state.plan.results.filter(item => item.before && item.target && item.before !== item.target).length;
      const conditional = state.plan.results.filter(item => item.status === "conditional").length;
      const rewritten = state.plan.results.filter(item => item.history_changed).map(item => item.module);
      summary.textContent = `Найдено обновлений: ${changed} модулей.`
        + (conditional ? ` Отдельно с заменой пакетов: ${conditional}.` : "")
        + (rewritten.length ? `\nИстория репозитория изменена — ${rewritten.join(", ")}` : "");
    }
    queued = Boolean(state.execution && !["done", "error", "cancelled"].includes(state.execution.phase));
    if (state.execution && !(state.plan && state.execution.phase === "done")) {
      summary.textContent = state.execution.phase === "done" ? "Обновление завершено. Перезапустите ComfyUI."
        : state.execution.phase === "error" ? "Ошибка обновления. Подробности в консоли ComfyUI."
        : state.execution.phase === "cancelled" ? "Обновление отменено."
        : "Обновление выполняется. Ход работы — в консоли ComfyUI.";
      if (state.execution.phase === "done" && state.execution.reinstalled_module) {
        summary.textContent = `✅ Модуль ${state.execution.reinstalled_module} переустановлен. Перезапустите ComfyUI.`;
      }
      if (state.execution.phase === "waiting_for_shutdown") {
        summary.textContent = "⚠ Требуется действие — остановите ComfyUI";
        showShutdownSteps(state.execution.directory);
      }
    }
    if (state.execution?.phase === "rollback") summary.textContent = "Ошибка обновления. Восстанавливаются код и пакеты…";
    if (state.execution?.phase === "cleanup") summary.textContent = "Очистка копий Conda…";
    if (state.execution?.phase === "error" && state.execution.rollback) {
      summary.textContent = state.execution.rollback === "verified"
        ? "Обновление не удалось. Исходное состояние восстановлено и проверено."
        : "Откат не подтверждён. Проверьте worker.log перед повторным обновлением.";
      if (state.execution.backup_retained) summary.textContent += " Копия Conda сохранена.";
    }
    if (state.execution?.phase === "done" && state.execution.message.includes("Ошибка очистки")) {
      summary.textContent += " Ошибка очистки копий Conda. Проверьте worker.log.";
    }
    renderSelectedCard();
    syncDisabled();
  }

  /** Explain the conflict without treating static analysis as permission to uninstall. */
  function renderConflict(card: HTMLElement, item: ModulePlan): void {
    const issue = item.conflict;
    const panel = document.createElement("div");
    panel.className = "alexz-version-conflict";
    panel.onclick = event => event.stopPropagation();
    const lines = ["Конфликт зависимостей"];
    if (issue) {
      lines.push(`Требуется ${issue.name}${issue.required}, установлено ${issue.installed}`,
        `${issue.owner} ${issue.owner_version} требует ${issue.name}${issue.constraint}`,
        `Зависимых Python-пакетов — ${issue.consumers.length}` + (issue.consumers.length ? " (" + issue.consumers.join(", ") + ")" : ""),
        `Импортов в нодах — ${issue.imports.length}` + (issue.partial ? " (неполный поиск)" : ""));
      for (const use of issue.imports.slice(0, 5)) {
        lines.push(`${use.path}:${use.line} — ${use.guarded ? "с обработкой ImportError" : "прямой импорт"}`);
      }
      if (issue.imports.length > 5) lines.push(`Ещё импортов — ${issue.imports.length - 5}`);
      if (!issue.partial && !issue.consumers.length && issue.imports.every(use => use.guarded)) {
        lines.push("Возможно, пакет не используется. Статический поиск не гарантирует безопасность удаления.");
      }
    } else {
      lines.push(item.reasons.join("\n").slice(0, 400));
    }
    const candidate = item.compatible;
    if (candidate) lines.push(`Совместимая версия — ${candidate.version || "без номера"} (${candidate.target.slice(0, 10)})`);
    panel.textContent = lines.join("\n");
    card.append(panel);
  }

  /** Apply only the exact intermediate revision chosen by the backend. */
  async function applyCompatible(item: ModulePlan): Promise<void> {
    const plan = state?.plan;
    const candidate = item.compatible;
    if (!plan || !candidate || Date.now() / 1000 > plan.expires_at) throw new Error("Повторите проверку.");
    const label = [candidate.version, candidate.target.slice(0, 12)].filter(Boolean).join(" · ");
    if (!confirm(`Обновить ${item.module} до совместимой версии ${label}?\nПакеты Python останутся без изменений. Последняя версия по-прежнему заблокирована. После обновления перезапустите ComfyUI.`)) return;
    applying = true;
    syncDisabled();
    try {
      await request("apply", { plan_id: plan.id, module: item.module, mode: "compatible",
        confirm_target: candidate.target, confirmed: true });
      queued = true;
      await poll();
    } finally {
      applying = false;
      syncDisabled();
    }
  }

  /** Show the selected module's individual update action and any conflict evidence. */
  function renderSelectedCard(): void {
    selectedCard?.querySelector(".alexz-module-update-button")?.remove();
    selectedCard?.querySelector(".alexz-version-conflict")?.remove();
    if (!selectedCard?.isConnected) return;
    const status = selectedCard.querySelector<HTMLElement>(".alexz-module-runtime-status");
    if (status) {
      if (!status.dataset.originalHtml) {
        status.dataset.originalHtml = status.innerHTML;
        status.dataset.originalClass = status.className;
      }
      if (state?.restart_required_modules?.includes(selectedModule)) {
        status.classList.remove("ok", "unknown");
        status.classList.add("warn");
        const value = status.querySelector("span:last-child");
        if (value) value.textContent = "Требуется перезагрузка";
      } else {
        status.innerHTML = status.dataset.originalHtml;
        status.className = status.dataset.originalClass ?? status.className;
      }
    }
    const item = state?.plan?.results.find(item => item.module === selectedModule);
    if (!item?.before || !item.target || item.before === item.target) return;
    if (item.status === "risk" && (item.conflict || item.compatible)) {
      renderConflict(selectedCard, item);
      if (item.compatible) {
        const action = button(selectedCard, "Обновить до совместимой версии", () => applyCompatible(item));
        action.classList.add("alexz-module-update-button");
        action.dataset.checked = "1";
        return;
      }
    }
    const conditional = item.status === "conditional";
    const reinstall = item.status === "reinstall";
    const action = button(selectedCard, reinstall ? "Переустановить модуль" : conditional ? "🟡 Обновить с заменой пакетов" : "Обновить модуль", () => apply(item));
    action.classList.add("alexz-module-update-button");
    action.dataset.checked = item.status === "safe" || conditional || reinstall ? "1" : "0";
    if (conditional || reinstall) action.title = item.reasons.join("\n");
    else if (item.status !== "safe") {
      action.textContent = item.status === "unknown" ? "Проверка не завершена" : "🔴 Обновление заблокировано";
      action.title = item.reasons.join("\n") || "Подробности в консоли ComfyUI";
    }
  }

  const updateButton = button(options.alert, "Обновить модули (0)", () => apply());
  options.alert.style.display = "block";
  syncDisabled();
  const renderModuleCard = (container: HTMLElement | null, module: string) => {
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
    try { await check(); }
    catch (error) {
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
  void poll().catch((error: Error) => { if (!disposed) showError(error); });
  return { refresh, dispose, renderModuleCard };
}
