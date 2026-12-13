"""Apply pinned update plans after revalidating repositories and the environment."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from packaging.utils import canonicalize_name

from . import backups
from .dependencies import Uncheckable, dependency_conflicts, environment_snapshot, peer_requirements, plan_requirements, project_report
from .package_transaction import PackageTransaction, replace, signature
from .planner import check_reinstall_source, git, run
from .reinstall import exchange, stage_checkout
from .worktree import inspect_worktree, prepare_automatic_files, raw_git


def validate_plan(plan: dict) -> None:
    """Reject a stale plan without changing any repository or package."""
    if time.time() > plan["expires_at"]:
        raise Uncheckable("План устарел; повторите проверку")
    snapshot = environment_snapshot()
    if snapshot["fingerprint"] != plan["fingerprint"]:
        raise Uncheckable("Окружение изменилось; повторите проверку")
    for item in plan["modules"]:
        if plan.get("compatible") or item.get("status") == "compatible":
            if (not plan.get("compatible") or item.get("status") != "compatible" or len(plan["modules"]) != 1
                    or plan["report"]["install"] or plan.get("replacements")
                    or item["target"] != plan.get("confirm_target") or item["target"] in {item["before"], item["latest"]}):
                raise Uncheckable("Неверный план совместимой версии")
            roots = plan_requirements(snapshot, plan["report"], item["requirements"], item["constraints"])
            projected = project_report(snapshot, plan["report"], roots)
            if projected["conflicts"]:
                raise Uncheckable("; ".join(projected["conflicts"]))
        if item.get("history_changed") or plan.get("reinstall"):
            if (not plan.get("reinstall") or not item.get("history_changed") or item["status"] != "reinstall"
                    or len(plan["modules"]) != 1 or plan.get("execution_mode") not in {"online", "offline"}
                    or item.get("replacements", []) != plan.get("replacements", [])
                    or item["target"] != plan.get("confirm_target") or plan["report"] != item["report"]
                    or str(Path(item["path"]).parent) not in plan.get("module_roots", [])):
                raise Uncheckable("Нет подтверждения на отдельную переустановку")
        validate_repository(item)
    if plan.get("replacements"):
        if plan.get("execution_mode") != "offline" or len(plan["modules"]) != 1:
            raise Uncheckable("Замена пакетов требует остановки ComfyUI и одного модуля")
        item = plan["modules"][0]
        if item["status"] not in {"conditional", "reinstall"} or not plan.get("peer_dirs"):
            raise Uncheckable("Нет проверенного плана замены")
        directories = set(plan["peer_dirs"])
        for root in plan.get("module_roots", []):
            directories.update(str(path) for path in Path(root).iterdir()
                               if path.is_dir() and not path.is_symlink() and path.name != "__pycache__"
                               and not path.name.startswith(".") and not path.name.endswith(".disabled"))
        peers = peer_requirements(sorted(directories), item["path"])
        roots = plan_requirements(snapshot, plan["report"], item["requirements"], item.get("constraints", []))
        result = project_report(snapshot, plan["report"], roots,
                                upgrades={entry["name"] for entry in plan["replacements"]}, peers=peers)
        if result["replacements"] != plan["replacements"] or result["conflicts"]:
            raise Uncheckable("Список замен изменился или найдены конфликты: " + "; ".join(result["conflicts"]))


def validate_repository(item: dict) -> None:
    """Check one repository immediately before applying its commit."""
    repo = Path(item["path"])
    if repo.is_symlink() or repo.resolve() != repo:
        raise Uncheckable("Путь репозитория заменён symlink")
    if git(repo, "rev-parse", "--show-toplevel") != str(repo.resolve()):
        raise Uncheckable("Изменился путь репозитория")
    if git(repo, "rev-parse", "HEAD") != item["before"]:
        raise Uncheckable(f"{item['module']}: изменилось локальное состояние")
    if item.get("status") == "compatible":
        if git(repo, "rev-parse", "@{u}") != item["latest"]:
            raise Uncheckable("Upstream изменился. Повторите проверку")
        git(repo, "merge-base", "--is-ancestor", item["target"], item["latest"])
    if item.get("history_changed"):
        check_reinstall_source(repo, item)
    else:
        git(repo, "merge-base", "--is-ancestor", item["before"], item["target"])
    working = inspect_worktree(repo, item["before"], item["before"] if item.get("history_changed") else item["target"])
    if working["blockers"]:
        raise Uncheckable("; ".join(working["blockers"]))


def ensure_server_stopped(plan: dict) -> None:
    """Refuse execution if ComfyUI has already restarted on the same local port."""
    for host in ("127.0.0.1", "::1"):
        try:
            connection = socket.create_connection((host, plan.get("port", 8188)), timeout=1)
        except ConnectionRefusedError:
            continue
        except OSError as exc:
            raise Uncheckable("Не удалось подтвердить остановку ComfyUI") from exc
        connection.close()
        raise Uncheckable("ComfyUI уже запущен. Дождитесь завершения worker до запуска сервера")


def ensure_update_allowed(plan: dict) -> None:
    """Require an idle, unchanged server session for immediate execution."""
    if plan.get("execution_mode") != "online":
        ensure_server_stopped(plan)
        return
    session_path = Path(plan["session_path"])
    if session_path.read_text(encoding="utf-8") != plan["server_session"]:
        raise Uncheckable("ComfyUI перезапущен во время обновления; повторите проверку")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(plan['port'])}/queue", timeout=5) as response:
            queue = json.load(response)
        if not isinstance(queue.get("queue_running"), list) or not isinstance(queue.get("queue_pending"), list):
            raise ValueError("Invalid queue response")
    except (OSError, ValueError) as exc:
        raise Uncheckable("Не удалось подтвердить пустую очередь ComfyUI") from exc
    if queue["queue_running"] or queue["queue_pending"]:
        raise Uncheckable("Остановите генерацию и очистите очередь перед обновлением")
    if session_path.read_text(encoding="utf-8") != plan["server_session"]:
        raise Uncheckable("ComfyUI перезапущен во время обновления")


def download_wheels(report: dict, directory: Path) -> list[Path]:
    """Download only the exact SHA256-verified wheel artifacts in the checked plan."""
    files = []
    for item in report["install"]:
        info = item["download_info"]
        url = info["url"]
        parsed = urllib.parse.urlsplit(url)
        digest = info.get("archive_info", {}).get("hashes", {}).get("sha256")
        name = Path(urllib.parse.unquote(parsed.path)).name
        if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org" or not name.endswith(".whl") or not digest:
            raise Uncheckable("План содержит wheel без доверенного URL/SHA256")
        target = directory / name
        with urllib.request.urlopen(url, timeout=60) as response:
            if urllib.parse.urlsplit(response.url).hostname != "files.pythonhosted.org":
                raise Uncheckable("Wheel перенаправлен на другой источник")
            with target.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        with target.open("rb") as stream:
            actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_digest != digest:
            raise Uncheckable("SHA256 wheel не совпадает с планом")
        files.append(target)
    return files


class IncompleteRollback(Uncheckable):
    """Report a failed recovery that still requires manual intervention."""


class RestoredUpdate(Uncheckable):
    """Report a failed update whose original state has been verified."""


def execute(plan: dict, directory: Path, progress) -> None:
    """Apply a pinned plan, backing up the environment before package additions."""
    validate_plan(plan)
    ensure_update_allowed(plan)
    before = environment_snapshot()
    expected = {name: pkg["version"] for name, pkg in before["packages"].items()}
    allowed = {entry["name"]: entry["version"] for entry in plan.get("replacements", [])}
    for entry in plan["report"]["install"]:
        name = canonicalize_name(entry["metadata"]["name"])
        version = entry["metadata"]["version"]
        if name in expected and allowed.get(name) != version:
            raise Uncheckable(f"Не подтверждена замена {name}")
        expected[name] = version
    staged = None
    if plan.get("reinstall"):
        progress("preparing", "Подготавливается отдельная копия проверенной ветки")
        staged = stage_checkout(plan["modules"][0], directory)
    wheels = download_wheels(plan["report"], directory)
    if wheels:
        progress("backup", "Создаётся резервная копия Conda-окружения")
        conda = Path(sys.prefix).parents[1] / "bin" / "conda"
        if not conda.is_file():
            raise Uncheckable("Не найден Conda для резервного копирования")
        run([str(conda), "create", "--yes", "--prefix", str(directory / "environment-backup"),
             "--clone", sys.prefix], timeout=1800)
    applied = []
    automatic = {}
    transaction = None
    try:
        validate_plan(plan)
        ensure_update_allowed(plan)
        for item in plan["modules"]:
            ensure_update_allowed(plan)
            validate_repository(item)
            progress("updating", f"Обновляется {item['module']}")
            repo = Path(item["path"])
            if staged is not None:
                ensure_update_allowed(plan)
                progress("backup", f"Сохраняется полный каталог модуля в {directory / 'module-backup'}")
                exchange(repo, staged, directory / "module-backup")
                applied.append(item)
                continue
            git(repo, "update-ref", f"refs/alexz-backups/{plan['id']}", item["before"])
            working = inspect_worktree(repo, item["before"], item["target"])
            automatic[repo] = working["automatic"]
            with prepare_automatic_files(repo, item["before"], working["automatic"],
                                         directory / "local-files" / item["module"]):
                output = git(repo, "merge", "--ff-only", "--no-overwrite-ignore", item["target"])
                if output:
                    print(output, flush=True)
                applied.append(item)
        if wheels:
            ensure_update_allowed(plan)
            progress("dependencies", "Подготавливаются проверенные wheel-зависимости")
            transaction = PackageTransaction(directory, Path(sys.prefix))
            run([sys.executable, "-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
                 "--ignore-installed", "--no-compile", "--root", str(transaction.stage),
                 "--prefix", sys.prefix, *map(str, wheels)], timeout=1200)
            ensure_update_allowed(plan)
            if environment_snapshot()["fingerprint"] != before["fingerprint"]:
                raise Uncheckable("Окружение изменилось при подготовке пакетов")
            progress("dependencies", "Устанавливаются пакеты с сохранением исходных файлов")
            transaction.apply(set(allowed))
            after = environment_snapshot()
            if {name: pkg["version"] for name, pkg in after["packages"].items()} != expected:
                raise Uncheckable("Итоговые версии пакетов не совпали с планом")
            roots = [req for item in plan["modules"] for req in plan_requirements(
                before, plan["report"], item.get("requirements", []), item.get("constraints", []))]
            baseline = dependency_conflicts(before["packages"], before["markers"])
            if allowed:
                peers = peer_requirements(plan["peer_dirs"], plan["modules"][0]["path"])
                roots.extend(peers)
                baseline.extend(dependency_conflicts(before["packages"], before["markers"], peers))
            if set(dependency_conflicts(after["packages"], after["markers"], roots)) - set(baseline):
                raise Uncheckable("После установки обнаружены новые конфликты")
        if any(git(Path(item["path"]), "rev-parse", "HEAD") != item["target"] for item in applied):
            raise Uncheckable("Commit после обновления не совпал с планом")
        if transaction:
            transaction.discard()
        if staged is not None:
            progress("done", f"Модуль {plan['modules'][0]['module']} переустановлен. Перезапустите ComfyUI.")
        else:
            progress("done", "Обновление выполнено. Перезапустите ComfyUI, чтобы загрузить новый код, и проверьте загрузку модулей")
    except Exception as exc:
        try:
            progress("rollback", "Ошибка обновления. Восстанавливаются пакеты и код модулей")
        except OSError:
            # При заполнении диска сбой журнала не должен прервать откат.
            pass
        errors = []
        if transaction:
            try:
                if transaction.changes:
                    ensure_update_allowed(plan)
                transaction.rollback()
            except Exception as failure:
                errors.append(str(failure))
        rolled_back = []
        for item in reversed(applied):
            repo = Path(item["path"])
            try:
                if git(repo, "rev-parse", "HEAD") != item["target"]:
                    continue
                if staged is not None:
                    if inspect_worktree(repo, item["target"], item["target"])["blockers"]:
                        raise Uncheckable("После переустановки изменены файлы модуля")
                    exchange(repo, directory / "module-backup", directory / "failed-module")
                    rolled_back.append(item["module"])
                    continue
                working = inspect_worktree(repo, item["target"], item["before"])
                if working["blockers"]:
                    continue
                with prepare_automatic_files(repo, item["target"], working["automatic"],
                                             directory / "rollback-local-files" / item["module"]):
                    git(repo, "reset", "--keep", item["before"])
                for name in automatic.get(repo, []):
                    original = directory / "local-files" / item["module"] / name
                    target = repo / name
                    if signature(target) != signature(original):
                        if (target.parent.resolve() != target.parent
                                or target.read_bytes() != raw_git(repo, "show", f"{item['before']}:{name}")):
                            raise Uncheckable(f"Файл изменён извне — {target}")
                        replace(original, target)
                    if signature(target) != signature(original):
                        raise Uncheckable(f"Не удалось вернуть {name}")
                rolled_back.append(item["module"])
            except Exception as failure:
                errors.append(str(failure))
        details = f"{exc}; откат кода: {', '.join(rolled_back) or 'не выполнялся'}."
        try:
            if len(rolled_back) != len(applied):
                errors.append("Часть модулей не удалось вернуть")
            for item in plan["modules"]:
                validate_repository(item)
            if environment_snapshot()["fingerprint"] != before["fingerprint"]:
                errors.append("Исходный состав пакетов не восстановлен")
        except Exception as failure:
            errors.append(str(failure))
        if errors:
            details += " Откат не подтверждён. " + "; ".join(errors)
            if wheels:
                details += f" Сохранена копия {directory / 'environment-backup'}"
            raise IncompleteRollback(details) from exc
        if transaction:
            transaction.discard()
        raise RestoredUpdate(details + " Исходное состояние восстановлено и проверено.") from exc


def write_status(path: Path, phase: str, message: str, **fields) -> None:
    """Atomically persist worker progress for the next ComfyUI startup."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"phase": phase, "message": message, **fields}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def wait_and_execute(plan_path: Path, parent_pid: int, *, immediate: bool = False) -> None:
    """Wait for shutdown before replacements and execute safe jobs immediately."""
    directory = plan_path.parent
    status = directory / "status.json"
    def progress(phase, message, **fields):
        """Persist progress and stream it to the parent ComfyUI console."""
        print(f"[ALEXZ update][{phase}] {message}", flush=True)
        write_status(status, phase, message, **fields)
    try:
        import fcntl

        with (directory.parent / "worker.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Uncheckable("Другой worker уже выполняет обновление") from exc
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if immediate and (plan.get("replacements") or plan.get("execution_mode") == "offline"):
                raise Uncheckable("Нельзя заменять пакеты при работающем ComfyUI")
            if not immediate:
                progress("waiting_for_shutdown", "Ожидается остановка ComfyUI. Нажмите Ctrl+C в терминале запуска ComfyUI. Оставьте tail -f открытым и дождитесь [done] или [error].")
                while True:
                    if (directory / "cancel").exists():
                        progress("cancelled", "Обновление отменено; код и зависимости не изменялись")
                        return
                    try:
                        os.kill(parent_pid, 0)
                    except ProcessLookupError:
                        break
                    if time.time() > plan["expires_at"]:
                        raise Uncheckable("Время ожидания истекло; обновление отменено")
                    time.sleep(1)
            if (directory / "cancel").exists():
                progress("cancelled", "Обновление отменено")
                return
            progress("preparing", "Проверяется план перед выполнением")
            success = None

            def report(phase, message):
                """Delay the final success signal until retention has finished."""
                nonlocal success
                if phase == "done":
                    success = message
                else:
                    progress(phase, message)

            try:
                execute(plan, directory, report)
            except IncompleteRollback as failure:
                progress("error", str(failure), rollback="incomplete",
                         backup_retained=(directory / "environment-backup").exists())
                return
            except RestoredUpdate as failure:
                message = str(failure)
                if (directory / "environment-backup").exists() and backups.policy(directory.parent) == "delete_on_success":
                    try:
                        progress("cleanup", "Откат проверен. Удаляется временная копия Conda")
                        backups.remove_restored(directory)
                    except Exception as cleanup_error:
                        message += f" Ошибка очистки копии Conda — {cleanup_error}"
                progress("error", message, rollback="verified",
                         backup_retained=(directory / "environment-backup").exists())
                return
            if success is None:
                raise Uncheckable("Worker не подтвердил успешное обновление")
            try:
                current = directory.name if (directory / "environment-backup").exists() else None
                if current or backups.policy(directory.parent) in backups.DAYS:
                    progress("cleanup", "Обновление успешно. Проверяется хранение копий Conda")
                    backups.prune(directory.parent, completed=current)
            except Exception as exc:
                # Ошибка очистки не должна запускать откат успешного обновления.
                print(f"[ALEXZ update][warning] Не удалось очистить копии Conda — {exc}", flush=True)
                success += " Ошибка очистки копий Conda. Проверьте worker.log."
            progress("done", success)
    except Exception as exc:  # Граница отдельного worker: ошибка должна попасть в журнал.
        progress("error", str(exc))
