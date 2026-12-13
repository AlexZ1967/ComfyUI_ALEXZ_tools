"""Build immutable, conservative Git and dependency update plans."""

from __future__ import annotations

import hashlib
import difflib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import threading
import tomllib
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from .dependencies import (DependencyRisk, MissingWheel, Uncheckable, VersionConflict, can_upgrade, dependency_conflicts,
                           peer_requirements, plan_requirements, project_report, read_requirements)
from .diagnostics import usage
from .worktree import inspect_worktree

PIP_TIMEOUT = 6
RESOLUTION_TIMEOUT = 75


class TrackingRejected(Uncheckable):
    """Distinguish a refused tracking update from network and access failures."""


class NoCommonHistory(Uncheckable):
    """Represent only a successful Git ancestry search without a merge base."""


def run(command: list[str], timeout: float = 30) -> str:
    """Run an argument-vector command with bounded time and noninteractive Git."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", "PIP_CONFIG_FILE": os.devnull}
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    if result.returncode:
        output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
        if command[0] == "git" and result.returncode == 1 and not output:
            if command[-3:-1] == ["config", "--get"]:
                raise Uncheckable(f"Не настроен upstream ветки Git (отсутствует {command[-1]})")
            if len(command) >= 3 and command[-3] == "merge-base":
                raise NoCommonHistory("Нет общего предка Git")
            if "--is-ancestor" in command:
                raise Uncheckable("Локальная ветка опережает upstream или разошлась с ним. Fast-forward невозможен.")
        raise Uncheckable((output or f"Команда завершилась с кодом {result.returncode}")[-5000:])
    return result.stdout.strip()


def git(repo: Path, *args: str) -> str:
    """Run Git without local hook execution."""
    try:
        command = ["git", "-c", "core.hooksPath=/dev/null", "-c", "merge.autoStash=false", "-C", str(repo), *args]
        if args[0] == "clone":
            return run(command, timeout=600)
        return run(command)
    except Uncheckable as exc:
        if args[0] == "fetch":
            if "non-fast-forward" in str(exc):
                raise TrackingRejected("Git отклонил обновление remote-tracking ветки (non-fast-forward). "
                                  "Проверьте историю upstream.") from exc
            if "terminal prompts disabled" in str(exc):
                raise Uncheckable("Git запросил авторизацию. Проверьте адрес репозитория и доступ без интерактивного входа.") from exc
        raise


def read_commit_file(repo: Path, commit: str, path: str) -> str | None:
    """Read a regular UTF-8 blob, distinguishing missing files from Git failures."""
    entry = git(repo, "ls-tree", commit, "--", path)
    if not entry:
        return None
    if not entry.startswith(("100644 blob ", "100755 blob ")):
        raise Uncheckable(f"{path}: ожидается обычный файл, не symlink")
    return git(repo, "show", f"{commit}:{path}")


def protected_conflicts(snapshot: dict, requirements: list[str]) -> list[str]:
    """Describe active requirements that exclude an installed version."""
    conflicts = []
    for raw in sorted(set(requirements)):
        req = Requirement(raw)
        if req.marker and not req.marker.evaluate({**snapshot["markers"], "extra": ""}):
            continue
        installed = snapshot["packages"].get(canonicalize_name(req.name))
        if (installed and req.specifier
                and not req.specifier.contains(installed["version"], prereleases=True)):
            conflicts.append(f"Нужен {req.name}{req.specifier}, защищена установленная версия {installed['version']}")
    return conflicts


def incompatible_bounds(first, second) -> bool:
    """Prove disjoint version intervals using only simple PEP 440 bounds."""
    for lower in first:
        if lower.operator not in {">=", ">"}:
            continue
        for upper in second:
            if upper.operator not in {"<", "<="}:
                continue
            left, right = Version(lower.version), Version(upper.version)
            if left > right or (left == right and (lower.operator == ">" or upper.operator == "<")):
                return True
    return False


def local_upgrades(snapshot, expanded, constraints):
    """Reject protected replacements and definite reverse conflicts before invoking pip."""
    packages = snapshot["packages"]
    markers = {**snapshot["markers"], "extra": ""}
    upgrades = {}
    requested = {canonicalize_name(Requirement(raw).name) for raw in expanded}
    for raw in sorted(set(expanded) | set(constraints)):
        req = Requirement(raw)
        name = canonicalize_name(req.name)
        if name not in requested or name not in packages or not req.specifier:
            continue
        if req.marker and not req.marker.evaluate(markers):
            continue
        installed = packages[name]
        if req.specifier.contains(installed["version"], prereleases=True):
            continue
        if not can_upgrade(name, installed):
            raise DependencyRisk(f"Нужен {req.name}{req.specifier}, защищена установленная версия {installed['version']}")
        upgrades.setdefault(name, []).append(req)
    if upgrades:
        for owner, package in packages.items():
            if owner in upgrades:
                continue
            for raw in package["requires_dist"]:
                try:
                    other = Requirement(raw)
                except InvalidRequirement:
                    continue
                name = canonicalize_name(other.name)
                if name not in upgrades or (other.marker and not other.marker.evaluate(markers)):
                    continue
                for req in upgrades[name]:
                    if incompatible_bounds(req.specifier, other.specifier) or incompatible_bounds(other.specifier, req.specifier):
                        raise VersionConflict({"name": name, "required": str(req.specifier),
                                               "installed": packages[name]["version"], "owner": owner,
                                               "owner_version": package["version"], "constraint": str(other.specifier)})
    return set(upgrades)


def missing_wheel_requirement(output: str) -> str | None:
    """Extract the missing requirement unless pip also reported a transport failure."""
    if re.search(r"timed out|(?:connect(?:ion)?|read) timeout|\w*TimeoutError|ConnectionError|Connection refused|"
                 r"connection reset|retrying|retries exceeded|SSLError|could not fetch|ProxyError|"
                 r"network is unreachable|name resolution|certificate verify failed|"
                 r"\bHTTP (?:error )?[45]\d\d\b", output, re.IGNORECASE):
        return None
    match = re.search(
        r"^(?:ERROR: )?(?:No matching distribution found for |Could not find a version that satisfies the requirement )"
        r"([^\r\n]+)", output, re.MULTILINE,
    )
    return match[1].split(" (from ", 1)[0].strip() if match else None


def resolve_dependencies(snapshot: dict, requirements: list[str], constraints: list[str]) -> dict:
    """Resolve wheels with local preflight and a shared time limit across pip rounds."""
    baseline = snapshot["baseline"] if "baseline" in snapshot else dependency_conflicts(snapshot["packages"], snapshot["markers"])
    installed_constraints = [raw for raw in constraints if canonicalize_name(Requirement(raw).name) in snapshot["packages"]]
    if not snapshot.get("force_dry_run"):
        conflicts = protected_conflicts(snapshot, requirements + constraints)
        if conflicts:
            raise DependencyRisk("; ".join(conflicts))
        current = dependency_conflicts(snapshot["packages"], snapshot["markers"], requirements + installed_constraints)
        if not set(current) - set(baseline):
            return {"additions": [], "baseline": baseline, "conflicts": [], "report": {"version": "1", "install": []}}
    with tempfile.TemporaryDirectory(prefix="alexz-update-check-") as directory:
        root = Path(directory)
        protected = root / "protected.txt"
        requirements_path = root / "requirements.txt"
        report_path = root / "report.json"
        command = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                   "--dry-run", "--no-deps", "--no-input", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
                   "--retries", "0", "--timeout", str(PIP_TIMEOUT), "--report", str(report_path),
                   "-c", str(protected), "-r", str(requirements_path)]
        # --no-deps предотвращает выполнение VCS/build backend из transitive URL.
        # Metadata wheels читаем до передачи дочерних requirements в pip.
        expanded = set(requirements)
        deadline = time.monotonic() + RESOLUTION_TIMEOUT
        for _round in range(16):
            stage = snapshot.get("stage")
            if stage:
                stage("Локальная проверка зависимостей")
            upgrades = local_upgrades(snapshot, expanded, constraints)
            if upgrades and not snapshot.get("force_dry_run"):
                raise DependencyRisk("; ".join(protected_conflicts(snapshot, [*expanded, *constraints])))
            pins = [f"{name}=={pkg['version']}" for name, pkg in sorted(snapshot["packages"].items())
                    if name not in upgrades]
            protected.write_text("\n".join(pins + constraints), encoding="utf-8")
            requirements_path.write_text("\n".join(sorted(expanded)), encoding="utf-8")
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Uncheckable("Истекло время разрешения зависимостей")
                if stage:
                    stage(f"Поиск wheel на PyPI, проход {_round + 1}")
                logging.info("[ALEXZ update] %s: pip dry-run, проход %d, требований %d, замены: %s",
                             snapshot.get("module", "Общий набор"), _round + 1, len(expanded),
                             ", ".join(sorted(upgrades)) or "нет")
                run(command, timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise Uncheckable(f"Превышено время проверки зависимостей ({RESOLUTION_TIMEOUT} с). Повторите проверку позже.") from exc
            except Uncheckable as exc:
                if "ResolutionImpossible" in str(exc):
                    detail = str(exc)
                    if "The conflict is caused by:" in detail:
                        detail = detail[detail.index("The conflict is caused by:"):]
                    raise DependencyRisk(detail) from exc
                missing = missing_wheel_requirement(str(exc))
                if missing:
                    logging.debug("[ALEXZ update] pip: %s", exc)
                    raise MissingWheel(
                        f"На PyPI не найден совместимый wheel для {missing}. "
                        "Поищите файл .whl в официальных релизах пакета для вашей ОС, архитектуры и версии Python "
                        "или соберите wheel из исходников по инструкции разработчика. "
                        "После установки в окружение ComfyUI повторите Refresh Custom Nodes Info."
                    ) from exc
                raise
            report = json.loads(report_path.read_text(encoding="utf-8"))
            previous = set(expanded)
            extras = {}
            for raw in expanded:
                req = Requirement(raw)
                extras.setdefault(canonicalize_name(req.name), set()).update(req.extras)
            for item in report["install"]:
                metadata = item["metadata"]
                owner = canonicalize_name(metadata["name"])
                for raw in metadata.get("requires_dist", []):
                    req = Requirement(raw)
                    if req.marker and not any(req.marker.evaluate({**snapshot["markers"], "extra": extra})
                                              for extra in {"", *extras.get(owner, set())}):
                        continue
                    if req.url:
                        raise Uncheckable(f"Transitive URL-зависимость требует отдельной проверки: {req.name}")
                    expanded.add(str(req).split(";", 1)[0])
            if expanded == previous:
                break
        else:
            raise Uncheckable("Превышена глубина графа зависимостей")
    if stage:
        stage("Проверка итоговых версий")
    roots = plan_requirements(snapshot, report, requirements, constraints)
    projected = project_report(snapshot, report, roots, upgrades=upgrades)
    projected["report"] = report
    return projected


def remote_identity(repo, remote):
    """Fingerprint the configured upstream without exposing credentials in plans."""
    url = git(repo, "remote", "get-url", remote)
    return hashlib.sha256(url.encode()).hexdigest()


def unrelated(repo, before, target):
    """Distinguish disconnected complete histories from ordinary divergence."""
    try:
        git(repo, "merge-base", before, target)
    except NoCommonHistory:
        if git(repo, "rev-parse", "--is-shallow-repository") != "false":
            raise Uncheckable("Неполная история Git. Нельзя подтвердить смену истории")
        return True
    return False


def check_reinstall_source(repo, item):
    """Require an unchanged standalone checkout, branch and upstream for replacement."""
    if not (repo / ".git").is_dir() or (repo / ".git").is_symlink():
        raise Uncheckable("Переустановка требует отдельного каталога .git")
    if sum(line.startswith("worktree ") for line in git(repo, "worktree", "list", "--porcelain").splitlines()) != 1:
        raise Uncheckable("Нельзя перемещать репозиторий с дополнительными рабочими деревьями")
    branch = git(repo, "symbolic-ref", "--short", "HEAD")
    if (branch != item["branch"] or git(repo, "config", "--get", f"branch.{branch}.remote") != item["remote"]
            or git(repo, "config", "--get", f"branch.{branch}.merge") != item["remote_ref"]
            or remote_identity(repo, item["remote"]) != item["remote_id"]):
        raise Uncheckable("Изменился источник переустановки. Повторите проверку")
    if not unrelated(repo, item["before"], item["target"]):
        raise Uncheckable("Истории Git связаны. Переустановка недоступна")


def analyze_module(name: str, repo: Path, snapshot: dict, *, fetch: bool = True, resolver=None) -> dict:
    """Inspect an upstream commit without updating a repository's working tree."""
    result = {"module": name, "status": "unknown", "reasons": [], "additions": [],
              "requirements_changed": None, "diff": "", "path": str(repo)}
    try:
        if git(repo, "rev-parse", "--show-toplevel") != str(repo.resolve()):
            raise Uncheckable("Каталог не является отдельным Git-репозиторием")
        result["before"] = git(repo, "rev-parse", "HEAD")
        branch = git(repo, "symbolic-ref", "--short", "HEAD")
        remote = git(repo, "config", "--get", f"branch.{branch}.remote")
        remote_ref = git(repo, "config", "--get", f"branch.{branch}.merge")
        if remote.startswith("-") or remote == "." or not remote_ref.startswith("refs/heads/"):
            raise Uncheckable("Нужен настроенный upstream удалённой ветки")
        if fetch:
            tracking_ref = git(repo, "rev-parse", "--symbolic-full-name", "@{u}")
            if not tracking_ref.startswith("refs/remotes/"):
                raise Uncheckable("Нужна remote-tracking ветка")
            try:
                git(repo, "fetch", "--no-tags", "--no-write-fetch-head", remote, f"{remote_ref}:{tracking_ref}")
                result["target"] = git(repo, "rev-parse", tracking_ref)
            except TrackingRejected:
                # После отказа Git уже получил объекты. Старую ссылку не перезаписываем.
                line = git(repo, "ls-remote", "--refs", "--exit-code", remote, remote_ref)
                target, ref = line.split()
                if ref != remote_ref or len(target) not in {40, 64} or any(c not in "0123456789abcdef" for c in target):
                    raise Uncheckable("Не удалось определить новый commit upstream")
                result["target"] = git(repo, "rev-parse", "--verify", target + "^{commit}")
        else:
            result["target"] = git(repo, "rev-parse", "@{u}")
        if result["before"] == result["target"]:
            result["status"] = "up_to_date"
            return result
        try:
            git(repo, "merge-base", "--is-ancestor", result["before"], result["target"])
        except Uncheckable:
            if not unrelated(repo, result["before"], result["target"]):
                raise
            result.update(history_changed=True, branch=branch, remote=remote, remote_ref=remote_ref,
                          remote_id=remote_identity(repo, remote))
            check_reinstall_source(repo, result)
        working = inspect_worktree(repo, result["before"], result["before"] if result.get("history_changed") else result["target"])
        if working["blockers"]:
            result["status"] = "blocked"
            result["reasons"] = working["blockers"]
            return result
        before = read_requirements(lambda path: read_commit_file(repo, result["before"], path))
        after = read_requirements(lambda path: read_commit_file(repo, result["target"], path))
        result["requirements_changed"] = before["files"] != after["files"]
        result["requirements"] = after["requirements"]
        result["constraints"] = after["constraints"]
        result["diff"] = "\n".join(difflib.unified_diff(
            json.dumps(before["files"], indent=2, ensure_ascii=False).splitlines(),
            json.dumps(after["files"], indent=2, ensure_ascii=False).splitlines(),
            fromfile="installed", tofile="upstream", lineterm=""))
        if not result["requirements_changed"] and not result.get("history_changed"):
            result.update(status="safe", reasons=["Обновится только код; зависимости не изменятся. Install scripts не запускаются."],
                          report={"version": "1", "install": []}, conflicts=[], baseline=snapshot.get("baseline", []))
            return result
        changed = git(repo, "diff", "--name-only", result["before"], result["target"]).splitlines()
        if result.get("history_changed"):
            project = tomllib.loads(read_commit_file(repo, result["target"], "pyproject.toml") or "").get("project", {})
            if (not isinstance(project, dict) or not isinstance(project.get("dependencies", []), list)
                    or not isinstance(project.get("dynamic", []), list)
                    or not all(isinstance(raw, str) for raw in project.get("dependencies", []))):
                raise Uncheckable("Некорректное описание зависимостей pyproject.toml")
            if "dependencies" in project.get("dynamic", []):
                raise Uncheckable("Динамические зависимости pyproject.toml требуют ручной проверки")
            for raw in project.get("dependencies", []):
                req = Requirement(raw)
                if req.url:
                    raise Uncheckable("URL-зависимость pyproject.toml требует ручной проверки")
                if str(req) not in after["requirements"]:
                    after["requirements"].append(str(req))
        resolved = (resolver or resolve_dependencies)({**snapshot, "force_dry_run": True, "module": name,
                                                      "revision": (result["before"], result["target"])},
                                                     after["requirements"], after["constraints"])
        if resolved.get("replacements") and not resolved["conflicts"]:
            if snapshot.get("stage"):
                snapshot["stage"]("Совместимость с другими модулями")
            peers = peer_requirements(snapshot.get("peer_dirs", []), str(repo))
            roots = plan_requirements(snapshot, resolved["report"], after["requirements"], after["constraints"])
            projected = project_report(snapshot, resolved["report"], roots,
                                       upgrades={entry["name"] for entry in resolved["replacements"]}, peers=peers)
            resolved = {**resolved, **projected}
        result.update(resolved)
        if resolved["conflicts"]:
            result["status"] = "risk"
            result["reasons"] = resolved["conflicts"]
        else:
            executable_changes = [path for path in changed if Path(path).name in {"install.py", "setup.py", "setup.cfg"}]
            if "pyproject.toml" in changed:
                old = tomllib.loads(read_commit_file(repo, result["before"], "pyproject.toml") or "")
                new = tomllib.loads(read_commit_file(repo, result["target"], "pyproject.toml") or "")
                if old.get("build-system") != new.get("build-system"):
                    executable_changes.append("pyproject.toml: build-system")
            if executable_changes:
                result["status"] = "risk"
                result["reasons"] = ["Dry-run зависимостей пройден, но изменены install/build файлы: "
                                     + ", ".join(executable_changes) + ". Они не запускаются автоматически."]
            elif result.get("history_changed"):
                result["status"] = "reinstall"
                result["reasons"] = ["История репозитория изменена. Общего предка нет. Нужна отдельная переустановка."]
            elif resolved.get("replacements"):
                result["status"] = "conditional"
                result["reasons"] = [f"{change['name']}: {change['before']} → {change['version']}"
                                     for change in resolved["replacements"]]
            else:
                result["status"] = "safe"
                result["reasons"] = ["Dry-run зависимостей пройден; существующие пакеты сохраняются"]
    except DependencyRisk as exc:
        if isinstance(exc, VersionConflict):
            result["conflict"] = exc.detail.copy()
        result["status"] = "risk"
        result["reasons"] = [str(exc)]
    except (Uncheckable, subprocess.TimeoutExpired, OSError, ValueError, KeyError) as exc:
        # Ошибки Git/сети/формата никогда не трактуются как неизменные requirements.
        result["status"] = "unknown"
        result["reasons"] = [str(exc)]
    return result


def compatible_commit(repo, item, snapshot):
    """Find the newest first-parent fast-forward requiring no package changes."""
    before, latest = item["before"], item["target"]
    deadline = time.monotonic() + 6
    revisions = git(repo, "rev-list", "--first-parent", "--max-count=33", f"{before}..{latest}").splitlines()
    original = tomllib.loads(read_commit_file(repo, before, "pyproject.toml") or "")
    baseline = set(snapshot["baseline"])
    evaluated = {}
    for commit in revisions[1:]:
        if time.monotonic() > deadline:
            break
        try:
            git(repo, "merge-base", "--is-ancestor", before, commit)
            data = read_requirements(lambda path: read_commit_file(repo, commit, path))
            manifest = tomllib.loads(read_commit_file(repo, commit, "pyproject.toml") or "")
            project = manifest.get("project", {})
            if not isinstance(project, dict) or manifest.get("build-system") != original.get("build-system"):
                continue
            if (not isinstance(project.get("dynamic", []), list) or "dependencies" in project.get("dynamic", [])
                    or not isinstance(project.get("dependencies", []), list)
                    or not all(isinstance(raw, str) for raw in project.get("dependencies", []))):
                continue
            requirements = set(data["requirements"])
            for raw in project.get("dependencies", []):
                req = Requirement(raw)
                if req.url:
                    raise Uncheckable("Внешняя зависимость")
                requirements.add(str(req))
            roots = plan_requirements(snapshot, {"install": []}, sorted(requirements), data["constraints"])
            key = tuple(roots)
            if key not in evaluated:
                evaluated[key] = not (set(dependency_conflicts(snapshot["packages"], snapshot["markers"], roots)) - baseline)
            if not evaluated[key]:
                continue
            changed = git(repo, "diff", "--name-only", before, commit).splitlines()
            if any(Path(path).name in {"install.py", "setup.py", "setup.cfg"} for path in changed):
                continue
            if inspect_worktree(repo, before, commit)["blockers"]:
                continue
            version = project.get("version")
            return {"target": commit, "version": version if isinstance(version, str) else "",
                    "requirements": sorted(requirements), "constraints": data["constraints"]}
        except (ValueError, KeyError, TypeError):
            continue
    return None


def analyze_batch(modules: dict[str, Path], snapshot: dict, *, fetch: bool = True, progress=None,
                  module_callback=None, workers: int = 4, resolution_cache=None, activity=None) -> dict:
    """Validate individual updates and the union selected for the batch action."""
    results = []
    snapshot = {**snapshot, "baseline": dependency_conflicts(snapshot["packages"], snapshot["markers"])}
    cache = {}
    cache_lock = threading.Lock()

    def resolve_once(environment, requirements, constraints):
        """Share one result or exception for an identical dependency request."""
        key = (tuple(sorted(requirements)), tuple(sorted(constraints)))
        if environment.get("stage"):
            environment["stage"]("Анализ зависимостей")
        with cache_lock:
            owner = key not in cache
            future = cache.setdefault(key, Future())
        if owner:
            try:
                def resolve():
                    """Run pip only for a cache miss."""
                    return resolve_dependencies(environment, requirements, constraints)

                if resolution_cache is None:
                    future.set_result(resolve())
                else:
                    cache_key = (environment["fingerprint"], environment.get("revision"), key)
                    future.set_result(resolution_cache.resolve(cache_key, resolve, environment.get("module", "Общий набор")))
            except Exception as exc:
                future.set_exception(exc)
        elif not future.done() and environment.get("stage"):
            environment["stage"]("Ожидание общей проверки зависимостей")
        return future.result()

    def inspect(name, repo):
        """Collect analysis and legacy tracking data during the same module visit."""
        def stage(message):
            """Report a stage without incrementing the completion counter."""
            if activity:
                activity(name, message)

        stage("Проверка Git")
        try:
            item = analyze_module(name, repo, {**snapshot, "stage": stage}, fetch=fetch, resolver=resolve_once)
            if item.get("conflict"):
                stage("Поиск импортов и зависимых пакетов")
                directories = snapshot.get("module_dirs", list(modules.values()))
                try:
                    item["conflict"].update(usage(snapshot, item["conflict"]["owner"], directories))
                except (OSError, ValueError, TypeError, KeyError):
                    logging.warning("[ALEXZ update] %s: неполный анализ использования пакета", name)
                    item["conflict"].update(consumers=[], imports=[], partial=True)
            if (item.get("status") == "risk" and not item.get("history_changed")
                    and (item.get("conflict") or item.get("conflicts") or "report" not in item)):
                stage("Поиск совместимого коммита")
                try:
                    alternative = compatible_commit(repo, item, snapshot)
                    if alternative:
                        item["compatible"] = alternative
                except (OSError, subprocess.TimeoutExpired, ValueError):
                    logging.warning("[ALEXZ update] %s: не удалось проверить историю версий", name)
            if module_callback:
                stage("Сбор данных каталога")
                module_callback(item)
            return item
        finally:
            stage("")

    if progress:
        progress("", 0, len(modules))
    with ThreadPoolExecutor(max_workers=min(4, max(1, workers)), thread_name_prefix="alexz-check") as pool:
        futures = [pool.submit(inspect, name, repo) for name, repo in sorted(modules.items())]
        for future in as_completed(futures):
            item = future.result()
            results.append(item)
            if progress:
                progress(item["module"], len(results), len(modules))
    results.sort(key=lambda item: item["module"])
    candidates = [item for item in results if item["status"] == "safe"]
    dependency_candidates = [item for item in candidates if item.get("requirements_changed") is not False]
    requirements = sorted({req for item in dependency_candidates for req in item["requirements"]})
    constraints = sorted({req for item in dependency_candidates for req in item["constraints"]})
    batch = {"additions": [], "conflicts": [], "baseline": [], "report": {"version": "1", "install": []}}
    batch_error = ""
    if dependency_candidates:
        try:
            joint = {**snapshot, "revision": tuple((item.get("before"), item.get("target"))
                                                       for item in dependency_candidates)}
            if activity:
                joint["stage"] = lambda stage: activity("Общий набор", stage)
            batch = resolve_once(joint, requirements, constraints)
            if batch.get("replacements"):
                batch_error = "Замены пакетов разрешены только по одному модулю"
            elif batch["conflicts"]:
                batch_error = "\n".join(batch["conflicts"])
        except (Uncheckable, subprocess.TimeoutExpired, OSError, ValueError, KeyError) as exc:
            batch_error = str(exc)
        finally:
            if activity:
                activity("Общий набор", "")
    counts = {status: sum(item["status"] == status for item in results)
              for status in ("safe", "conditional", "reinstall", "risk", "unknown", "blocked", "up_to_date")}
    return {"results": results, "counts": counts, "batch": batch,
            "batch_error": batch_error, "batch_count": 0 if batch_error else len(candidates),
            "environment": {key: snapshot[key] for key in ("python", "prefix", "fingerprint")},
            "baseline": snapshot["baseline"]}
