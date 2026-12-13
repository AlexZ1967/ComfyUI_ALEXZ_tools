"""Stage an independent checkout and preserve both trees during replacement and recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .dependencies import Uncheckable
from .planner import git, remote_identity
from .worktree import inspect_worktree


def stage_checkout(item: dict, directory: Path) -> Path:
    """Clone the configured branch and reject a changed remote tip before checkout."""
    repo = Path(item["path"])
    if directory.stat().st_dev != repo.stat().st_dev:
        raise Uncheckable("Для переноса каталога резервная копия должна быть на том же разделе")
    staged = directory / "new-module"
    remote = item["remote"]
    branch = item["remote_ref"].removeprefix("refs/heads/")
    url = git(repo, "remote", "get-url", remote)
    if not url or url.startswith("-") or (not os.path.isabs(url) and ":" not in url):
        raise Uncheckable("Нужен абсолютный адрес Git-репозитория")
    git(directory, "clone", "--no-checkout", "--no-local", "--single-branch", "--no-tags",
        "--origin", remote, "--branch", branch, "--", url, str(staged))
    if (git(staged, "symbolic-ref", "HEAD") != item["remote_ref"]
            or git(staged, "rev-parse", "HEAD") != item["target"]
            or remote_identity(staged, remote) != item["remote_id"]):
        raise Uncheckable("Upstream изменился после проверки. Повторите Refresh")
    git(staged, "checkout", "--no-recurse-submodules", "--force", branch)
    if git(staged, "rev-parse", "HEAD") != item["target"] or git(staged, "status", "--porcelain"):
        raise Uncheckable("Новая рабочая копия не совпадает с проверенным commit")
    return staged


def exchange(repo: Path, incoming: Path, saved: Path) -> None:
    """Move the entire installed tree aside and restore it if the second rename fails."""
    if any(path.is_symlink() or not path.is_dir() for path in (repo, incoming)) or os.path.lexists(saved):
        raise Uncheckable("Каталоги переустановки изменились или резервная копия уже существует")
    repo.rename(saved)
    try:
        if os.path.lexists(repo):
            raise Uncheckable(f"Путь модуля занят. Сохранённая копия: {saved}")
        incoming.rename(repo)
    except BaseException:
        if not os.path.lexists(repo):
            saved.rename(repo)
        raise


def restore(directory: Path, module: str) -> None:
    """Restore a confirmed reinstall job without deleting the replacement or modifying pip."""
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if (plan.get("reinstall") is not True or plan["id"] != directory.name
            or len(plan["modules"]) != 1 or plan["execution_mode"] not in {"online", "offline"}):
        raise Uncheckable("Это не задание переустановки")
    item = plan["modules"][0]
    repo = Path(item["path"])
    backup = directory / "module-backup"
    if (module != item["module"] or repo.name != module or repo.resolve() != repo
            or str(repo.parent) not in plan["module_roots"] or backup.is_symlink()):
        raise Uncheckable("Имя или путь модуля не совпадает с заданием")
    if (git(backup, "rev-parse", "--show-toplevel") != str(backup)
            or git(backup, "rev-parse", "HEAD") != item["before"]):
        raise Uncheckable("Резервная копия изменилась")
    if not os.path.lexists(repo):
        backup.rename(repo)
        return
    if (git(repo, "rev-parse", "--show-toplevel") != str(repo)
            or git(repo, "rev-parse", "HEAD") != item["target"]):
        raise Uncheckable("Установлен другой commit. Автоматический откат остановлен")
    working = inspect_worktree(repo, item["target"], item["target"])
    if working["blockers"]:
        raise Uncheckable("; ".join(working["blockers"]))
    exchange(repo, backup, directory / "replaced-module")
