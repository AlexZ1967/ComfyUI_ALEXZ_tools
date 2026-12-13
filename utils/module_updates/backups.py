"""Manage Conda clones belonging to completed update jobs."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
import time
from pathlib import Path

from .dependencies import Uncheckable
from .planner import run

DAYS = {"keep_3_days": 3, "keep_7_days": 7}
POLICIES = {"delete_on_success", "manual", "keep_last", *DAYS}


def policy(root: Path) -> str:
    """Fail closed if a saved policy is unreadable or unknown."""
    path = root / "backup-policy"
    try:
        value = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "delete_on_success"
    except (OSError, UnicodeError):
        return "manual"
    return value if value in POLICIES else "manual"


def _entry(root: Path, job: str, *, finishing=False) -> dict:
    """Resolve only a known terminal job with a local Conda history."""
    if not isinstance(job, str) or not re.fullmatch("[0-9a-f]{32}", job):
        raise Uncheckable("Неверный идентификатор копии")
    directory = root / job
    prefix = directory / "environment-backup"
    meta = prefix / "conda-meta"
    history = meta / "history"
    status = directory / "status.json"
    plan = directory / "plan.json"
    if (any(p.is_symlink() or not p.is_dir() for p in (root, directory, prefix, meta))
            or any(p.is_symlink() or not p.is_file() for p in (history, status, plan))
            or prefix.is_mount() or Path(sys.prefix).resolve().is_relative_to(prefix.resolve())):
        raise Uncheckable("Путь к резервной копии не прошёл проверку")
    data = json.loads(plan.read_text(encoding="utf-8"))
    result = json.loads(status.read_text(encoding="utf-8"))
    phases = ("cleanup",) if finishing else ("done", "error")
    if (not isinstance(data, dict) or data.get("id") != job or not isinstance(result, dict)
            or result.get("phase") not in phases):
        raise Uncheckable("Задание не завершено или повреждено")
    modules = data.get("modules")
    if not isinstance(modules, list) or not all(isinstance(item, dict) for item in modules):
        raise Uncheckable("Повреждён список модулей")
    names = [item.get("module") for item in modules]
    if not names or not all(isinstance(name, str) and name for name in names):
        raise Uncheckable("В плане отсутствуют имена модулей")
    return dict(id=job, modules=names, phase=result["phase"], timestamp=status.stat().st_mtime)


def _size(prefix: Path) -> int:
    """Estimate private file space without following links or counting shared files."""
    total = 0
    for directory, _, files in os.walk(prefix):
        for name in files:
            info = (Path(directory) / name).lstat()
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                total += info.st_blocks * 512
    return total


def entries(root: Path, *, sizes=False) -> list[dict]:
    """List validated backups newest first, skipping incomplete jobs."""
    items = []
    for path in root.glob("*/environment-backup"):
        try:
            item = _entry(root, path.parent.name)
            if sizes:
                item["bytes"] = _size(path)
            items.append(item)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return sorted(items, key=lambda item: item["timestamp"], reverse=True)


def _remove(root: Path, job: str, *, automatic=False, finishing=False) -> None:
    """Revalidate the selected clone immediately before invoking Conda."""
    item = _entry(root, job, finishing=finishing)
    if automatic and item["phase"] != "done":
        raise Uncheckable("Копия после ошибки защищена")
    prefix = root / job / "environment-backup"
    conda = Path(sys.prefix).parents[1] / "bin" / "conda"
    if not conda.is_file():
        raise Uncheckable("Не найден исполняемый файл Conda")
    print(f"[ALEXZ update][cleanup] Удаляется копия Conda {job}", flush=True)
    run([str(conda), "env", "remove", "--yes", "--prefix", str(prefix)], timeout=1800)
    if prefix.exists():
        raise Uncheckable(f"Conda оставила файлы в {prefix}. Проверьте каталог вручную")
    print(f"[ALEXZ update][cleanup] Копия Conda {job} удалена", flush=True)


def remove_restored(directory: Path) -> None:
    """Discard only this job's temporary clone following verified recovery."""
    if policy(directory.parent) == "delete_on_success":
        _remove(directory.parent, directory.name, finishing=True)


def prune(root: Path, *, completed: str | None = None) -> None:
    """Apply retention under the worker lock, never pruning failed jobs."""
    mode = policy(root)
    if mode == "manual":
        return
    if mode in ("delete_on_success", "keep_last"):
        if not completed:
            return
        _entry(root, completed, finishing=True)
        if mode == "delete_on_success":
            _remove(root, completed, finishing=True)
            return
        candidates = [item for item in entries(root) if item["phase"] == "done"]
    else:
        cutoff = time.time() - DAYS[mode] * 86400
        candidates = [item for item in entries(root)
                      if item["phase"] == "done" and item["timestamp"] < cutoff]
    for item in candidates:
        _remove(root, item["id"], automatic=True)


def manage(root: Path, payload: dict | None = None) -> dict:
    """Serialize manual actions and startup expiration with update workers."""
    if os.name != "posix":
        raise Uncheckable("Управление копиями поддерживается на POSIX")
    import fcntl

    if root.is_symlink():
        raise Uncheckable("Каталог заданий не должен быть ссылкой")
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Uncheckable("Сейчас выполняется обновление или очистка") from exc
        if payload is None:
            prune(root)
        elif payload.get("confirmed") is not True:
            raise Uncheckable("Подтвердите действие с резервной копией")
        elif payload.get("action") == "delete":
            _remove(root, payload.get("id"))
        elif (payload.get("action") == "policy" and isinstance(payload.get("policy"), str)
              and payload["policy"] in POLICIES):
            with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as file:
                file.write(payload["policy"])
            Path(file.name).replace(root / "backup-policy")
        else:
            raise Uncheckable("Неизвестная операция с резервной копией")
    return {"status": "ok"}
