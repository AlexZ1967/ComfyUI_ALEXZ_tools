"""Restore a backed-up custom module after explicitly confirming an offline job."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "utils"))

from module_updates.executor import ensure_server_stopped
from module_updates.reinstall import restore


def main():
    """Require the original plan identifier, module name and an idle worker."""
    parser = argparse.ArgumentParser(description="Вернуть старый каталог модуля при остановленном ComfyUI")
    parser.add_argument("plan_id")
    parser.add_argument("--confirm-module", required=True)
    args = parser.parse_args()
    if len(args.plan_id) != 32 or any(c not in "0123456789abcdef" for c in args.plan_id):
        parser.error("Нужен идентификатор задания из журнала переустановки")
    root = PROJECT / ".alexz-updates"
    directory = root / args.plan_id
    if directory.resolve() != directory or not directory.is_dir():
        parser.error("Не найден локальный каталог задания")
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
            ensure_server_stopped(plan)
            restore(directory, args.confirm_module)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
    print("Каталог модуля восстановлен. Пакеты Python не менялись. Повторите Refresh после запуска.")


if __name__ == "__main__":
    main()
