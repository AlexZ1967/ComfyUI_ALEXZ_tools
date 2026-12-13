"""Stage wheel installations and journal only the affected prefix files."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import shutil
import stat
import sysconfig
import tempfile
from pathlib import Path

from packaging.utils import canonicalize_name

from .dependencies import Uncheckable


def signature(path: Path):
    """Fingerprint a regular file, distinguishing absence from empty content."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise Uncheckable(f"Ожидался обычный файл — {path}")
    with path.open("rb") as stream:
        return stat.S_IMODE(info.st_mode), hashlib.file_digest(stream, "sha256").digest()


def replace(source: Path, target: Path) -> None:
    """Publish a complete file atomically even across separate filesystems."""
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def installed_files(prefix: Path, replacements: set[str], incoming: set[Path]) -> set[Path]:
    """Collect old RECORD paths and prevent overwrites of unrelated packages."""
    locations = sysconfig.get_paths()
    paths = sorted({locations["purelib"], locations["platlib"]})
    distributions = list(importlib.metadata.distributions(path=paths))
    old = set()
    seen = set()
    for dist in distributions:
        name = canonicalize_name(dist.metadata.get("Name") or "")
        if name not in replacements:
            continue
        if name in seen or not dist.files or not dist.read_text("RECORD"):
            raise Uncheckable(f"Нельзя однозначно определить файлы пакета {name}")
        seen.add(name)
        for file in dist.files:
            path = Path(os.path.abspath(dist.locate_file(file)))
            if not path.is_relative_to(prefix) or path.parent.resolve() != path.parent:
                raise Uncheckable(f"Небезопасный путь в RECORD — {path}")
            old.add(path)
    if seen != replacements:
        raise Uncheckable("Изменился набор заменяемых пакетов")
    if any(os.path.lexists(path) for path in incoming - old):
        raise Uncheckable("Новый пакет перезаписывает существующий файл другого пакета")
    if old:
        for dist in distributions:
            if canonicalize_name(dist.metadata.get("Name") or "") in replacements:
                continue
            for file in dist.files or ():
                if Path(os.path.abspath(dist.locate_file(file))) in old:
                    raise Uncheckable(f"Общий файл нескольких пакетов — {file}")
    return old


class PackageTransaction:
    """Keep original file contents until final package and repository validation."""

    def __init__(self, directory: Path, prefix: Path):
        """Allocate per-job staging and recovery paths."""
        self.prefix = prefix
        self.stage = directory / "wheel-stage"
        self.saved = directory / "wheel-originals"
        self.stage.mkdir(mode=0o700)
        self.saved.mkdir(mode=0o700)
        self.changes = []
        self.created = []
        self.removed = []

    def apply(self, replacements: set[str]) -> None:
        """Journal all originals before publishing any staged file."""
        base = self.stage / self.prefix.relative_to("/")
        incoming = {}
        for file in self.stage.rglob("*"):
            if file.is_symlink() or (not file.is_dir() and not file.is_relative_to(base)):
                raise Uncheckable("Wheel содержит ссылку или файлы вне окружения")
            if file.is_file():
                target = self.prefix / file.relative_to(base)
                if target.parent.resolve() != target.parent:
                    raise Uncheckable(f"Каталог пакета подменён ссылкой — {target}")
                incoming[target] = file
        if not incoming:
            raise Uncheckable("Временная установка не содержит файлов окружения")
        old = installed_files(self.prefix, replacements, set(incoming))
        prepared = []
        for path in sorted(old | set(incoming)):
            original = signature(path)
            saved = self.saved / path.relative_to(self.prefix)
            if original is not None:
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, saved)
                if signature(saved) != original:
                    raise Uncheckable(f"Не удалось сохранить {path}")
            source = incoming.get(path)
            updated = signature(source) if source else None
            if original != updated:
                prepared.append((path, original, updated))

        for path, original, updated in prepared:
            if path.parent.resolve() != path.parent or signature(path) != original:
                raise Uncheckable(f"Файл изменён извне — {path}")
            self.changes.append((path, original, updated))
            if updated is None:
                path.unlink()
                continue
            for parent in reversed(path.parents):
                if parent.is_relative_to(self.prefix) and not parent.exists():
                    parent.mkdir()
                    self.created.append(parent)
            replace(incoming[path], path)

        # Пустые каталоги dist-info могут выглядеть как установленные пакеты.
        metadata = {parent for path in old for parent in path.parents
                    if parent.is_relative_to(self.prefix) and parent.name.endswith(".dist-info")}
        for path in sorted(metadata):
            if path.exists() and not any(path.iterdir()):
                mode = stat.S_IMODE(path.stat().st_mode)
                path.rmdir()
                self.removed.append((path, mode))

    def rollback(self) -> None:
        """Revert only our changes and verify every restored file."""
        errors = []
        for path, mode in self.removed:
            try:
                if path.parent.resolve() != path.parent:
                    raise Uncheckable("Путь изменён")
                path.mkdir()
                path.chmod(mode)
            except (OSError, ValueError) as exc:
                errors.append(f"{path} — {exc}")
        for path, original, updated in reversed(self.changes):
            try:
                if path.parent.resolve() != path.parent:
                    raise Uncheckable("Путь изменён")
                current = signature(path)
                if current == original:
                    continue
                if current != updated:
                    raise Uncheckable("Содержимое изменено извне")
                if original is None:
                    path.unlink()
                else:
                    saved = self.saved / path.relative_to(self.prefix)
                    if signature(saved) != original:
                        raise Uncheckable("Повреждена локальная копия")
                    replace(saved, path)
                if signature(path) != original:
                    raise Uncheckable("Не совпадает контрольная сумма")
            except (OSError, ValueError) as exc:
                errors.append(f"{path} — {exc}")
        for path in reversed(self.created):
            try:
                path.rmdir()
            except OSError:
                # Сохраняем файлы, созданные другим процессом.
                pass
        if errors:
            raise Uncheckable("Не восстановлены файлы пакетов: " + "; ".join(errors[:3]))

    def discard(self) -> None:
        """Drop only the two temporary directories created by this transaction."""
        for path in (self.stage, self.saved):
            try:
                shutil.rmtree(path)
            except OSError as exc:
                print(f"[ALEXZ update][warning] Не удалось удалить {path} — {exc}", flush=True)
