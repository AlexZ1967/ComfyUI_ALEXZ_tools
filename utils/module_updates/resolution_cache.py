"""Reuse dependency resolutions across refreshes in one server session."""

from __future__ import annotations

import copy
import logging
import threading
import time

from .dependencies import DependencyRisk, MissingWheel, Uncheckable, VersionConflict


class ResolutionCache:
    """Keep bounded copies of pip results without retaining Git or execution decisions."""

    def __init__(self):
        """Initialize a process-local cache shared by the check threads."""
        self.entries = {}
        self.lock = threading.Lock()

    def resolve(self, key, resolve, label="Общий набор"):
        """Cache completed resolutions, short-lived conflicts and missing wheel results."""
        with self.lock:
            entry = self.entries.get(key)
        if entry and time.monotonic() < entry[0]:
            logging.info("[ALEXZ update] %s: результат проверки зависимостей из кэша", label)
            _, error, value = entry
            if error:
                raise error(value)
            return copy.deepcopy(value)
        try:
            value = resolve()
        except Uncheckable as exc:
            if isinstance(exc, VersionConflict):
                self.store(key, 300, VersionConflict, exc.detail.copy())
            elif isinstance(exc, DependencyRisk):
                self.store(key, 300, DependencyRisk, str(exc))
            elif isinstance(exc, MissingWheel):
                self.store(key, 120, MissingWheel, str(exc))
            raise
        self.store(key, 300 if value.get("conflicts") else 1800, None, copy.deepcopy(value))
        return value

    def store(self, key, ttl, error, value):
        """Drop expired entries and cap memory use across unrelated environments."""
        with self.lock:
            now = time.monotonic()
            self.entries = {k: v for k, v in self.entries.items() if v[0] > now}
            if len(self.entries) >= 128:
                self.entries.pop(next(iter(self.entries)))
            self.entries[key] = (now + ttl, error, value)
