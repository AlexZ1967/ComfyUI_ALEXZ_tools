"""Exercise clone retention using isolated job directories and a fake Conda."""

import json
import os
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from module_updates import backups


def job(root, digit, days, phase="done"):
    """Build a minimal job with an independent log and Git backup."""
    directory = root / (digit * 32)
    prefix = directory / "environment-backup"
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "conda-meta/history").write_text("fixture")
    (directory / "worker.log").touch()
    (directory / "module-backup").mkdir()
    (directory / "plan.json").write_text(json.dumps({"id": directory.name, "modules": [{"module": "Fixture"}]}))
    status = directory / "status.json"
    status.write_text(json.dumps({"phase": phase}))
    stamp = time.time() - days * 86400
    os.utime(status, (stamp, stamp))
    return directory


@pytest.fixture
def conda(tmp_path, monkeypatch):
    """Intercept every Conda invocation and constrain deletion to the fixture."""
    base = tmp_path / "conda"
    (base / "bin").mkdir(parents=True)
    (base / "bin/conda").touch()
    monkeypatch.setattr(sys, "prefix", str(base / "envs/test"))

    def remove(command, timeout):
        """Emulate only the expected env remove command in this test."""
        assert command[:-1] == [str(base / "bin/conda"), "env", "remove", "--yes", "--prefix"]
        target = Path(command[-1])
        assert target.parent.parent == tmp_path and target.name == "environment-backup"
        shutil.rmtree(target)

    with patch.object(backups, "run", side_effect=remove) as runner:
        yield runner


def test_keep_last_requires_new_success(tmp_path, conda):
    """Keep the only clone and never expire failed updates."""
    backups.manage(tmp_path, dict(action="policy", policy="keep_last", confirmed=True))
    old = job(tmp_path, "a", 9)
    job(tmp_path, "b", 5, "error")
    backups.manage(tmp_path)
    backups.prune(tmp_path)
    conda.assert_not_called()
    new = job(tmp_path, "d", 1, "cleanup")
    backups.prune(tmp_path, completed=new.name)
    conda.assert_called_once()
    assert (new / "environment-backup").exists()
    assert [item["phase"] for item in backups.entries(tmp_path)] == ["error"]
    assert all((old / name).exists() for name in ("worker.log", "plan.json", "status.json", "module-backup"))


@pytest.mark.parametrize("mode,remaining", [("manual", 4), ("keep_3_days", 2), ("keep_7_days", 3)])
def test_retention(tmp_path, conda, mode, remaining):
    """Apply saved age policies only during cleanup."""
    for digit, age in enumerate([1, 4, 8]):
        job(tmp_path, str(digit), age)
    job(tmp_path, "f", 10, "error")
    backups.manage(tmp_path, dict(action="policy", policy=mode, confirmed=True))
    assert backups.policy(tmp_path) == mode
    conda.assert_not_called()
    backups.manage(tmp_path)
    assert len(backups.entries(tmp_path)) == remaining


def test_explicit_delete_and_guards(tmp_path, conda):
    """Reject unconfirmed, active, redirected and malformed clone paths."""
    failed = job(tmp_path, "a", 9, "error")
    busy = job(tmp_path, "b", 1, "updating")
    redirected = job(tmp_path, "c", 1)
    prefix = redirected / "environment-backup"
    prefix.rename(redirected / "other")
    prefix.symlink_to(failed / "environment-backup")
    entries = backups.entries(tmp_path, sizes=True)
    assert len(entries) == 1 and entries[0]["bytes"] > 0
    for name in ("../escape", busy.name, redirected.name, failed.name):
        with pytest.raises(ValueError):
            backups.manage(tmp_path, dict(action="delete", id=name, confirmed=name != failed.name))
    conda.assert_not_called()
    backups.manage(tmp_path, dict(action="delete", id=failed.name, confirmed=True))
    conda.assert_called_once()
    assert (failed / "worker.log").exists()


def test_default_removes_only_current_after_success(tmp_path, conda):
    """Run worker finalization with fake execution and preserve earlier backups."""
    from module_updates import executor

    old = job(tmp_path, "a", 5)
    failed = job(tmp_path, "b", 3, "error")
    current = job(tmp_path, "c", 1, "queued")
    with patch.object(executor, "execute", side_effect=lambda plan, directory, report: report("done", "ok")):
        executor.wait_and_execute(current / "plan.json", os.getpid(), immediate=True)
    conda.assert_called_once()
    assert not (current / "environment-backup").exists()
    assert (old / "environment-backup").exists() and (failed / "environment-backup").exists()
    assert json.loads((current / "status.json").read_text())["phase"] == "done"


def test_failed_update_keeps_clone(tmp_path, conda):
    """Leave a recovery environment on execution failure."""
    from module_updates import executor

    current = job(tmp_path, "d", 1, "queued")
    with patch.object(executor, "execute", side_effect=ValueError("fixture")):
        executor.wait_and_execute(current / "plan.json", os.getpid(), immediate=True)
    conda.assert_not_called()
    assert (current / "environment-backup").exists()
    assert json.loads((current / "status.json").read_text())["phase"] == "error"


def test_cleanup_failure_does_not_fail_update(tmp_path, conda):
    """Report cleanup errors independently of the completed Git and pip work."""
    from module_updates import executor

    current = job(tmp_path, "e", 1, "queued")
    conda.side_effect = OSError("fixture")
    with patch.object(executor, "execute", side_effect=lambda plan, directory, report: report("done", "ok")):
        executor.wait_and_execute(current / "plan.json", os.getpid(), immediate=True)
    status = json.loads((current / "status.json").read_text())
    assert status["phase"] == "done" and "Ошибка очистки" in status["message"]
    assert (current / "environment-backup").exists()


@pytest.mark.parametrize("verified,manual,retained", [(True, False, False), (True, True, True), (False, False, True)])
def test_rollback_cleanup(tmp_path, conda, verified, manual, retained):
    """Distinguish a verified rollback from a successful update and incomplete recovery."""
    from module_updates import executor

    current = job(tmp_path, "e", 1, "queued")
    if manual:
        backups.manage(tmp_path, dict(action="policy", policy="manual", confirmed=True))
    failure = executor.RestoredUpdate if verified else executor.IncompleteRollback
    with patch.object(executor, "execute", side_effect=failure("fixture")):
        executor.wait_and_execute(current / "plan.json", os.getpid(), immediate=True)
    status = json.loads((current / "status.json").read_text())
    assert status["phase"] == "error"
    assert status["rollback"] == ("verified" if verified else "incomplete")
    assert status["backup_retained"] is retained
    assert (current / "environment-backup").exists() is retained
    assert conda.call_count == int(not retained)


@pytest.mark.parametrize("interrupted", [False, True])
def test_restore_changed_removed_and_added_files(tmp_path, interrupted):
    """Restore changed files and remove newly introduced files even after a partial publish."""
    from module_updates import package_transaction as packages

    prefix = tmp_path / "env"
    prefix.mkdir()
    changed = prefix / "a"
    removed = prefix / "b"
    added = prefix / "lib/new"
    changed.write_bytes(b"old")
    changed.chmod(0o751)
    removed.write_bytes(b"gone")
    txn = packages.PackageTransaction(tmp_path, prefix)
    stage = txn.stage / prefix.relative_to("/")
    (stage / "lib").mkdir(parents=True)
    (stage / "a").write_bytes(b"new")
    (stage / "lib/new").write_bytes(b"added")
    original_replace = packages.replace

    def publish(source, target):
        """Simulate a failure after the first two edits."""
        if interrupted and target == added:
            raise OSError("no space")
        original_replace(source, target)

    with patch.object(packages, "installed_files", return_value={changed, removed}), patch.object(
            packages, "replace", side_effect=publish):
        if interrupted:
            with pytest.raises(OSError):
                txn.apply({"fixture"})
        else:
            txn.apply({"fixture"})
            assert added.read_bytes() == b"added"
    assert changed.read_bytes() == b"new" and not removed.exists()
    txn.rollback()
    assert changed.read_bytes() == b"old" and changed.stat().st_mode & 0o777 == 0o751
    assert removed.read_bytes() == b"gone"
    assert not added.parent.exists()


def test_preserve_external_edit_during_rollback(tmp_path):
    """Never overwrite a file modified by a different process after installation."""
    from module_updates import package_transaction as packages

    prefix = tmp_path / "env"
    prefix.mkdir()
    txn = packages.PackageTransaction(tmp_path, prefix)
    stage = txn.stage / prefix.relative_to("/")
    stage.mkdir(parents=True)
    (stage / "module.py").write_text("installed")
    with patch.object(packages, "installed_files", return_value=set()):
        txn.apply(set())
    target = prefix / "module.py"
    target.write_text("external")
    with pytest.raises(ValueError, match="изменено извне"):
        txn.rollback()
    assert target.read_text() == "external"
