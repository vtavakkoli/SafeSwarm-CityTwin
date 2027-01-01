"""Safety boundaries around the offline, single-node runner."""

import fcntl
import sys
from zipfile import ZipFile

import pytest

from scripts import v4_parallel as runner


def test_available_workers(tmp_path):
    def count(request="auto", slurm=""):
        return runner.worker_count(request, slurm, affinity=32, cgroup=tmp_path)

    assert count() == 32
    assert count("12", "8") == 8
    assert count("3", "24") == 3
    assert count("128") == 32
    cpu = tmp_path / "cpu.max"
    cpu.write_text("max 100000")
    assert count() == 32
    cpu.write_text("200000 100000")
    assert count("16") == 2
    cpu.write_text("50000 100000")
    assert count() == 1
    cpu.unlink()
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu/cpu.cfs_quota_us").write_text("700000")
    (tmp_path / "cpu/cpu.cfs_period_us").write_text("100000")
    assert count() == 7
    for invalid in ("0", "-2", "inf", "2.5"):
        with pytest.raises(ValueError):
            count(invalid)


def test_tampering_and_path_escape(tmp_path, monkeypatch):
    folder = tmp_path / "reproduction"
    folder.mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    archive = folder / "test.zip"
    with ZipFile(archive, "w") as data:
        data.writestr("results/v4/../../outside", "invalid")
    checksum = folder / "SHA256SUMS"
    checksum.write_text("bad  test.zip")
    with pytest.raises(ValueError, match="checksum"):
        runner.provision(tmp_path, folder)
    checksum.write_text(runner.sha(archive) + "  test.zip")
    with pytest.raises(ValueError, match="Unsafe"):
        runner.provision(tmp_path, folder)
    assert not (tmp_path / "outside").exists()


def test_no_concurrent_writers(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOT_V4", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["parallel", "all"])
    with (tmp_path / "parallel.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            runner.main()


def test_resume_preserves_prior(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOT_V4", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["parallel", "all", "--prior", "new.txt"])
    (tmp_path / "study").mkdir()
    (tmp_path / "study/plan.json").write_text("{}")
    monkeypatch.setattr(runner, "provision", lambda *args: None)
    commands = []
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    with pytest.raises(ValueError, match="frozen"):
        runner.main()
    assert [cmd[2] for cmd in commands] == ["verify"]


def test_dry_run_never_expands_to_full_study(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOT_V4", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["parallel", "run", "--limit", "0"])
    monkeypatch.setattr(runner, "provision", lambda *args: None)
    commands = []
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    runner.main()
    assert [cmd[2:] for cmd in commands] == [["verify"], ["run", "--limit", "0"]]
