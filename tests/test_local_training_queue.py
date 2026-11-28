"""Exercise the local launcher with harmless subprocesses and a fake GPU monitor."""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from loomguard.distributed import load_plan

if sys.platform != "linux" or not hasattr(os, "pidfd_open"):
    pytest.skip("Linux detached launcher", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_local_raw_fabrid import QUEUE, queue_runs  # noqa: E402


def test_raw_fabrid_order_uses_the_frozen_plan():
    runs = queue_runs(load_plan(ROOT / "configs/studies/distributed/assignments.yaml"))
    assert [(run.job.job_id, run.profile, run.cfg["rd4ad"]["iterations"]) for run in runs[:2]] == [
        ("raw_fabrid_rd4ad_s0", "unified", 20_000),
        ("raw_fabrid_per_fabric_rd4ad", "Rollo1A", 5_000),
    ]
    assert runs[14].profile == "Rollo7A_held_out"
    assert runs[15].cfg["tag"] == "it1k"
    assert runs[22].cfg["tag"] == "ov32"
    assert [run.cfg["rd4ad"]["seed"] for run in runs[-2:]] == [1, 2]
    assert len({QUEUE.checksum(run) for run in runs}) == len(runs) == 31


@pytest.mark.parametrize("scenario", ["success", "failure", "interrupt", "blocked"])
def test_detached_queue(tmp_path, scenario):
    for name in ("scripts", "logs", "bin"):
        (tmp_path / name).mkdir()
    monitor = tmp_path / "bin/nvidia-smi"
    monitor.write_text("#!/bin/sh\nprintf 'mock gpu sample\\n'\nwhile true; do sleep .1; done\n")
    monitor.chmod(0o700)
    (tmp_path / "scripts/distributed_study.py").write_text("""
import os
from pathlib import Path
import sys
import time

assert sys.argv[sys.argv.index("--queue") + 1] == "standard"
profile = sys.argv[-1]
assert profile != "verified"
Path(f"fitted-{profile}").touch()
if profile == "current" and os.environ["SCENARIO"] == "failure":
    sys.exit(7)
if profile == "current" and os.environ["SCENARIO"] == "interrupt":
    time.sleep(30)
""")
    shim = tmp_path / "worker.py"
    shim.write_text("""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import run_local_mvtec_gate as launcher

root = Path.cwd()
launcher.ARCHIVE = root
launcher.in_frozen_environment = lambda queue, args: [sys.executable, __file__, *args]
launcher.complete = lambda run, pin: run.profile == "verified"
launcher.export = lambda queue, run, pin: (root / f"exported-{run.profile}").touch()

def preflight():
    if os.environ["SCENARIO"] == "blocked":
        raise ValueError("missing promoted MVTec approval")
    job = SimpleNamespace(job_id="mock", queue="standard", owner="A", stage="study")
    return {}, [SimpleNamespace(job=job, profile=name) for name in ("verified", "current", "next")]

queue = launcher.LocalQueue("mock RAW-FABRID", Path(__file__), root / "runtime", Path("mock-shared"), preflight)
launcher.cli(queue)
""")
    env = os.environ | {
        "SCENARIO": scenario,
        "PATH": str(monitor.parent) + os.pathsep + os.environ["PATH"],
        "PYTHONPATH": str(ROOT / "scripts"),
    }

    def command(action):
        return subprocess.run([sys.executable, shim, action], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=10)

    def wait_for(path):
        deadline = time.monotonic() + 8
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert path.is_file(), path

    launch = command("start")
    runtime = tmp_path / "runtime"
    try:
        if scenario == "blocked":
            assert launch.returncode == 1 and "missing promoted MVTec approval" in launch.stderr
            assert not list(tmp_path.glob("fitted-*"))
            assert "FAILED" in command("status").stdout
            return
        assert launch.returncode == 0 and "worker PID" in launch.stdout
        wait_for(tmp_path / "fitted-current")
        if scenario == "interrupt":
            assert "Current profile: mock/current" in command("status").stdout
            assert "holds the training lock" in command("start").stderr
            assert command("stop").returncode == 0
        wait_for(runtime / "exit-code.txt")
        state, code = {"success": ("COMPLETED", 0), "failure": ("FAILED", 7),
                       "interrupt": ("INTERRUPTED", 130)}[scenario]
        assert command("status").stdout.startswith(state)
        assert int((runtime / "exit-code.txt").read_text()) == code
        assert "mock gpu sample" in (runtime / "gpu.csv").read_text()
        assert (tmp_path / "exported-verified").is_file()
        assert not (tmp_path / "fitted-verified").exists()
        assert (tmp_path / "exported-current").exists() == (scenario == "success")
        assert (tmp_path / "exported-next").exists() == (scenario == "success")
    finally:
        if not (runtime / "exit-code.txt").is_file():
            command("stop")
