#!/usr/bin/env python3
"""Run Huzaima's pinned standard RAW-FABRID RD4AD queue after the MVTec checkpoint."""
import os
from pathlib import Path

from run_local_mvtec_gate import ARCHIVE, EXPORT, PIN_SHA, SOURCE, WEIGHTS_SHA, LocalQueue, cli

GATE_SHARED = Path("artifacts/distributed/gate-shared")
FULL_SHARED = Path("artifacts/distributed/full-shared")
FULL_PIN_SHA = "144a80d3f518a46b0183df1c3b5707627e58e128c89413a07907ca247374d40b"
JOB_ORDER = (
    "raw_fabrid_rd4ad_s0",
    "raw_fabrid_per_fabric_rd4ad",
    "raw_fabrid_held_out_rd4ad",
    "raw_fabrid_per_fabric_rd4ad_it1k",
    "raw_fabrid_per_fabric_rd4ad_ov32",
    "raw_fabrid_rd4ad_s1",
    "raw_fabrid_rd4ad_s2",
)


def queue_runs(active):
    jobs = {job.job_id: job for job in active if job.owner == "A" and job.queue == "standard"}
    if set(jobs) != set(JOB_ORDER) or any(
        (job.cfg["dataset"], job.cfg["method"]) != ("raw_fabrid", "rd4ad") for job in jobs.values()
    ):
        raise ValueError("Unexpected Member A standard assignments in the frozen ledger.")
    runs = [run for name in JOB_ORDER for run in jobs[name].runs()]
    if len(runs) != 31 or sum(run.cfg["rd4ad"]["iterations"] for run in runs) != 277_000:
        raise ValueError("Expected 31 RAW-FABRID profiles and 277,000 configured iterations.")
    return runs


def dry_run():
    from distributed_study import PLAN, training_commit
    from loomguard.distributed import load_plan

    if training_commit() != SOURCE:
        raise ValueError("Expected the frozen experimental source and clean training files.")
    for index, run in enumerate(queue_runs(load_plan(PLAN)), 1):
        config = run.cfg["rd4ad"]
        print(f"{index:2} {run.job.stage} {QUEUE.profile_name(run)}: "
              f"{config['iterations']:,} iterations, fit seed {config['seed']}, {run.result}")
    print("31 profiles, 277,000 iterations")


def approved_gate(plan):
    from distributed_study import benchmark_means, check_approval, checkpoint_runs, load_pin
    from loomguard.distributed import digest_file, verify_bundle, verify_result

    for scope, shared, sha in (("gate", GATE_SHARED, PIN_SHA), ("full", FULL_SHARED, FULL_PIN_SHA)):
        original = ARCHIVE / "incoming/member-b/pins" / scope / "datasets.json"
        if any(digest_file(path) != sha for path in (original, shared / "datasets.json")):
            raise ValueError(f"Original and installed {scope} pins must match the accepted SHA-256.")
    pin, active = load_pin(plan, FULL_SHARED)
    approval = check_approval(active, pin, FULL_SHARED, "gate")
    gate_pin, gate_jobs = load_pin(plan, GATE_SHARED)
    check_approval(gate_jobs, gate_pin, GATE_SHARED, "gate")
    if (GATE_SHARED / "gate.json").read_bytes() != (FULL_SHARED / "gate.json").read_bytes():
        raise ValueError("The original and promoted MVTec approvals differ.")

    results = []
    for run in checkpoint_runs(active, "gate"):
        if digest_file(run.result) != approval["result_sha256"][run.result.as_posix()]:
            raise ValueError(f"{run.result}: canonical result differs from the approved MVTec evidence.")
        result = verify_result(run, run.result, pin)
        verify_bundle(run, run.bundle, result)
        results.append(result)
    rd4ad = [result for result in results if result["method"] == "rd4ad"]
    if (benchmark_means(results) != approval["means"]
            or max(result["peak_vram_gb"] for result in rd4ad) != approval["rd4ad_peak_vram_gb"]):
        raise ValueError("The promoted MVTec approval differs from verified benchmark measurements.")
    return pin, active, rd4ad


def same_machine(recorded, current):
    return all(recorded.get(field) == current[field] for field in ("machine", "gpu"))


def preflight():
    from distributed_study import PLAN, WORK, check_inputs, hardware, ready_context, training_commit
    from loomguard.distributed import digest_file, load_plan, read_json, verify_result

    if training_commit() != SOURCE:
        raise ValueError("Expected the frozen experimental source and clean training files.")
    pin, active, gate_results = approved_gate(load_plan(PLAN))
    runs = queue_runs(active)
    machine = hardware("A")
    if machine["gpu"] != "NVIDIA GeForce RTX 5060 Ti" or not all(
        same_machine(result["distributed"]["hardware"], machine) for result in gate_results
    ):
        raise ValueError("RAW-FABRID requires the prepared Member A machine and RTX 5060 Ti.")
    ready_file = WORK / "ready-A.json"
    expected = ready_context(pin, PLAN, "A", machine)
    if not ready_file.is_file():
        raise ValueError("Run fresh Member A preparation with the full pin and --queue standard.")
    ready = read_json(ready_file)
    if (any(ready.get(k) != v for k, v in expected.items())
            or ready.get("version") != 2 or not ready.get("environment_review")
            or ready.get("bundle_location") != str(EXPORT)
            or ready.get("verified_configs") != sorted({run.job.config for run in runs})
            or ready_file.stat().st_mtime_ns < (FULL_SHARED / "gate.json").stat().st_mtime_ns):
        raise ValueError("Run fresh Member A preparation with the full pin and --queue standard after promotion.")
    weights = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/wide_resnet50_2-95faca4d.pth"
    if digest_file(weights) != WEIGHTS_SHA:
        raise ValueError("Approved frozen backbone checksum mismatch.")
    check_inputs({run.job.job_id: run.job for run in runs}.values(), pin)
    for run in runs:
        if run.result.exists() or run.result.is_symlink():
            result = verify_result(run, run.result, pin)
            if not same_machine(result["distributed"]["hardware"], machine):
                raise ValueError(f"{run.result}: existing result was fitted on a different machine.")
        elif QUEUE.checksum(run).exists():
            raise ValueError(f"{run.result}: restore the verified private export before retrying.")
    return pin, runs


QUEUE = LocalQueue("RAW-FABRID RD4AD", Path(__file__).resolve(), ARCHIVE / "runtime/raw-fabrid",
                   FULL_SHARED, preflight, dry_run=dry_run)

if __name__ == "__main__":
    cli(QUEUE)
