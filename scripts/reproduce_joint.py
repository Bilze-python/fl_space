"""Pin the local joint experiment, verify a second checkout, and run paired CPU trials."""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "experiments/joint-reference.json"
REQUIREMENTS = ROOT / "experiments/joint-requirements.txt"
INPUT = ROOT / "experiments/joint-six.json"
DATA = ROOT / "data"
RAW = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)
PILOT_SEEDS = (17, 42, 97)
STUDY_SEEDS = tuple(range(100, 110))
DEADLINES_MS = (20, 30, 40, 60)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path: Path, data) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8", capture_output=True, check=True
    ).stdout.strip()


def package_pins() -> dict[str, str]:
    return dict(
        line.split("==")
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    )


def package_versions() -> dict:
    versions = {}
    for name, expected in package_pins().items():
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
        if versions[name] != expected:
            print(f"{name} requires {expected}, found {versions[name]}", file=sys.stderr)
    return versions


def fingerprint(download: bool) -> dict:
    import torch
    import torchvision

    if any((DATA / "MNIST/processed").glob("*.pt")):
        raise ValueError("Legacy MNIST cache found. Use a clean checkout with raw IDX files.")
    if download:
        for train in (True, False):
            torchvision.datasets.MNIST(DATA, train=train, download=True)
    files = [
        *sorted((ROOT / "fl_space").rglob("*.py")),
        Path(__file__).resolve(),
        INPUT,
        REQUIREMENTS,
        ROOT / "deploy/demo_data/wetlinks-replay.json",
        ROOT / "web/formation_routes.py",
        ROOT / "web/assets/formation-joint.js",
    ]
    hashes = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(
            path.read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest()
        for path in files
    }
    return {
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "system": platform.system(),
            "architecture": platform.machine(),
            "torch_build": str(torch.__version__),
            "torchvision_build": str(torchvision.__version__),
            "training_device": "cpu",
            "training_threads": 1,
        },
        "packages": package_versions(),
        "sources_sha256": digest(hashes),
        "inputs": {k: v for k, v in hashes.items() if not k.endswith(".py")},
        "mnist": {
            name: hashlib.sha256((DATA / "MNIST/raw" / name).read_bytes()).hexdigest()
            for name in RAW
        },
    }


def differences(wanted: dict, observed: dict, prefix: str = "") -> list[str]:
    """List divergent field names without printing paths or other host environment details."""
    changed = []
    for name in sorted(wanted.keys() | observed.keys()):
        a, b = wanted.get(name), observed.get(name)
        if isinstance(a, dict) and isinstance(b, dict):
            changed.extend(differences(a, b, prefix + name + "."))
        elif a != b or name not in wanted or name not in observed:
            changed.append(prefix + name)
    return changed


def require_commit(head: str, requested: str) -> None:
    if not re.fullmatch("[0-9a-fA-F]{7,40}", requested) or not head.startswith(requested.lower()):
        raise ValueError("Git commit mismatch. Check the pinned GitHub revision.")


def preflight(args, folder: Path) -> dict:
    head = git("rev-parse", "HEAD")
    if not args.capture:
        require_commit(head, args.commit or "")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Tracked changes found. Use a clean checkout.")
    state = fingerprint(args.download)
    write(folder / "environment.json", {"commit": head, **state})
    if not args.capture:
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
        changed = differences(reference["environment"], state)
        if changed:
            raise ValueError("Environment mismatch: " + ", ".join(changed))
    elif state["packages"] != package_pins():
        raise ValueError("The reference machine must match the package pins.")
    print("Checked runtime, source, input, and all four MNIST files.", flush=True)
    return state


def paired_rows(study: dict) -> list[dict]:
    rows = []
    for deadline, trial in study.items():
        for seed in trial["seeds"]:
            for scenario in ("normal", "outage"):
                controls = {}
                for case in ("baseline", "topology_only", "joint_service"):
                    result = trial["runs"][f"{seed}/{case}/{scenario}"]
                    summary = result["summary"]
                    controls[case] = summary
                    rows.append(
                        {
                            "budget_ms": deadline,
                            "seed": seed,
                            "scenario": scenario,
                            "case": case,
                            "partition_sha256": trial["partition_sha256"][str(seed)],
                            **summary,
                            "accuracy_delta_pp_vs_topology": None
                            if case == "baseline"
                            else round(
                                100
                                * (
                                    summary["final_accuracy"]
                                    - controls["topology_only"]["final_accuracy"]
                                ),
                                6,
                            ),
                        }
                    )
    return rows


def run_study(pilot: dict, folder: Path) -> None:
    import torch

    sys.path.insert(0, str(ROOT))
    from fl_space.fl.joint_trial import run_joint_trial

    torch.set_num_threads(1)
    study = {}
    for ms in DEADLINES_MS:
        print(f"Testing the frozen deployments at {ms} ms...", flush=True)
        study[str(ms)] = run_joint_trial(pilot, list(STUDY_SEEDS), DATA, upload_budget_s=ms / 1000)
    rows = paired_rows(study)
    with (folder / "paired.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for deadline in study:
        for scenario in ("normal", "outage"):
            selected = [
                r
                for r in rows
                if r["scenario"] == scenario
                and r["budget_ms"] == deadline
                and r["case"] == "joint_service"
            ]
            deltas = [r["accuracy_delta_pp_vs_topology"] for r in selected]
            groups = {}
            for case in ("baseline", "topology_only", "joint_service"):
                cohort = [
                    r
                    for r in rows
                    if r["scenario"] == scenario
                    and r["budget_ms"] == deadline
                    and r["case"] == case
                ]
                latencies = [
                    r["mean_delivered_latency_ms"]
                    for r in cohort
                    if r["mean_delivered_latency_ms"] is not None
                ]
                groups[case] = {
                    "mean_final_accuracy": statistics.mean(r["final_accuracy"] for r in cohort),
                    "sample_sd_final_accuracy": statistics.stdev(
                        r["final_accuracy"] for r in cohort
                    ),
                    "mean_delivered_updates": statistics.mean(r["delivered"] for r in cohort),
                    "mean_delivered_latency_ms": statistics.mean(latencies) if latencies else None,
                }
            summary.append(
                {
                    "budget_ms": int(deadline),
                    "scenario": scenario,
                    "paired_n": len(deltas),
                    "mean_delta_pp": statistics.mean(deltas),
                    "sample_sd_delta_pp": statistics.stdev(deltas),
                    "cases": groups,
                }
            )
    write(folder / "study.json", {"pilot_sha256": digest(pilot), "deadlines_ms": study})
    write(folder / "summary.json", summary)
    print(f"Recorded {len(rows)} runs. Refer to paired.csv, summary.json and study.json.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", help="Required Git commit, 7 to 40 hexadecimal digits")
    parser.add_argument("--download", action="store_true", help="Download missing MNIST files")
    parser.add_argument("--output", type=Path, default=ROOT / "output/joint-replication")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--capture",
        action="store_true",
        help="Maintainer: create a candidate reference under output",
    )
    modes.add_argument(
        "--run", action="store_true", help="Run the 3-seed replication and check its report"
    )
    modes.add_argument(
        "--study", action="store_true", help="Replicate and run the independent 10-seed sweep"
    )
    args = parser.parse_args()
    if not args.capture and not args.commit:
        parser.error("--commit is required to check or run an experiment")
    folder = args.output.resolve()
    if folder == REFERENCE.parent or folder == ROOT:
        parser.error("Choose a separate results directory")
    folder.mkdir(parents=True, exist_ok=True)
    state = preflight(args, folder)
    if args.capture or args.run or args.study:
        result = folder / "pilot.json"
        command = [sys.executable, "-m", "fl_space.cli", "run", "joint"]
        subprocess.run(
            [
                *command,
                "--input",
                str(INPUT),
                "--wetlinks",
                "--sgp4-check",
                "--order-check",
                "--fl-seeds",
                *map(str, PILOT_SEEDS),
                "-o",
                str(result),
            ],
            check=True,
            cwd=ROOT,
        )
        pilot = json.loads(result.read_text(encoding="utf-8"))
        check = {"environment": state, "pilot_sha256": digest(pilot)}
        if args.capture:
            write(folder / "joint-reference.json", check)
            return 0
        if differences(json.loads(REFERENCE.read_text(encoding="utf-8")), check):
            raise ValueError(
                "Pilot differs from the reference. Keep pilot.json and environment.json for review."
            )
        print("Paired pilot matches the reference.", flush=True)
        if args.study:
            run_study(pilot, folder)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ImportError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Replication stopped: {error}", file=sys.stderr)
        sys.exit(1)
