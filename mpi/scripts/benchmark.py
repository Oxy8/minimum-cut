#!/usr/bin/env python3
"""Times the MPI program and the sequential reference on identical inputs.

Writes to a new directory:
  raw.csv        every run, including warmups and failures
  summary.csv    mean, sample standard deviation and speedup per configuration
  metadata.json  versions, hardware, launch commands and rank placement
  instances.csv  generator parameters and SHA-256 of every input
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "sequential" / "scripts" / "harness.py"
sys.path.insert(0, str(HARNESS.parent))
import harness  # noqa: E402

# Printed by every rank before the runs, to record where the launcher puts it.
PROBE = ('echo "$(hostname) rank=${SLURM_PROCID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-?}}} '
         '$(grep Cpus_allowed_list /proc/self/status)"')


def output_of(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error}"


def configuration(text):
    try:
        nodes, ranks = map(int, text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected NODESxRANKS, got {text!r}")
    if nodes < 1 or ranks < nodes:
        raise argparse.ArgumentTypeError(f"{text}: need at least one rank per node")
    return nodes, ranks


def launcher(args, nodes, ranks):
    bind = "cores" if ranks <= nodes * args.cores_per_node else "threads"
    return shlex.split(args.launcher.format(nodes=nodes, ranks=ranks, bind=bind))


def run_once(command, path, result_path, timeout):
    """Returns (solve_seconds, value), after checking the certificate."""
    with result_path.open("w") as out:
        result = subprocess.run([*command, str(path)], stdout=out, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if result.returncode:
        raise ValueError(f"exit {result.returncode}: {result.stderr.strip()[-500:]}")
    timing = re.findall(r"^solve_seconds (\S+)$", result.stderr, re.MULTILINE)
    if len(timing) != 1:
        raise ValueError(f"unexpected standard error: {result.stderr.strip()[-500:]}")
    check = subprocess.run([sys.executable, str(HARNESS), "check", str(path), str(result_path)],
                           capture_output=True, text=True)
    if check.returncode:
        raise ValueError(f"certificate rejected: {check.stderr.strip()}")
    with result_path.open() as lines:
        return float(timing[0]), int(lines.readline().split()[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, default=ROOT / "mpi" / "build" / "grid_cut_mpi")
    parser.add_argument("--reference", type=Path, default=ROOT / "sequential" / "build" / "grid_cut")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--launcher", default="mpiexec -n {ranks}",
                        help="MPI launch command; may use {nodes}, {ranks} and {bind}")
    parser.add_argument("--sequential-launcher", default="", help="prefix for the reference, e.g. an srun command")
    parser.add_argument("--configs", type=configuration, nargs="+",
                        default=[(1, 1), (1, 2), (1, 4)], help="NODESxRANKS")
    parser.add_argument("--cores-per-node", type=int, default=20)
    parser.add_argument("--sizes", type=harness.grid_size, nargs="+", default=[(256, 256), (512, 512), (1000, 1000)])
    parser.add_argument("--families", choices=harness.FAMILIES, nargs="+", default=list(harness.FAMILIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=900, help="per run, in seconds")
    args = parser.parse_args()
    if args.repeats < 5 or args.warmups < 1:
        parser.error("need at least 5 measured runs after at least one warmup")
    args.binary, args.reference = args.binary.resolve(), args.reference.resolve()
    for binary in (args.binary, args.reference):
        if not binary.exists():
            parser.error(f"missing binary: {binary}")

    args.output.mkdir(parents=True)
    inputs = args.output / "inputs"
    inputs.mkdir()

    configs = [("sequential", 1, 1, [*shlex.split(args.sequential_launcher), str(args.reference)])]
    configs += [("mpi", nodes, ranks, [*launcher(args, nodes, ranks), str(args.binary)])
                for nodes, ranks in args.configs]

    build_info = {name: path.read_text() if path.exists() else "unavailable" for name, path in
                  (("mpi", args.binary.parent / "compiler.txt"),
                   ("sequential", args.reference.parent / "compiler.txt"))}
    metadata = {
        "started": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "git_commit": output_of(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_status": output_of(["git", "-C", str(ROOT), "status", "--short"]),
        "build": build_info,
        "compiler_wrapper": output_of(["mpicxx", "-show"]),
        "mpi_versions": {name: output_of(command) for name, command in
                         (("mpiexec", ["mpiexec", "--version"]), ("ompi_info", ["ompi_info", "--version"]))},
        "slurm_version": output_of(["srun", "--version"]),
        "lscpu": output_of(["lscpu"]),
        "environment": {k: v for k, v in sorted(os.environ.items())
                        if k.startswith(("SLURM_", "OMPI_", "PMIX_", "MPIR_", "UCX_", "I_MPI_"))},
        "arguments": {k: str(v) for k, v in vars(args).items()},
        "placement": {f"{nodes}x{ranks}": {"command": shlex.join(command),
                                           "probe": output_of([*launcher(args, nodes, ranks), "sh", "-c", PROBE])}
                      for kind, nodes, ranks, command in configs if kind == "mpi"},
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    columns = ["instance", "program", "nodes", "ranks"]
    with (args.output / "raw.csv").open("w", newline="") as raw_file, \
            (args.output / "summary.csv").open("w", newline="") as summary_file, \
            (args.output / "instances.csv").open("w", newline="") as instance_file:
        raw = csv.writer(raw_file)
        summary = csv.writer(summary_file)
        instance_rows = csv.writer(instance_file)
        raw.writerow([*columns, "phase", "run", "solve_seconds", "value", "error"])
        summary.writerow([*columns, "runs", "mean_seconds", "stdev_seconds", "speedup", "value"])
        instance_rows.writerow(["instance", "width", "height", "family", "seed", "sha256"])
        failures = 0
        for width, height in args.sizes:
            for family in args.families:
                for seed in args.seeds:
                    name = f"{family}-{width}x{height}-s{seed}"
                    path = inputs / f"{name}.grid"
                    harness.generate_instance(width, height, family, seed).write(path)
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    instance_rows.writerow([name, width, height, family, seed, digest])
                    instance_file.flush()
                    expected = sequential_mean = None
                    for kind, nodes, ranks, command in configs:
                        key = [name, kind, nodes, ranks]
                        samples = []
                        for run in range(args.warmups + args.repeats):
                            phase = "warmup" if run < args.warmups else "measured"
                            try:
                                seconds, value = run_once(command, path, args.output / "result.txt", args.timeout)
                                if expected is not None and value != expected:
                                    raise ValueError(f"value {value} differs from {expected}")
                                expected = value
                            except (OSError, ValueError, subprocess.SubprocessError) as error:
                                raw.writerow([*key, phase, run, "", "", str(error)])
                                print(f"{name} {kind} {nodes}x{ranks}: FAILED: {error}", flush=True)
                                failures += 1
                                break  # the other runs of this configuration would fail too
                            raw.writerow([*key, phase, run, seconds, value, ""])
                            raw_file.flush()
                            if phase == "measured":
                                samples.append(seconds)
                        if len(samples) < args.repeats:
                            continue
                        mean, deviation = statistics.mean(samples), statistics.stdev(samples)
                        if kind == "sequential":
                            sequential_mean = mean
                        speedup = sequential_mean / mean if sequential_mean else ""
                        summary.writerow([*key, len(samples), mean, deviation, speedup, expected])
                        summary_file.flush()
                        print(f"{name} {kind} {nodes}x{ranks}: {mean:.6f} ± {deviation:.6f} s", flush=True)
                    path.unlink()
    (args.output / "result.txt").unlink(missing_ok=True)
    inputs.rmdir()
    print(f"Results in {args.output}; {failures} failed configurations")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
