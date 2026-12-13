#!/usr/bin/env python3
"""Times the sequential reference, the AI MPI version and the optimized MPI
versions on identical inputs, and checks every result.

For every instance and configuration (nodes x ranks, socket distribution),
each MPI program runs `--warmups` times unmeasured and then `--repeats` times;
the programs take turns run by run, so that slow drifts of the machine affect
them alike. The sequential reference runs once per instance the same way.
Every output goes through `harness.py check` (a valid flow and a cut of the
same value) and every value must match the reference.

Writes to a new directory:
  runs.csv       every run, warmups and failures included
  summary.csv    per program and configuration: mean, sample standard
                 deviation, minimum, speedup over the sequential reference,
                 gain over the AI version (AI mean / mean), parallel efficiency
  inputs.csv     generator parameters and SHA-256 of every input
  metadata.json  versions, hardware, network, launch commands, rank placement
  stats/         with --stats: one extra unmeasured run of every MPI program
                 with GRID_CUT_STATS=1 (the optimized version prints its layout,
                 sweeps and a time breakdown per stage)
  traces/        with --trace LIB: one extra unmeasured run of every MPI
                 program under the PMPI tracer of experiments/sim (LIB is its
                 libmpitrace.so built with the same MPI)

Examples:
  # local, a quick look (MPICH from .mpi):
  python3 experiments/benchmark.py --output experiments/results/local \\
      --configs 1x1 1x2 1x4 --sizes 256x256 512x512 --repeats 5
  # Hype: see experiments/hype.slurm and experiments/hype-versions.slurm

A configuration NODESxRANKS names the cores used: NODES nodes, RANKS/NODES
per node. MPI programs run one rank per core (per hardware thread beyond the
cores). Programs named with --hybrid (MPI + OpenMP, mpi-opt-3) use the same
cores as one rank per socket with OMP_NUM_THREADS threads each (one rank per
node if the cores of a node do not split evenly over its sockets): 1x20 is
20 MPI ranks for the others and 2 ranks x 10 threads for them. runs.csv and
summary.csv give the MPI ranks and threads per rank of every run.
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

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "sequential" / "scripts" / "harness.py"
sys.path.insert(0, str(HARNESS.parent))
import harness  # noqa: E402

# Printed by every rank once per configuration, to record where it runs.
PROBE = ('echo "$(hostname) rank=${SLURM_PROCID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-?}}} '
         'cpu=$(awk \'{print $39}\' /proc/self/stat) $(grep Cpus_allowed_list /proc/self/status)"')


def output_of(command, timeout=60):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error}"


class Config:
    """NODESxRANKS, optionally @block or @cyclic: how srun spreads the ranks of
    a node over its two sockets (--distribution=block:block or block:cyclic)."""

    def __init__(self, text):
        shape, _, sockets = text.partition("@")
        try:
            self.nodes, self.ranks = map(int, shape.lower().split("x"))
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected NODESxRANKS[@block|@cyclic], got {text!r}")
        if self.nodes < 1 or self.ranks < self.nodes or self.ranks % self.nodes:
            raise argparse.ArgumentTypeError(f"{text}: ranks must be a multiple of nodes")
        self.sockets = sockets or "block"
        if self.sockets not in ("block", "cyclic"):
            raise argparse.ArgumentTypeError(f"{text}: socket distribution must be block or cyclic")

    def __str__(self):
        return f"{self.nodes}x{self.ranks}@{self.sockets}"


def shape(args, config, hybrid):
    """(MPI ranks, ranks per node, threads per rank) of a program in a configuration."""
    per_node = config.ranks // config.nodes
    if not hybrid:
        return config.ranks, per_node, 1
    ranks_per_node = args.hybrid_ranks_per_node or args.sockets_per_node
    if per_node % ranks_per_node or per_node < ranks_per_node:
        ranks_per_node = 1
    return config.nodes * ranks_per_node, ranks_per_node, per_node // ranks_per_node


def launch_prefix(args, config, hybrid=False):
    ranks, per_node, threads = shape(args, config, hybrid)
    cores_used = config.ranks // config.nodes
    bind = "cores" if cores_used <= args.cores_per_node else "threads"
    cpus_per_task = args.cpus_per_node // per_node if hybrid else 1
    template = args.hybrid_launcher if hybrid and args.hybrid_launcher else args.launcher
    return shlex.split(template.format(nodes=config.nodes, ranks=ranks, per_node=per_node, bind=bind,
                                       sockets=config.sockets, cpus_per_task=cpus_per_task))


def environment_of(args, name, config, extra=None):
    """The environment of a run: OMP_NUM_THREADS for hybrid programs, --env settings, extra."""
    environment = dict(os.environ)
    if name in args.hybrid:
        environment["OMP_NUM_THREADS"] = str(shape(args, config, True)[2])
    environment.update(args.environments.get(name, {}))
    environment.update(extra or {})
    return environment


def run_once(command, path, result_path, timeout, environment=None):
    """Returns (solve_seconds, value, stderr) after checking the certificate."""
    with result_path.open("w") as out:
        result = subprocess.run([*command, str(path)], stdout=out, stderr=subprocess.PIPE, text=True,
                                timeout=timeout, env=environment)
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
        return float(timing[0]), int(lines.readline().split()[1]), result.stderr


def program(text):
    name, _, path = text.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=BINARY, got {text!r}")
    return name, Path(path).resolve()


def setting(text):
    name, _, assignment = text.partition(":")
    variable, _, value = assignment.partition("=")
    if not name or not variable or "=" not in assignment:
        raise argparse.ArgumentTypeError(f"expected NAME:VARIABLE=VALUE, got {text!r}")
    return name, variable, value


def network_information():
    commands = {
        "ip_link": ["ip", "-br", "link"],
        "ip_addr": ["ip", "-br", "addr"],
        "ibv_devinfo": ["ibv_devinfo"],
        "ucx_info_version": ["ucx_info", "-v"],
        "ucx_info_devices": ["ucx_info", "-d"],
        "ompi_info": ["ompi_info", "--parsable", "--all"],
        "lspci_network": ["sh", "-c", "lspci 2>/dev/null | grep -i -E 'ethernet|infiniband|network'"],
    }
    info = {name: output_of(command) for name, command in commands.items()}
    # ompi_info --all is long: keep the transport lines only.
    info["ompi_info"] = "\n".join(line for line in info["ompi_info"].splitlines()
                                  if re.search(r"(btl|pml|mtl|osc|coll):", line) and "param" not in line)[:20000]
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--program", type=program, action="append", dest="programs",
                        help="NAME=BINARY of an MPI program (repeatable); default ai and opt")
    parser.add_argument("--baseline", default="ai", help="program that gains are measured against")
    parser.add_argument("--reference", type=Path, default=ROOT / "sequential" / "build" / "grid_cut")
    parser.add_argument("--launcher", default="mpiexec -n {ranks}",
                        help="MPI launch prefix; may use {nodes} {ranks} {per_node} {bind} {sockets} "
                             "{cpus_per_task}")
    parser.add_argument("--hybrid-launcher",
                        help="launch prefix for --hybrid programs (default --launcher); {cpus_per_task} is the "
                             "node's hardware threads divided by its ranks")
    parser.add_argument("--hybrid", nargs="+", default=[],
                        help="names of MPI + OpenMP programs (one rank per socket, threads for the rest)")
    parser.add_argument("--env", type=setting, action="append", default=[], dest="settings",
                        help="NAME:VARIABLE=VALUE, an environment setting for program NAME (repeatable)")
    parser.add_argument("--sequential-launcher", default="", help="prefix for the reference, e.g. srun ...")
    parser.add_argument("--configs", type=Config, nargs="+", default=[Config("1x1"), Config("1x2"), Config("1x4")],
                        help="NODESxRANKS[@block|@cyclic]")
    parser.add_argument("--cores-per-node", type=int, default=20)
    parser.add_argument("--cpus-per-node", type=int, default=40, help="hardware threads per node")
    parser.add_argument("--sockets-per-node", type=int, default=2)
    parser.add_argument("--hybrid-ranks-per-node", type=int, default=0,
                        help="MPI ranks per node of hybrid programs (default: one per socket)")
    parser.add_argument("--sizes", type=harness.grid_size, nargs="+", default=[(256, 256), (512, 512), (1000, 1000)])
    parser.add_argument("--families", choices=harness.FAMILIES, nargs="+", default=list(harness.FAMILIES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=900, help="per run, in seconds")
    parser.add_argument("--no-reference", action="store_true", help="skip the sequential program")
    parser.add_argument("--stats", action="store_true", help="one extra run per program with GRID_CUT_STATS=1")
    parser.add_argument("--trace", type=Path, help="libmpitrace.so: one extra traced run per program")
    args = parser.parse_args()
    if args.repeats < 5 or args.warmups < 1:
        parser.error("need at least 5 measured runs after at least one warmup")
    if not args.programs:
        args.programs = [("ai", (ROOT / "mpi" / "build" / "grid_cut_mpi").resolve()),
                         ("opt", (ROOT / "mpi-opt" / "build" / "grid_cut_mpi_opt").resolve())]
    args.environments = {}
    for name, variable, value in args.settings:
        args.environments.setdefault(name, {})[variable] = value
    names = {name for name, _ in args.programs}
    for name in list(args.hybrid) + list(args.environments):
        if name not in names:
            parser.error(f"--hybrid or --env names an unknown program: {name}")
    args.reference = args.reference.resolve()
    for _, binary in args.programs + ([] if args.no_reference else [("sequential", args.reference)]):
        if not binary.exists():
            parser.error(f"missing binary: {binary}")
    if args.trace is not None:
        args.trace = args.trace.resolve()
        if not args.trace.exists():
            parser.error(f"missing tracer: {args.trace}")

    args.output.mkdir(parents=True)
    inputs = args.output / "inputs"
    inputs.mkdir()
    if args.stats:
        (args.output / "stats").mkdir()
    if args.trace:
        (args.output / "traces").mkdir()

    sequential = [*shlex.split(args.sequential_launcher), str(args.reference)]
    metadata = {
        "started": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "python": platform.python_version(),
        "git_commit": output_of(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_status": output_of(["git", "-C", str(ROOT), "status", "--short"]),
        "programs": {name: {"binary": str(path),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "build": (path.parent / "compiler.txt").read_text()
                            if (path.parent / "compiler.txt").exists() else "unavailable"}
                     for name, path in args.programs + [("sequential", args.reference)] if path.exists()},
        "compiler_wrapper": output_of(["mpicxx", "-show"]),
        "mpi_versions": {name: output_of(command) for name, command in
                         (("mpiexec", ["mpiexec", "--version"]), ("ompi_info", ["ompi_info", "--version"]))},
        "slurm_version": output_of(["srun", "--version"]),
        "lscpu": output_of(["lscpu"]),
        "numa": output_of(["numactl", "--hardware"]),
        "network": network_information(),
        "environment": {k: v for k, v in sorted(os.environ.items())
                        if k.startswith(("SLURM_", "OMPI_", "PMIX_", "MPIR_", "UCX_", "I_MPI_", "GRID_CUT_"))},
        "arguments": {k: str(v) for k, v in vars(args).items()},
        "sequential_command": shlex.join(sequential),
        "placement": {str(c): {"command": shlex.join(launch_prefix(args, c)),
                               "probe": output_of([*launch_prefix(args, c), "sh", "-c", PROBE])}
                      for c in args.configs},
        "hybrid_launch": {str(c): {"command": shlex.join(launch_prefix(args, c, True)),
                                   "ranks_per_node_threads": shape(args, c, True)[1:]}
                          for c in args.configs} if args.hybrid else {},
        "program_environment": args.environments,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    key_columns = ["instance", "family", "width", "height", "seed", "program", "nodes", "ranks", "sockets",
                   "mpi_ranks", "threads"]
    failures = 0
    with (args.output / "runs.csv").open("w", newline="") as runs_file, \
            (args.output / "summary.csv").open("w", newline="") as summary_file, \
            (args.output / "inputs.csv").open("w", newline="") as inputs_file:
        runs = csv.writer(runs_file)
        summary = csv.writer(summary_file)
        input_rows = csv.writer(inputs_file)
        runs.writerow([*key_columns, "phase", "run", "solve_seconds", "value", "error"])
        summary.writerow([*key_columns, "runs", "mean_seconds", "stdev_seconds", "min_seconds",
                          "speedup", "gain_over_baseline", "efficiency", "value"])
        input_rows.writerow(["instance", "width", "height", "family", "seed", "sha256"])
        result_path = args.output / "result.txt"
        for width, height in args.sizes:
            for family in args.families:
                for seed in args.seeds:
                    name = f"{family}-{width}x{height}-s{seed}"
                    path = inputs / f"{name}.grid"
                    harness.generate_instance(width, height, family, seed).write(path)
                    input_rows.writerow([name, width, height, family, seed,
                                         hashlib.sha256(path.read_bytes()).hexdigest()])
                    inputs_file.flush()
                    head = [name, family, width, height, seed]
                    expected = None
                    sequential_mean = None

                    def measure(entries):
                        """entries: list of (program name, config, command, environment). Runs them in turn."""
                        nonlocal expected, failures
                        samples = {i: [] for i in range(len(entries))}
                        broken = set()
                        for run in range(args.warmups + args.repeats):
                            phase = "warmup" if run < args.warmups else "measured"
                            for i, (prog, config, command, environment) in enumerate(entries):
                                if i in broken:
                                    continue
                                mpi_ranks, _, threads = shape(args, config, prog in args.hybrid)
                                key = [*head, prog, config.nodes, config.ranks, config.sockets, mpi_ranks, threads]
                                try:
                                    seconds, value, _ = run_once(command, path, result_path, args.timeout,
                                                                 environment)
                                    if expected is not None and value != expected:
                                        raise ValueError(f"value {value} differs from {expected}")
                                    expected = value
                                except (OSError, ValueError, subprocess.SubprocessError) as error:
                                    runs.writerow([*key, phase, run, "", "", str(error)])
                                    print(f"{name} {prog} {config}: FAILED: {error}", flush=True)
                                    failures += 1
                                    broken.add(i)
                                    continue
                                runs.writerow([*key, phase, run, seconds, value, ""])
                                runs_file.flush()
                                if phase == "measured":
                                    samples[i].append(seconds)
                        return samples

                    if not args.no_reference:
                        one = Config("1x1")
                        samples = measure([("sequential", one, sequential, None)])[0]
                        if len(samples) == args.repeats:
                            sequential_mean = statistics.mean(samples)
                            summary.writerow([*head, "sequential", 1, 1, "block", 1, 1, len(samples), sequential_mean,
                                              statistics.stdev(samples), min(samples), 1.0, "", 1.0, expected])
                            print(f"{name} sequential: {sequential_mean:.6f} ± {statistics.stdev(samples):.6f} s",
                                  flush=True)
                    for config in args.configs:
                        entries = [(prog, config, [*launch_prefix(args, config, prog in args.hybrid), str(binary)],
                                    environment_of(args, prog, config)) for prog, binary in args.programs]
                        samples = measure(entries)
                        means = {entries[i][0]: statistics.mean(s) for i, s in samples.items()
                                 if len(s) == args.repeats}
                        for i, s in samples.items():
                            if len(s) < args.repeats:
                                continue
                            prog = entries[i][0]
                            mean, deviation = statistics.mean(s), statistics.stdev(s)
                            speedup = sequential_mean / mean if sequential_mean else ""
                            gain = means[args.baseline] / mean if args.baseline in means else ""
                            efficiency = speedup / config.ranks if speedup != "" else ""
                            mpi_ranks, _, threads = shape(args, config, prog in args.hybrid)
                            summary.writerow([*head, prog, config.nodes, config.ranks, config.sockets,
                                              mpi_ranks, threads, len(s), mean, deviation, min(s), speedup, gain,
                                              efficiency, expected])
                            summary_file.flush()
                            print(f"{name} {prog} {config}: {mean:.6f} ± {deviation:.6f} s"
                                  + (f", gain {gain:.2f}x" if gain != "" else ""), flush=True)
                        # Extra runs, not timed for the summary.
                        for prog, binary in args.programs:
                            command = [*launch_prefix(args, config, prog in args.hybrid), str(binary)]
                            tag = f"{name}-{prog}-{config.nodes}x{config.ranks}-{config.sockets}"
                            if args.stats:
                                environment = environment_of(args, prog, config, {"GRID_CUT_STATS": "1"})
                                try:
                                    _, _, stderr = run_once(command, path, result_path, args.timeout, environment)
                                    (args.output / "stats" / f"{tag}.txt").write_text(stderr)
                                except (OSError, ValueError, subprocess.SubprocessError) as error:
                                    print(f"{tag}: stats run failed: {error}", flush=True)
                            if args.trace:
                                folder = args.output / "traces" / tag
                                folder.mkdir()
                                environment = environment_of(args, prog, config, {
                                    "LD_PRELOAD": str(args.trace), "MPITRACE_DIR": str(folder),
                                    "MPITRACE_POLITE": "0"})
                                try:
                                    run_once(command, path, result_path, args.timeout, environment)
                                except (OSError, ValueError, subprocess.SubprocessError) as error:
                                    print(f"{tag}: traced run failed: {error}", flush=True)
                    path.unlink()
        result_path.unlink(missing_ok=True)
    inputs.rmdir()
    print(f"Results in {args.output}; {failures} failed runs")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
