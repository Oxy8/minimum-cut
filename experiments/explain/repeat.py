#!/usr/bin/env python3
"""Runs MPI program variants many times each, taking turns, and keeps per run
what explains its time: the solve time and the stages (GRID_CUT_STATS), the
time every rank spent in each kind of MPI call (libwhere.so with WHERE_TIMES),
and how the TCP and network-card counters of every node changed during the
run (netcount.sh before and after). Used by experiments/hype-explain.slurm.

Unlike benchmark.py it is made for counting rare events (a stall, a hang)
over many runs of a few variants: one input at a time, every variant once per
turn, no retries, and a run that times out is recorded and not run again.

A variant is NAME BINARY NODESxRANKS [hybrid] [VARIABLE=VALUE ...]: with
`hybrid`, the cores of a node go to one rank per socket with OMP_NUM_THREADS
threads each, as in benchmark.py.

Writes to a new directory:
  runs.csv      one line per run: status, times, the stage breakdown, the
                longest single MPI calls, and the change of every counter
                summed over the nodes (one column each)
  counters.csv  the counters that changed, per run and node
  stderr/       what each run printed on standard error (gzip), for
                summarize.py and for failed runs
  metadata.json the command line, the variants and the launch commands

Example (local, MPICH):
  python3 experiments/explain/repeat.py --output /tmp/explain --runs 3 \\
      --launcher "mpiexec -n {ranks}" --input noise-256.grid \\
      --variant opt2 mpi-opt-2/build/grid_cut_mpi_opt2 1x4 \\
      --variant opt2-w1 mpi-opt-2/build/grid_cut_mpi_opt2 1x4 GRID_CUT_COLLECT_WINDOW=1
"""
import argparse
import csv
import gzip
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "sequential" / "scripts" / "harness.py"

# Columns of runs.csv taken from GRID_CUT_STATS ("stage max/mean seconds:").
STAGES = ["layout+distribute", "build", "drain", "relabel", "ghost push", "flow exchange", "collect"]


class Variant:
    def __init__(self, words):
        if len(words) < 3:
            raise argparse.ArgumentTypeError("expected NAME BINARY NODESxRANKS [hybrid] [VARIABLE=VALUE ...]")
        self.name, binary, config = words[:3]
        self.binary = Path(binary).resolve()
        try:
            self.nodes, self.cores = map(int, config.lower().split("x"))
        except ValueError:
            raise argparse.ArgumentTypeError(f"{self.name}: expected NODESxRANKS, got {config!r}") from None
        if self.nodes < 1 or self.cores % self.nodes:
            raise argparse.ArgumentTypeError(f"{self.name}: ranks must be a multiple of nodes")
        self.config = config
        self.hybrid = False
        self.environment = {}
        for word in words[3:]:
            if word == "hybrid":
                self.hybrid = True
            elif "=" in word:
                variable, value = word.split("=", 1)
                self.environment[variable] = value
            else:
                raise argparse.ArgumentTypeError(f"{self.name}: unexpected {word!r}")

    def shape(self, sockets):
        """(MPI ranks, ranks per node, threads per rank, CPUs per task)."""
        per_node = self.cores // self.nodes
        if not self.hybrid:
            return self.cores, per_node, 1, 1
        ranks_per_node = sockets if per_node % sockets == 0 and per_node >= sockets else 1
        return self.nodes * ranks_per_node, ranks_per_node, per_node // ranks_per_node, 0


def launch_command(args, variant):
    ranks, per_node, threads, _ = variant.shape(args.sockets_per_node)
    bind = "cores" if variant.cores // variant.nodes <= args.cores_per_node else "threads"
    cpus_per_task = args.cpus_per_node // per_node if variant.hybrid else 1
    template = args.hybrid_launcher if variant.hybrid and args.hybrid_launcher else args.launcher
    return shlex.split(template.format(nodes=variant.nodes, ranks=ranks, per_node=per_node, bind=bind,
                                       cpus_per_task=cpus_per_task)), threads


def snapshot(command):
    """{host: {counter: value}} from netcount.sh on every node, or {} without."""
    if not command:
        return {}
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return {}
    counters = {}
    for line in result.stdout.splitlines():
        words = line.split()
        if not words:
            continue
        values = {}
        for word in words[1:]:
            key, _, value = word.partition("=")
            try:
                values[key] = int(value)
            except ValueError:
                pass
        counters[words[0]] = values
    return counters


def stop(process):
    """SIGUSR1 (libwhere.so: every rank says where it is), SIGINT (srun lists
    the tasks still running), two SIGINTs within a second (srun ends the job
    step and its tasks), then kill. Returns standard error."""
    for numbers, wait in (((signal.SIGUSR1,), 5), ((signal.SIGINT,), 3), ((signal.SIGINT, signal.SIGINT), 10)):
        try:
            for number in numbers:
                process.send_signal(number)
                time.sleep(0.2)
            return process.communicate(timeout=wait)[1]
        except subprocess.TimeoutExpired:
            pass
    process.kill()
    return process.communicate()[1]


def parse_where_times(stderr):
    """[(rank, host, seconds, outside, {kind: (calls, total, longest)})] from WHERE_TIMES lines."""
    ranks = []
    for line in stderr.splitlines():
        if not line.startswith("where_times "):
            continue
        head, *items = line.split(" | ")
        words = head.split()
        try:
            rank, host, seconds, outside = int(words[2]), words[3], float(words[5]), float(words[7])
        except (IndexError, ValueError):
            continue
        kinds = {}
        for item in items:
            parts = item.rsplit(" ", 3)
            if len(parts) == 4:
                try:
                    kinds[parts[0]] = (int(parts[1]), float(parts[2]), float(parts[3]))
                except ValueError:
                    pass
        ranks.append((rank, host, seconds, outside, kinds))
    return ranks


def summarize_stderr(stderr):
    """The columns of runs.csv that come from what the run printed."""
    row = {}
    timing = re.findall(r"^solve_seconds (\S+)$", stderr, re.MULTILINE)
    row["solve_seconds"] = timing[0] if len(timing) == 1 else ""
    stages = re.search(r"^stage max/mean seconds:(.*)$", stderr, re.MULTILINE)
    if stages:
        for name, value in re.findall(r" ([a-z+ ]+?)=([0-9.e+-]+)/", stages.group(1)):
            row[f"{name.strip().replace(' ', '_')}_max"] = value
    layout = re.search(r"^layout (\S+) .* sweeps (\d+)\+(\d+) relabel_rounds (\d+)", stderr, re.MULTILINE)
    if layout:
        row["layout"] = layout.group(1)
        row["sweeps"] = int(layout.group(2)) + int(layout.group(3))
        row["relabel_rounds"] = layout.group(4)
    ranks = parse_where_times(stderr)
    if ranks:
        def longest(kind, only_rank=None):
            best = (0.0, "")
            for rank, _, _, _, kinds in ranks:
                if only_rank is not None and rank != only_rank:
                    continue
                if kind in kinds and kinds[kind][2] > best[0]:
                    best = (kinds[kind][2], rank)
            return best
        row["where_ranks"] = len(ranks)
        row["longest_send"], row["longest_send_rank"] = longest("MPI_Send")
        row["rank0_longest_wait"] = longest("MPI_Wait", 0)[0]
        row["longest_test_loop"], row["longest_test_loop_rank"] = longest("MPI_Test loop")
        row["longest_allreduce"] = longest("MPI_Allreduce")[0]
        row["longest_waitall"] = longest("MPI_Waitall")[0]
    return row


def run_once(args, variant, path, result_path):
    command, threads = launch_command(args, variant)
    environment = dict(os.environ)
    if variant.hybrid:
        environment["OMP_NUM_THREADS"] = str(threads)
    if args.stats:
        environment["GRID_CUT_STATS"] = "1"
    if args.where_times:
        environment["WHERE_TIMES"] = "1"
    environment.update(variant.environment)
    if args.diagnose:
        command = [*command, "env", f"LD_PRELOAD={args.diagnose.resolve()}"]
    command = [*command, str(variant.binary), str(path)]
    start = time.monotonic()
    with result_path.open("w") as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.PIPE, text=True, env=environment)
        try:
            stderr = process.communicate(timeout=args.timeout)[1]
            status = "ok" if process.returncode == 0 else f"exit {process.returncode}"
        except subprocess.TimeoutExpired:
            stderr = stop(process)
            status = "timeout"
    return status, time.monotonic() - start, stderr, command


def check(path, result_path):
    result = subprocess.run([sys.executable, str(HARNESS), "check", str(path), str(result_path)],
                            capture_output=True, text=True)
    return result.returncode == 0, (result.stdout + result.stderr).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--variant", nargs="+", action="append", dest="variants", required=True,
                        metavar="WORD", help="NAME BINARY NODESxRANKS [hybrid] [VARIABLE=VALUE ...]")
    parser.add_argument("--input", type=Path, nargs="+", action="extend", dest="inputs", required=True)
    parser.add_argument("--runs", type=int, default=10, help="runs of every variant on every input")
    parser.add_argument("--timeout", type=float, default=60, help="per run, in seconds")
    parser.add_argument("--launcher", default="mpiexec -n {ranks}",
                        help="prefix with {nodes} {ranks} {per_node} {bind}")
    parser.add_argument("--hybrid-launcher", default="", help="the same for hybrid variants, plus {cpus_per_task}")
    parser.add_argument("--counters", default="", help="command printing every node's counters (netcount.sh)")
    parser.add_argument("--diagnose", type=Path, help="libwhere.so, preloaded into every rank")
    parser.add_argument("--where-times", action="store_true", help="WHERE_TIMES=1 (needs --diagnose)")
    parser.add_argument("--no-stats", dest="stats", action="store_false", help="runs without GRID_CUT_STATS=1")
    parser.add_argument("--check", choices=("first", "all", "none"), default="first",
                        help="harness.py check on the first run of each variant and input (default), all or none")
    parser.add_argument("--cores-per-node", type=int, default=20)
    parser.add_argument("--cpus-per-node", type=int, default=40)
    parser.add_argument("--sockets-per-node", type=int, default=2)
    args = parser.parse_args()
    try:
        args.variants = [Variant(words) for words in args.variants]
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    if len({v.name for v in args.variants}) != len(args.variants):
        parser.error("two variants share a name")
    if args.where_times and not args.diagnose:
        parser.error("--where-times needs --diagnose LIB")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "stderr").mkdir()
    counters_command = shlex.split(args.counters) if args.counters else []

    metadata = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "nodes": os.environ.get("SLURM_JOB_NODELIST", ""),
        "variants": [{"name": v.name, "binary": str(v.binary), "config": v.config, "hybrid": v.hybrid,
                      "environment": v.environment, "launch": shlex.join(launch_command(args, v)[0])}
                     for v in args.variants],
        "inputs": [str(p) for p in args.inputs],
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    base = ["variant", "input", "run", "config", "status", "wall_seconds", "solve_seconds", "certificate"]
    rows, counter_rows, counter_names = [], [], set()
    result_path = args.output / "result.txt"
    checked = set()
    for run in range(1, args.runs + 1):
        for path in args.inputs:
            for variant in args.variants:
                before = snapshot(counters_command)
                status, wall, stderr, command = run_once(args, variant, path, result_path)
                after = snapshot(counters_command)
                tag = f"{variant.name}-{path.stem}-{run}"
                row = {"variant": variant.name, "input": path.stem, "run": run, "config": variant.config,
                       "status": status, "wall_seconds": f"{wall:.3f}"}
                row.update(summarize_stderr(stderr))
                key = (variant.name, path.stem)
                if status == "ok" and (args.check == "all" or (args.check == "first" and key not in checked)):
                    valid, message = check(path, result_path)
                    row["certificate"] = "valid" if valid else "rejected"
                    if not valid:
                        stderr += f"\ncertificate: {message}\n"
                    checked.add(key)
                for host in sorted(after):
                    for name, value in after[host].items():
                        if name == "Tcp.RtoMin":
                            row["rto_min_ms"] = value
                            continue
                        delta = value - before.get(host, {}).get(name, value)
                        row[name] = row.get(name, 0) + delta
                        counter_names.add(name)
                        if delta:
                            counter_rows.append({"variant": variant.name, "input": path.stem, "run": run,
                                                 "host": host, "counter": name, "delta": delta})
                with gzip.open(args.output / "stderr" / f"{tag}.txt.gz", "wt") as file:
                    file.write(f"command: {shlex.join(command)}\nstatus: {status}\n\n{stderr}")
                rows.append(row)
                collect = row.get("collect_max", "")
                print(f"{tag}: {status} wall {wall:.2f} s solve {row.get('solve_seconds') or '-'}"
                      f" collect {collect or '-'}" + (f" retrans {row['Tcp.RetransSegs']}"
                                                      if "Tcp.RetransSegs" in row else ""), flush=True)
    result_path.unlink(missing_ok=True)

    extra = sorted({k for r in rows for k in r} - set(base) - counter_names)
    columns = base + extra + sorted(counter_names)
    with (args.output / "runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "counters.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["variant", "input", "run", "host", "counter", "delta"])
        writer.writeheader()
        writer.writerows(counter_rows)
    metadata["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    failed = sum(r["status"] != "ok" for r in rows)
    print(f"{len(rows)} runs, {failed} failed or timed out; results in {args.output}")


if __name__ == "__main__":
    main()
