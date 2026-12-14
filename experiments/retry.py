#!/usr/bin/env python3
"""Reruns what failed in a results folder of benchmark.py.

A cell is one program on one configuration of one instance (or the sequential
reference on an instance). A cell failed when runs.csv has an error for it and
summary.csv has no row for it (benchmark.py gives a cell up after a failed
run). This runs benchmark.py again on those cells only, with the programs,
settings and launch commands recorded in the folder's metadata.json, into a
new folder; report.py joins the two:

  python3 experiments/retry.py experiments/results/hype-all-844908 --dry-run
  python3 experiments/retry.py experiments/results/hype-all-844908 \\
      --output experiments/results/hype-all-844908-retry --retries 3 --timeout 300
  python3 experiments/report.py experiments/results/hype-all-844908 \\
      experiments/results/hype-all-844908-retry ...

Each run of a cell is tried up to 1 + --retries times; with --diagnose, a run
that times out reports where each rank waits (see benchmark.py). A cell that
failed with a wrong answer is listed and left out: that is a bug to look at,
not bad luck (--wrong-answers too reruns it). Options that retry.py does not
know go to benchmark.py. On Hype, experiments/hype-retry.slurm runs this.
"""
import argparse
import ast
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELL = ["instance", "program", "nodes", "ranks", "sockets"]


def cell_of(row):
    return tuple(row[c] for c in CELL)


def wrong_answer(error):
    return error.startswith("certificate rejected") or (error.startswith("value ") and " differs from " in error)


def failed_cells(folder):
    """{cell: (errors, instance row)} for the cells without a summary row."""
    with (folder / "runs.csv").open() as file:
        runs = list(csv.DictReader(file))
    with (folder / "summary.csv").open() as file:
        done = {cell_of(r) for r in csv.DictReader(file)}
    failed = {}
    for r in runs:
        if r["error"] and cell_of(r) not in done:
            failed.setdefault(cell_of(r), ([], r))[0].append(r["error"])
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="results folder of benchmark.py")
    parser.add_argument("--output", type=Path, help="new folder (default FOLDER-retry, FOLDER-retry2, ...)")
    parser.add_argument("--retries", type=int, default=3, help="further attempts of each run (default 3)")
    parser.add_argument("--timeout", type=float, default=300, help="per run, in seconds (default 300)")
    parser.add_argument("--diagnose", type=Path, help="libwhere.so of experiments/hang")
    parser.add_argument("--wrong-answers", action="store_true", help="also rerun cells that gave a wrong answer")
    parser.add_argument("--dry-run", action="store_true", help="list the cells and the command only")
    args, extra = parser.parse_known_args()

    failed = failed_cells(args.folder)
    wrong = {c: v for c, v in failed.items() if any(wrong_answer(e) for e in v[0])}
    for cell, (errors, _) in sorted(wrong.items()):
        action = "rerun" if args.wrong_answers else "not rerun"
        print(f"wrong answer, {action}: {' '.join(cell)}: {errors[-1]}", flush=True)
    if not args.wrong_answers:
        failed = {c: v for c, v in failed.items() if c not in wrong}
    if not failed:
        print(f"Nothing to rerun in {args.folder}", flush=True)
        return 0
    for cell, (errors, _) in sorted(failed.items()):
        print(f"rerun: {' '.join(cell)} ({len(errors)} failed: {errors[-1][:120]})", flush=True)

    metadata = json.loads((args.folder / "metadata.json").read_text())
    a = metadata["arguments"]
    rows = [row for _, row in failed.values()]
    programs = [p for p in metadata["programs"] if p != "sequential" and any(r["program"] == p for r in rows)]
    hybrid = [p for p in ast.literal_eval(a.get("hybrid", "[]")) if p in programs]
    environment = metadata.get("program_environment", {})
    output = args.output
    if output is None:
        output = args.folder.with_name(args.folder.name + "-retry")
        k = 2
        while output.exists():
            output = args.folder.with_name(f"{args.folder.name}-retry{k}")
            k += 1

    def unique(values):
        return list(dict.fromkeys(values))

    command = [sys.executable, str(HERE / "benchmark.py"), "--output", str(output),
               "--launcher", a["launcher"], "--sequential-launcher", a.get("sequential_launcher", ""),
               "--reference", a["reference"], "--baseline", a["baseline"],
               "--cores-per-node", a["cores_per_node"], "--cpus-per-node", a["cpus_per_node"],
               "--sockets-per-node", a["sockets_per_node"],
               "--hybrid-ranks-per-node", a.get("hybrid_ranks_per_node", "0"),
               "--repeats", a["repeats"], "--warmups", a["warmups"],
               "--retries", str(args.retries), "--timeout", f"{args.timeout:g}",
               "--sizes", *unique(f"{r['width']}x{r['height']}" for r in rows),
               "--families", *unique(r["family"] for r in rows),
               "--seeds", *unique(r["seed"] for r in rows),
               "--configs", *(unique(f"{r['nodes']}x{r['ranks']}@{r['sockets']}" for r in rows
                                     if r["program"] != "sequential") or ["1x1"])]
    if a.get("hybrid_launcher") not in (None, "None"):
        command += ["--hybrid-launcher", a["hybrid_launcher"]]
    for p in programs:
        command += ["--program", f"{p}={metadata['programs'][p]['binary']}"]
    if hybrid:
        command += ["--hybrid", *hybrid]
    for p in programs:
        for variable, value in environment.get(p, {}).items():
            command += ["--env", f"{p}:{variable}={value}"]
    if not any(row["program"] == "sequential" for row in rows):
        command.append("--no-reference")
    if a.get("stats") == "True":
        command.append("--stats")
    if args.diagnose:
        command += ["--diagnose", str(args.diagnose)]
    command += extra

    if args.dry_run:
        print(" ".join(command))
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CELL)
        writer.writerows(sorted(failed))
        cells = Path(file.name)
    try:
        return subprocess.run([*command, "--cells", str(cells)]).returncode
    finally:
        cells.unlink()


if __name__ == "__main__":
    sys.exit(main())
