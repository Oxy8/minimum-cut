#!/usr/bin/env python3
"""Tables (Markdown) and, if matplotlib is installed, charts from the
summary.csv of one or more benchmark.py runs.

  python3 experiments/report.py experiments/results/hype-12345 [more runs...]

Several directories are joined into one set of tables, e.g. the two parts
hype-all-1-2-3nodes.slurm and hype-all-4nodes.slurm; speedups for a part
without the sequential program use the sequential time of another part.

Writes report.md (and PNG charts) into the first directory given, or --output.
Per instance: time of every program and configuration (mean ± sample standard
deviation of the measured runs; for MPI + OpenMP programs also ranks x
threads), speedup over the sequential reference when it was measured, the
gain of every other program over the baseline (the AI version), and with
--ratio A/B the gain of A over B (B's time / A's time), e.g. opt3/opt2.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load(folders):
    """Rows of every summary.csv. Runs split over several jobs (say, up to 3
    nodes in one and 4 nodes in another) are joined: their inputs must be the
    same files (inputs.csv), and rows without a speedup get one from the
    sequential time measured in another folder."""
    rows = []
    digests = {}
    for folder in folders:
        with (folder / "summary.csv").open() as file:
            rows.extend(csv.DictReader(file))
        inputs = folder / "inputs.csv"
        if inputs.exists():
            with inputs.open() as file:
                for entry in csv.DictReader(file):
                    seen = digests.setdefault(entry["instance"], (entry["sha256"], folder))
                    if seen[0] != entry["sha256"]:
                        raise SystemExit(f"{entry['instance']} differs between {seen[1]} and {folder}")
    sequential = {r["instance"]: float(r["mean_seconds"]) for r in rows if r["program"] == "sequential"}
    for r in rows:
        if r["program"] != "sequential" and r.get("speedup") in ("", None) and r["instance"] in sequential:
            speedup = sequential[r["instance"]] / float(r["mean_seconds"])
            r["speedup"] = str(speedup)
            r["efficiency"] = str(speedup / int(r["ranks"]))
    return rows


def config_key(row):
    return int(row["nodes"]), int(row["ranks"]), row["sockets"]


def config_name(key):
    nodes, ranks, sockets = key
    return f"{nodes}x{ranks}" + ("" if sockets == "block" else f" {sockets}")


def number(text, digits=4):
    return f"{float(text):.{digits}f}" if text not in ("", None) else ""


def shape_of(row):
    threads = int(row.get("threads") or 1)
    return f" ({row['mpi_ranks']}x{threads})" if threads > 1 else ""


def tables(rows, programs, baseline, ratios):
    by_instance = defaultdict(list)
    for row in rows:
        by_instance[row["instance"]].append(row)
    lines = ["# Results", ""]
    order = sorted(by_instance, key=lambda name: (int(by_instance[name][0]["width"]) * int(by_instance[name][0]["height"]),
                                                  by_instance[name][0]["family"]))
    for name in order:
        group = by_instance[name]
        sequential = [r for r in group if r["program"] == "sequential"]
        lines.append(f"## {name}")
        lines.append("")
        if sequential:
            r = sequential[0]
            lines.append(f"Sequential: {number(r['mean_seconds'])} ± {number(r['stdev_seconds'])} s")
            lines.append("")
        with_speedup = any(r["speedup"] not in ("", None) for r in group if r["program"] != "sequential")
        header = ["config"]
        for p in programs:
            header += [f"{p} (s)"] + ([f"{p} speedup"] if with_speedup else [])
        targets = [p for p in programs if p != baseline]
        header += [f"{t} vs {baseline}" for t in targets] + [f"{a} vs {b}" for a, b in ratios]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        configs = sorted({config_key(r) for r in group if r["program"] != "sequential"})
        for key in configs:
            cells = [config_name(key)]
            means = {}
            for p in programs:
                match = [r for r in group if r["program"] == p and config_key(r) == key]
                if match:
                    r = match[0]
                    means[p] = float(r["mean_seconds"])
                    cells.append(f"{number(r['mean_seconds'])} ± {number(r['stdev_seconds'])}{shape_of(r)}")
                    if with_speedup:
                        cells.append(number(r["speedup"], 2))
                else:
                    cells += [""] * (2 if with_speedup else 1)
            for a, b in [(t, baseline) for t in targets] + list(ratios):
                cells.append(f"{means[b] / means[a]:.2f}x" if a in means and b in means else "")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def charts(rows, programs, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    by_instance = defaultdict(list)
    for row in rows:
        by_instance[row["instance"]].append(row)
    for name, group in by_instance.items():
        figure, axis = plt.subplots(figsize=(6, 4))
        for p in programs:
            points = sorted((int(r["ranks"]), float(r["mean_seconds"]), float(r["stdev_seconds"]), int(r["nodes"]))
                            for r in group if r["program"] == p and r["sockets"] == "block")
            if not points:
                continue
            axis.errorbar([f"{n}x{k}" for k, _, _, n in points], [t for _, t, _, _ in points],
                          yerr=[s for _, _, s, _ in points], marker="o", capsize=3, label=p)
        sequential = [float(r["mean_seconds"]) for r in group if r["program"] == "sequential"]
        if sequential:
            axis.axhline(sequential[0], color="gray", linestyle="--", label="sequential")
        axis.set_yscale("log")
        axis.set_xlabel("nodes x ranks")
        axis.set_ylabel("solve time (s)")
        axis.set_title(name)
        axis.legend()
        figure.tight_layout()
        path = folder / f"{name}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", default="ai")
    parser.add_argument("--ratio", action="append", default=[],
                        help="A/B: also the gain of program A over program B (repeatable)")
    args = parser.parse_args()
    output = args.output or args.folders[0]
    output.mkdir(parents=True, exist_ok=True)
    rows = load(args.folders)
    programs = []
    for row in rows:
        if row["program"] != "sequential" and row["program"] not in programs:
            programs.append(row["program"])
    ratios = []
    for text in args.ratio:
        a, _, b = text.partition("/")
        if a not in programs or b not in programs:
            parser.error(f"--ratio {text}: unknown program")
        ratios.append((a, b))
    (output / "report.md").write_text(tables(rows, programs, args.baseline, ratios))
    pictures = charts(rows, programs, output)
    print(f"Wrote {output / 'report.md'}" + (f" and {len(pictures)} charts" if pictures else
                                             " (install matplotlib for charts)"))


if __name__ == "__main__":
    main()
