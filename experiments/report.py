#!/usr/bin/env python3
"""Tables (Markdown) and, if matplotlib is installed, charts from the
summary.csv of one or more benchmark.py runs.

  python3 experiments/report.py experiments/results/hype-12345 [more runs...]

Writes report.md (and PNG charts) into the first directory given, or --output.
Per instance: time of every program and configuration (mean ± sample standard
deviation of the measured runs), speedup over the sequential reference and
gain of the optimized version over the AI version.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load(folders):
    rows = []
    for folder in folders:
        with (folder / "summary.csv").open() as file:
            rows.extend(csv.DictReader(file))
    return rows


def config_key(row):
    return int(row["nodes"]), int(row["ranks"]), row["sockets"]


def config_name(key):
    nodes, ranks, sockets = key
    return f"{nodes}x{ranks}" + ("" if sockets == "block" else f" {sockets}")


def number(text, digits=4):
    return f"{float(text):.{digits}f}" if text not in ("", None) else ""


def tables(rows, programs, baseline, target):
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
        header = ["config"]
        for p in programs:
            header += [f"{p} (s)", f"{p} speedup"]
        header.append(f"gain {target}/{baseline}")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        configs = sorted({config_key(r) for r in group if r["program"] != "sequential"})
        for key in configs:
            cells = [config_name(key)]
            gain = ""
            for p in programs:
                match = [r for r in group if r["program"] == p and config_key(r) == key]
                if match:
                    r = match[0]
                    cells += [f"{number(r['mean_seconds'])} ± {number(r['stdev_seconds'])}", number(r["speedup"], 2)]
                    if p == target:
                        gain = number(r["gain_over_baseline"], 2)
                else:
                    cells += ["", ""]
            cells.append(gain)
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
    parser.add_argument("--target", default="opt")
    args = parser.parse_args()
    output = args.output or args.folders[0]
    output.mkdir(parents=True, exist_ok=True)
    rows = load(args.folders)
    programs = []
    for row in rows:
        if row["program"] != "sequential" and row["program"] not in programs:
            programs.append(row["program"])
    (output / "report.md").write_text(tables(rows, programs, args.baseline, args.target))
    pictures = charts(rows, programs, output)
    print(f"Wrote {output / 'report.md'}" + (f" and {len(pictures)} charts" if pictures else
                                             " (install matplotlib for charts)"))


if __name__ == "__main__":
    main()
