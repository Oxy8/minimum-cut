#!/usr/bin/env python3
"""Report of a repeat.py folder (experiments/hype-explain.slurm), as markdown
on standard output:

  1. per variant and input: runs, timeouts (hangs), runs whose collect stage
     took longer than --delay seconds ("delayed"; for runs without the stage
     times, GRID_CUT_STATS unset: runs whose solve time exceeds the fastest
     run of the same variant and input by more than --delay), median times,
     and how much each TCP counter rose per run, summed over the nodes;
  2. the same counters in delayed against undelayed runs, and in runs that
     timed out against the others, for every variant that has both: a counter
     that rises only in the delayed (or hung) runs points at the mechanism;
  3. with WHERE_TIMES (libwhere.so): per variant and input, the time a rank
     spends in each kind of MPI call, as the mean over ranks and the slowest
     rank, averaged over the runs, and the time outside MPI.

Usage: summarize.py FOLDER [--delay SECONDS] > FOLDER/report.md
"""
import argparse
import csv
import gzip
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repeat import parse_where_times  # noqa: E402

# The counters shown, in order, with a short heading. NIC counters are summed
# over the cards ("*.rx_dropped").
COUNTERS = [
    ("TcpExt.TCPTimeouts", "RTO fired"),
    ("Tcp.RetransSegs", "retransmitted"),
    ("TcpExt.TCPSynRetrans", "SYN resent"),
    ("TcpExt.TCPLossProbes", "loss probes"),
    ("TcpExt.TCPFastRetrans", "fast retrans"),
    ("TcpExt.ListenDrops", "listen drops"),
    ("TcpExt.TCPAbortOnClose", "reset on close"),
    ("TcpExt.TCPAbortOnData", "reset on data"),
    ("Tcp.OutRsts", "resets sent"),
    ("Tcp.EstabResets", "resets received"),
    ("Tcp.ActiveOpens", "connects"),
    ("*.rx_dropped", "NIC rx dropped"),
    ("*.rx_missed_errors", "NIC rx missed"),
]


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def counter(row, name):
    if name.startswith("*."):
        suffix = name[1:]
        values = [number(v) for k, v in row.items() if k.endswith(suffix) and not k.startswith("Tcp")]
        values = [v for v in values if v is not None]
        return sum(values) if values else None
    return number(row.get(name))


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(q * len(values)))]


def fmt(value, digits=3):
    if value is None:
        return "-"
    if abs(value) >= 100 or value == int(value):
        return f"{value:.0f}" if abs(value) >= 100 else f"{value:g}"
    return f"{value:.{digits}g}"


def present(rows):
    """The counters of COUNTERS that this folder recorded."""
    return [(name, title) for name, title in COUNTERS if any(counter(r, name) is not None for r in rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--delay", type=float, default=0.1, help="a collect stage longer than this is delayed")
    args = parser.parse_args()
    with (args.folder / "runs.csv").open() as file:
        rows = list(csv.DictReader(file))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["variant"], row["input"])].append(row)
    counters = present(rows)
    fastest = {}
    for key, group in groups.items():
        times = [number(r.get("solve_seconds")) for r in group if r["status"] == "ok"]
        times = [t for t in times if t is not None]
        fastest[key] = min(times) if times else None

    def delayed(row):
        collect = number(row.get("collect_max"))
        if collect is not None:
            return collect > args.delay
        solve, best = number(row.get("solve_seconds")), fastest[(row["variant"], row["input"])]
        return solve is not None and best is not None and solve > best + args.delay

    print(f"# {args.folder.name}\n")
    rto = {r.get("rto_min_ms") for r in rows if r.get("rto_min_ms")}
    if rto:
        print(f"Linux minimum retransmission timeout on the nodes: {', '.join(sorted(rto))} ms.\n")
    print(f"Delayed: collect stage over {args.delay:g} s (without stage times: solve time over the fastest "
          f"run's + {args.delay:g} s). Counters: mean rise per run, summed over the nodes.\n")
    print("## Per variant\n")
    head = ["variant", "input", "config", "runs", "timeouts", "failed", "delayed", "solve median (s)",
            "collect median (s)", "collect p90 (s)", "longest send p90 (s)"] + [t for _, t in counters]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for (variant, input_name), group in groups.items():
        ok = [r for r in group if r["status"] == "ok"]
        timeouts = sum(r["status"] == "timeout" for r in group)
        failed = len(group) - len(ok) - timeouts
        rejected = sum(r.get("certificate") == "rejected" for r in group)
        cells = [variant, input_name, group[0]["config"], str(len(group)), str(timeouts),
                 str(failed) + (f" ({rejected} wrong)" if rejected else ""),
                 str(sum(delayed(r) for r in ok)),
                 fmt(median(number(r.get("solve_seconds")) for r in ok)),
                 fmt(median(number(r.get("collect_max")) for r in ok)),
                 fmt(quantile([number(r.get("collect_max")) for r in ok], 0.9)),
                 fmt(quantile([number(r.get("longest_send")) for r in ok], 0.9))]
        cells += [fmt(mean(counter(r, name) for r in group), 2) for name, _ in counters]
        print("| " + " | ".join(cells) + " |")

    print("\n## Delayed against undelayed runs, hung against the others\n")
    print("Mean rise per run of each counter in the two sets of runs (same variant and input).\n")
    head = ["variant", "input", "set", "runs"] + [t for _, t in counters]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    shown = False
    for (variant, input_name), group in groups.items():
        ok = [r for r in group if r["status"] == "ok"]
        splits = []
        late = [r for r in ok if delayed(r)]
        if late and len(late) < len(ok):
            splits += [("delayed", late), ("not delayed", [r for r in ok if not delayed(r)])]
        hung = [r for r in group if r["status"] == "timeout"]
        if hung and ok:
            splits += [("timed out", hung), ("finished", ok)]
        for name, subset in splits:
            shown = True
            cells = [variant, input_name, name, str(len(subset))]
            cells += [fmt(mean(counter(r, c) for r in subset), 2) for c, _ in counters]
            print("| " + " | ".join(cells) + " |")
    if not shown:
        print("| (no variant has both kinds of runs) |" + " |" * (len(head) - 1))

    # Time per MPI call kind, from the WHERE_TIMES lines kept in stderr/.
    # (variant, input) -> kind -> per run: (mean total, max total, mean longest, max longest) over ranks
    per_group = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["status"] != "ok" or not row.get("where_ranks"):
            continue
        path = args.folder / "stderr" / f"{row['variant']}-{row['input']}-{row['run']}.txt.gz"
        if not path.exists():
            continue
        with gzip.open(path, "rt") as file:
            ranks = parse_where_times(file.read())
        if not ranks:
            continue
        kinds = sorted({k for *_, ks in ranks for k in ks})
        table = per_group[(row["variant"], row["input"])]
        for label, values in [("whole run", [r[2] for r in ranks]), ("outside MPI", [r[3] for r in ranks])]:
            table[label].append((statistics.fmean(values), max(values), None, None))
        for kind in kinds:
            values = [ks.get(kind, (0, 0.0, 0.0))[1] for *_, ks in ranks]
            longest = [ks.get(kind, (0, 0.0, 0.0))[2] for *_, ks in ranks]
            table[kind].append((statistics.fmean(values), max(values), statistics.fmean(longest), max(longest)))
    if per_group:
        print("\n## Time in MPI calls (WHERE_TIMES)\n")
        print("Seconds per rank from MPI_Init to MPI_Finalize, in all calls of a kind and in the longest "
              "single call: the mean over ranks and the largest, averaged over the runs. Kinds under 1 ms "
              "on every rank are left out.\n")
        for (variant, input_name), table in per_group.items():
            print(f"### {variant}, {input_name}\n")
            print("| what | total, mean over ranks | total, largest | longest call, mean | longest call, largest |")
            print("|---|---|---|---|---|")
            for kind, values in table.items():
                if max(v[1] for v in values) < 0.001 and kind not in ("whole run", "outside MPI"):
                    continue
                cells = [fmt(statistics.fmean(v[i] for v in values)) if values[0][i] is not None else ""
                         for i in range(4)]
                print(f"| {kind} | " + " | ".join(cells) + " |")
            print()


if __name__ == "__main__":
    main()
