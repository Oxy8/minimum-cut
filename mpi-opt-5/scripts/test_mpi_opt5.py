#!/usr/bin/env python3
"""Tests of mpi-opt-5 (mpi-opt-2 with a paced collect, a linger before exit and shared memory inside a node). Every result goes through `harness.py check`."""
import argparse
import random
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "sequential" / "scripts" / "harness.py"
sys.path.insert(0, str(HARNESS.parent))
import harness  # noqa: E402

M = harness.MAX_CAPACITY


def hand_built():
    """Name -> (instance, minimum cut value worked out by hand)."""
    make = harness.Instance
    return {
        "single-cell": (make(1, 1, ((7, 3, 0, 0),)), 3),
        "empty": (make(1, 1, ((0, 0, 0, 0),)), 0),
        "right-edge": (make(2, 1, ((0, 8, 3, 0), (7, 0, 0, 0))), 3),
        "down-edge": (make(1, 2, ((9, 0, 0, 4), (0, 6, 0, 0))), 4),
        "disconnected": (make(2, 1, ((9, 0, 0, 0), (0, 9, 0, 0))), 0),
        "two-paths": (make(2, 2, ((10, 0, 3, 4), (0, 0, 0, 5), (0, 0, 6, 0), (0, 10, 0, 0))), 7),
        "maximum-capacity": (make(3, 3, tuple((M, M, M if x < 2 else 0, M if y < 2 else 0)
                                              for y in range(3) for x in range(3))), 9 * M),
        # The flow has to cross every block, in one direction or the other.
        "long-row": (make(97, 1, ((M, 0, M, 0),) + ((0, 0, M, 0),) * 95 + ((0, M, 0, 0),)), M),
        "reverse-row": (make(97, 1, ((0, M, M, 0),) + ((0, 0, M, 0),) * 95 + ((M, 0, 0, 0),)), M),
        "long-column": (make(1, 97, ((M, 0, 0, M),) + ((0, 0, 0, M),) * 95 + ((0, M, 0, 0),)), M),
        # Most of the source capacity cannot be used and must come back.
        "returned-excess": (make(40, 1, ((1000, 0, 500, 0),) + ((0, 0, 500, 0),) * 37 +
                                 ((0, 0, 1, 0), (0, 1000, 0, 0))), 1),
    }


class Runner:
    def __init__(self, args, folder):
        self.args, self.folder = args, folder
        self.launcher = shlex.split(args.mpiexec) + shlex.split(args.mpiexec_flags)
        self.results = 0

    def launch(self, ranks, arguments):
        command = [*self.launcher, "-n", str(ranks), str(self.args.binary), *map(str, arguments)]
        return subprocess.run(command, capture_output=True, text=True, timeout=self.args.timeout)

    def solve(self, ranks, name, path, expected=None):
        result = self.launch(ranks, [path])
        label = f"{name} on {ranks} ranks"
        if result.returncode:
            raise ValueError(f"{label}: exit {result.returncode}: {result.stderr.strip()}")
        timing = result.stderr.split()
        if len(timing) != 2 or timing[0] != "solve_seconds" or float(timing[1]) < 0:
            raise ValueError(f"{label}: unexpected standard error {result.stderr!r}")
        check = subprocess.run([sys.executable, str(HARNESS), "check", str(path), "-"],
                               input=result.stdout, capture_output=True, text=True)
        if check.returncode:
            raise ValueError(f"{label}: {check.stderr.strip()}")
        value = int(result.stdout.split(maxsplit=2)[1])
        if expected is not None and value != expected:
            raise ValueError(f"{label}: expected value {expected}, got {value}")
        self.results += 1
        return result.stdout

    def write(self, name, instance):
        path = self.folder / f"{name}.grid"
        instance.write(path)
        return path


def reference_value(binary, path):
    result = subprocess.run([str(binary), str(path)], capture_output=True, text=True, timeout=600, check=True)
    return int(result.stdout.split(maxsplit=2)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "sequential" / "build" / "grid_cut")
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--mpiexec-flags", default="", help="e.g. --oversubscribe for Open MPI")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4, 6, 7, 12])
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if not args.reference.exists():
        parser.error(f"build the sequential reference first: {args.reference}")

    rng = random.Random(20261213)
    with tempfile.TemporaryDirectory(prefix="grid-cut-mpi-") as temp:
        runner = Runner(args, Path(temp))

        for name, (instance, expected) in hand_built().items():
            path = runner.write(name, instance)
            for ranks in args.ranks:
                output = runner.solve(ranks, name, path, expected)
                if name == "single-cell" and output != "value 3\n1 3 3 0 0\n":
                    raise ValueError("single-cell example differs from the specified record")
        print(f"hand-built grids: {len(hand_built())} on ranks {args.ranks}", flush=True)

        # More ranks than cells.
        for width, height in ((1, 1), (2, 1), (1, 3), (2, 2), (3, 3)):
            instance = harness.Instance(width, height, harness.random_cells(rng, width, height))
            path = runner.write(f"tiny-{width}x{height}", instance)
            for ranks in (width * height + 1, 16):
                runner.solve(ranks, path.stem, path, harness.exhaustive_value(instance))
        print("more ranks than cells: 1x1 to 3x3 on up to 16 ranks", flush=True)

        for sample in range(60):
            width, height = rng.randint(1, 4), rng.randint(1, 3)
            instance = harness.Instance(width, height, harness.random_cells(rng, width, height))
            path = runner.write(f"small-{sample}", instance)
            runner.solve(rng.choice(args.ranks), path.stem, path, harness.exhaustive_value(instance))
        print("randomized small grids against exhaustive search: 60", flush=True)

        for sample in range(60):
            width, height = rng.randint(1, 70), rng.randint(1, 70)
            instance = harness.Instance(width, height, harness.random_cells(rng, width, height))
            path = runner.write(f"random-{sample}", instance)
            runner.solve(rng.choice(args.ranks), path.stem, path, reference_value(args.reference, path))
        print("randomized grids against the reference: 60", flush=True)

        # Large enough for blocks to exceed the search-tree work budget.
        for family in harness.FAMILIES:
            for width, height in ((1, 37), (37, 1), (50, 3), (160, 160), (500, 40)):
                path = runner.write(f"{family}-{width}x{height}",
                                    harness.generate_instance(width, height, family, 5))
                expected = reference_value(args.reference, path)
                for ranks in args.ranks:
                    runner.solve(ranks, path.stem, path, expected)
        print(f"generated grids of every family on ranks {args.ranks}", flush=True)

        committed = sorted(harness.INSTANCES.glob("*.grid"))
        for path in committed:
            expected = reference_value(args.reference, path)
            for ranks in args.ranks:
                runner.solve(ranks, path.stem, path, expected)
        print(f"committed instances: {len(committed)} on ranks {args.ranks}", flush=True)

        invalid = {
            "empty-file": "", "zero-width": "0 1\n", "too-many-cells": "1001 1000\n",
            "overflowing-dimension": "99999999999999999999 1\n", "short-record": "1 1\n1 0 0\n",
            "negative-capacity": "1 1\n-1 0 0 0\n", "large-capacity": "1 1\n1000000001 0 0 0\n",
            "right-edge-outside": "1 1\n0 0 1 0\n", "down-edge-outside": "2 1\n0 0 0 1\n0 0 0 0\n",
            "non-integer": "1 1\n0 x 0 0\n", "trailing-data": "1 1\n0 0 0 0\n7\n",
        }
        cases = [(name, [runner.folder / f"{name}.grid"]) for name in invalid]
        for name, text in invalid.items():
            (runner.folder / f"{name}.grid").write_text(text, encoding="utf-8")
        cases += [("missing-file", [runner.folder / "absent.grid"]), ("no-arguments", []),
                  ("two-arguments", [runner.folder / "empty-file.grid"] * 2)]
        for name, arguments in cases:
            for ranks in (1, 4):
                result = runner.launch(ranks, arguments)
                if result.returncode == 0 or result.stdout or not result.stderr.startswith("error:"):
                    raise ValueError(f"{name} on {ranks} ranks was not rejected cleanly: {result}")
        print(f"invalid invocations: {len(cases)} on ranks [1, 4]")
        print(f"Passed. {runner.results} results verified with 'harness.py check'.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"test_mpi: {error}")
