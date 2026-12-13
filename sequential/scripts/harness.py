#!/usr/bin/env python3
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]
INSTANCES = ROOT / "instances"
MAX_CELLS = 1_000_000
MAX_CAPACITY = 1_000_000_000
TERMINAL = 1000
FAMILIES = ("segment", "noise", "transit", "bottleneck")
COMMITTED_SIZES = ((8, 6), (24, 24), (64, 48), (128, 96))
COMMITTED_SEEDS = (17, 73)


@dataclass(frozen=True)
class Instance:
    width: int
    height: int
    cells: tuple

    def text(self):
        return f"{self.width} {self.height}\n" + "".join(f"{a} {b} {r} {d}\n" for a, b, r, d in self.cells)

    def write(self, path):
        path.write_text(self.text(), encoding="utf-8")


def read_instance(path):
    values = list(map(int, Path(path).read_text(encoding="utf-8").split()))
    width, height = values[:2]
    if min(width, height) < 1 or len(values) != 2 + 4 * width * height:
        raise ValueError(f"{path}: invalid grid")
    return Instance(width, height, tuple(tuple(values[i:i + 4]) for i in range(2, len(values), 4)))


def contrast(a, b):
    return 1 + 100 * 900 // (900 + (a - b) ** 2)


def segment_cells(width, height, rng):
    n, side = width * height, min(width, height)
    low, high = max(1, side // 40), max(1, side // 10)
    inside = bytearray(n)
    for _ in range(max(1, n // (6 * ((low + high) // 2) ** 2))):
        a, b = rng.randint(low, high), rng.randint(low, high)
        cx, cy = rng.randrange(width), rng.randrange(height)
        for y in range(max(0, cy - b), min(height, cy + b + 1)):
            for x in range(max(0, cx - a), min(width, cx + a + 1)):
                if (x - cx) ** 2 * b * b + (y - cy) ** 2 * a * a <= a * a * b * b:
                    inside[y * width + x] = 1
    image = [min(255, max(0, (180 if inside[u] else 70) + sum(rng.randint(-45, 45) for _ in range(4))))
             for u in range(n)]
    cells = []
    for u, level in enumerate(image):
        x, y = u % width, u // width
        background, foreground = (level - 70) ** 2 // 128, (level - 180) ** 2 // 128
        common = min(background, foreground)
        right = contrast(level, image[u + 1]) if x + 1 < width else 0
        down = contrast(level, image[u + width]) if y + 1 < height else 0
        cells.append((background - common, foreground - common, right, down))
    return cells


def grid_cells(width, height, family, rng):
    gaps = set(rng.sample(range(height), max(1, height // 32))) if family == "bottleneck" else set()
    wall = width // 2 - 1
    cells = []
    for y in range(height):
        for x in range(width):
            right, down = rng.randint(1, 30), rng.randint(1, 30)
            if family == "noise":
                source, sink = rng.randint(0, 20), rng.randint(0, 20)
            else:
                source = TERMINAL if x == 0 else 0
                sink = TERMINAL if x == width - 1 else 0
                if family == "bottleneck" and x == wall and y not in gaps:
                    right = 0
            cells.append((source, sink, right if x + 1 < width else 0, down if y + 1 < height else 0))
    return cells


def generate_instance(width, height, family, seed):
    if width < 1 or height < 1 or width * height > MAX_CELLS:
        raise ValueError("invalid grid dimensions")
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family}")
    rng = random.Random(seed)
    cells = segment_cells(width, height, rng) if family == "segment" else grid_cells(width, height, family, rng)
    return Instance(width, height, tuple(cells))


def committed_instances():
    for width, height in COMMITTED_SIZES:
        for family in FAMILIES:
            for seed in COMMITTED_SEEDS:
                yield f"{family}-{width}x{height}-s{seed}", (width, height, family, seed)


def verify(instance, output):
    width, height, cells = instance.width, instance.height, instance.cells
    lines = output.splitlines()
    if len(lines) != 1 + len(cells):
        raise ValueError("output has the wrong number of lines")
    header = lines[0].split()
    if len(header) != 2 or header[0] != "value":
        raise ValueError("first output line is not a value line")
    value = int(header[1])
    rows = [tuple(map(int, line.split())) for line in lines[1:]]
    if any(len(row) != 5 for row in rows):
        raise ValueError("a cell line does not contain five integers")
    balance = [0] * len(cells)
    cut = supplied = delivered = 0
    for u, (row, (a, b, right, down)) in enumerate(zip(rows, cells)):
        side, fs, ft, fr, fd = row
        if side not in (0, 1) or not 0 <= fs <= a or not 0 <= ft <= b:
            raise ValueError(f"cell {u}: invalid side or terminal flow")
        supplied += fs
        delivered += ft
        balance[u] += fs - ft
        cut += b if side else a
        x, y = u % width, u // width
        for v, exists, capacity, flow in ((u + 1, x + 1 < width, right, fr), (u + width, y + 1 < height, down, fd)):
            if abs(flow) > capacity or (not exists and flow):
                raise ValueError(f"cell {u}: invalid grid flow")
            if exists:
                balance[u] -= flow
                balance[v] += flow
                if rows[v][0] != side:
                    cut += capacity
    if any(balance):
        raise ValueError("flow is not conserved")
    if not value == supplied == delivered == cut:
        raise ValueError(f"value {value}, source flow {supplied}, sink flow {delivered} and cut {cut} differ")
    return value


def exhaustive_value(instance):
    width, cells = instance.width, instance.cells
    edges = [(u, u + 1, cell[2]) for u, cell in enumerate(cells) if cell[2]]
    edges += [(u, u + width, cell[3]) for u, cell in enumerate(cells) if cell[3]]
    best = None
    for labels in itertools.product((0, 1), repeat=len(cells)):
        cost = sum(cell[1] if side else cell[0] for side, cell in zip(labels, cells))
        cost += sum(capacity for u, v, capacity in edges if labels[u] != labels[v])
        best = cost if best is None else min(best, cost)
    return best


def run_solver(binary, path, timeout):
    start = time.perf_counter()
    result = subprocess.run([str(binary), str(path)], capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - start
    if result.returncode:
        raise ValueError(f"{path.name}: solver exited {result.returncode}: {result.stderr.strip()}")
    timing = result.stderr.split()
    if len(timing) != 2 or timing[0] != "solve_seconds":
        raise ValueError(f"{path.name}: unexpected solver timing: {result.stderr!r}")
    elapsed = float(timing[1])
    if not math.isfinite(elapsed) or elapsed < 0 or elapsed > wall:
        raise ValueError(f"{path.name}: invalid elapsed time {elapsed}")
    return result.stdout, elapsed, wall


def check_case(binary, folder, name, instance, expected=None):
    path = folder / f"{name}.grid"
    instance.write(path)
    output, _, _ = run_solver(binary, path, 120)
    value = verify(instance, output)
    if len(instance.cells) <= 12:
        oracle = exhaustive_value(instance)
        if expected is not None and oracle != expected:
            raise ValueError(f"{name}: fixture value {expected} disagrees with exhaustive value {oracle}")
        expected = oracle
    if expected is not None and value != expected:
        raise ValueError(f"{name}: expected value {expected}, got {value}")
    return output


def random_cells(rng, width, height):
    scale = rng.choice((1, 5, 30, 1000, MAX_CAPACITY))
    sparsity = rng.choice((0.0, 0.3, 0.7))

    def draw():
        return 0 if rng.random() < sparsity else rng.randint(0, scale)

    return tuple((draw(), draw(), draw() if x + 1 < width else 0, draw() if y + 1 < height else 0)
                 for y in range(height) for x in range(width))


def tampered_outputs(output, width):
    lines = output.splitlines()
    rows = [list(map(int, line.split())) for line in lines[1:]]
    value = int(lines[0].split()[1])

    def text(header, body):
        return "\n".join([f"value {header}"] + [" ".join(map(str, row)) for row in body]) + "\n"

    def changed(u, k, delta):
        body = [row[:] for row in rows]
        body[u][k] += delta
        return text(value, body)

    yield "inflated value", text(value + 1, rows)
    yield "flipped side", changed(0, 0, 1 - 2 * rows[0][0])
    yield "excess source flow", changed(0, 1, 1)
    yield "unbalanced edge flow", changed(0, 3, 1)
    yield "flow through absent edge", changed(width - 1, 3, 1)
    yield "missing cell", text(value, rows[:-1])


def test(args):
    m = MAX_CAPACITY
    fixed = {
        "single-cell": (Instance(1, 1, ((7, 3, 0, 0),)), 3),
        "empty": (Instance(1, 1, ((0, 0, 0, 0),)), 0),
        "right-edge": (Instance(2, 1, ((0, 8, 3, 0), (7, 0, 0, 0))), 3),
        "down-edge": (Instance(1, 2, ((9, 0, 0, 4), (0, 6, 0, 0))), 4),
        "disconnected": (Instance(2, 1, ((9, 0, 0, 0), (0, 9, 0, 0))), 0),
        "two-paths": (Instance(2, 2, ((10, 0, 3, 4), (0, 0, 0, 5), (0, 0, 6, 0), (0, 10, 0, 0))), 7),
        "terminal-totals": (Instance(3, 1, ((m, m, 0, 0),) * 3), 3 * m),
        "maximum-capacity": (Instance(3, 3, tuple((m, m, m if x < 2 else 0, m if y < 2 else 0)
                                                  for y in range(3) for x in range(3))), 9 * m),
        "long-row": (Instance(1000, 1, ((m, 0, m, 0),) + ((0, 0, m, 0),) * 998 + ((0, m, 0, 0),)), m),
        "long-column": (Instance(1, 1000, ((m, 0, 0, m),) + ((0, 0, 0, m),) * 998 + ((0, m, 0, 0),)), m),
        "wide-totals": (Instance(1000, 1, ((m, m, m, 0),) * 999 + ((m, m, 0, 0),)), 1000 * m),
    }
    invalid = {
        "empty-file": "",
        "zero-width": "0 1\n",
        "zero-height": "1 0\n",
        "negative-width": "-1 1\n",
        "too-many-cells": "1001 1000\n",
        "overflowing-dimension": "99999999999999999999 1\n",
        "missing-record": "1 1\n",
        "short-record": "1 1\n1 0 0\n",
        "negative-capacity": "1 1\n-1 0 0 0\n",
        "large-capacity": "1 1\n1000000001 0 0 0\n",
        "right-edge-outside": "1 1\n0 0 1 0\n",
        "down-edge-outside": "2 1\n0 0 0 1\n0 0 0 0\n",
        "last-row-down-edge": "1 2\n0 0 0 0\n0 0 0 3\n",
        "non-integer": "1 1\n0 x 0 0\n",
        "decimal-point": "1 1\n1.5 0 0 0\n",
        "trailing-data": "1 1\n0 0 0 0\n7\n",
    }
    with tempfile.TemporaryDirectory(prefix="grid-cut-tests-") as temp:
        folder = Path(temp)
        for name, (instance, expected) in fixed.items():
            check_case(args.binary, folder, name, instance, expected)
        if check_case(args.binary, folder, "spec-example", fixed["single-cell"][0]) != "value 3\n1 3 3 0 0\n":
            raise ValueError("single-cell example differs from the specified record")

        rejected = 0
        two_paths = fixed["two-paths"][0]
        output = check_case(args.binary, folder, "two-paths", two_paths)
        for label, text in tampered_outputs(output, two_paths.width):
            try:
                verify(two_paths, text)
            except ValueError:
                rejected += 1
            else:
                raise ValueError(f"certificate checker accepted output with {label}")

        rng = random.Random(20261213)
        exhaustive = 300
        for sample in range(exhaustive):
            width, height = rng.randint(1, 4), rng.randint(1, 3)
            check_case(args.binary, folder, f"random-{sample}", Instance(width, height, random_cells(rng, width, height)))
        certified = 0
        for sample in range(60):
            width, height = rng.randint(1, 60), rng.randint(1, 60)
            check_case(args.binary, folder, f"certified-{sample}", Instance(width, height, random_cells(rng, width, height)))
            certified += 1
        for family in FAMILIES:
            for width, height in ((1, 1), (1, 37), (37, 1), (2, 2), (3, 50), (50, 3)):
                check_case(args.binary, folder, f"{family}-{width}x{height}",
                           generate_instance(width, height, family, 5))
                certified += 1

        for name, contents in invalid.items():
            path = folder / f"{name}.grid"
            path.write_text(contents, encoding="utf-8")
            invalid_run(args.binary, [path], name)
        invalid_run(args.binary, [folder / "absent.grid"], "missing-file")
        invalid_run(args.binary, [], "no-arguments")
        invalid_run(args.binary, [folder / "empty-file.grid"] * 2, "two-arguments")

    expected = dict(committed_instances())
    present = {path.stem for path in INSTANCES.glob("*.grid")}
    if present != set(expected):
        raise ValueError(f"instances directory differs from the generator: run '{Path(sys.argv[0]).name} instances'")
    for name, parameters in expected.items():
        path = INSTANCES / f"{name}.grid"
        instance = generate_instance(*parameters)
        if path.read_text(encoding="utf-8") != instance.text():
            raise ValueError(f"{path.name} differs from the generator output")
        output, _, _ = run_solver(args.binary, path, 120)
        verify(instance, output)
    print(f"Passed {len(fixed)} fixed cases, {exhaustive} randomized exhaustive comparisons, "
          f"{certified} certified generated grids, {len(invalid) + 3} invalid invocations, "
          f"{rejected} rejected certificates and {len(expected)} committed instances.")


def invalid_run(binary, arguments, name):
    result = subprocess.run([str(binary), *map(str, arguments)], capture_output=True, text=True, timeout=30)
    if result.returncode == 0 or result.stdout or not result.stderr.startswith("error:"):
        raise ValueError(f"{name}: input was not rejected cleanly: {result}")


def instances(args):
    INSTANCES.mkdir(exist_ok=True)
    expected = dict(committed_instances())
    for path in INSTANCES.glob("*.grid"):
        if path.stem not in expected:
            path.unlink()
    for name, parameters in expected.items():
        generate_instance(*parameters).write(INSTANCES / f"{name}.grid")
    print(f"Wrote {len(expected)} instances to {INSTANCES}")


def generate(args):
    generate_instance(args.width, args.height, args.family, args.seed).write(args.output)


def check(args):
    instance = read_instance(args.instance)
    output = sys.stdin.read() if str(args.result) == "-" else args.result.read_text(encoding="utf-8")
    print(f"valid certificate with value {verify(instance, output)}")


def file_sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_metadata(args):
    fields = ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_JOB_NUM_NODES",
              "SLURM_NTASKS", "SLURM_CPUS_PER_TASK", "SLURM_CPU_BIND")
    metadata = {
        "utc_start": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "binary": str(args.binary),
        "binary_sha256": file_sha256(args.binary),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm": {name: os.environ[name] for name in fields if name in os.environ},
        "sizes": [f"{w}x{h}" for w, h in args.sizes],
        "families": args.families,
        "seeds": args.seeds,
        "repetitions": args.repeats,
        "warmups": args.warmups,
        "timeout_seconds": args.timeout,
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if shutil.which("lscpu"):
        cpu = subprocess.run(["lscpu"], capture_output=True, text=True)
        if cpu.returncode == 0:
            (args.output / "lscpu.txt").write_text(cpu.stdout, encoding="utf-8")
    if args.build_info is not None:
        shutil.copyfile(args.build_info, args.output / "compiler.txt")


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=False)
    write_metadata(args)
    fields = ("instance", "family", "width", "height", "seed", "input_sha256")
    with ((args.output / "runs.csv").open("w", newline="", encoding="utf-8") as runs,
          (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as summaries,
          tempfile.TemporaryDirectory(prefix="grid-cut-inputs-") as temp):
        raw = csv.writer(runs)
        summary = csv.writer(summaries)
        raw.writerow((*fields, "phase", "repetition", "solve_seconds", "wall_seconds", "value"))
        summary.writerow((*fields, "repetitions", "mean_solve_seconds", "sample_sd_solve_seconds", "value"))
        for width, height in args.sizes:
            for seed in args.seeds:
                for family in args.families:
                    name = f"{family}-{width}x{height}-s{seed}"
                    instance = generate_instance(width, height, family, seed)
                    path = Path(temp) / f"{name}.grid"
                    instance.write(path)
                    info = (name, family, width, height, seed, file_sha256(path))
                    value = None
                    samples = []
                    for iteration in range(1 - args.warmups, args.repeats + 1):
                        output, elapsed, wall = run_solver(args.binary, path, args.timeout)
                        current = verify(instance, output)
                        if value is None:
                            value = current
                        elif current != value:
                            raise ValueError(f"{name}: value changed between runs")
                        phase = "measured" if iteration > 0 else "warmup"
                        raw.writerow((*info, phase, iteration, elapsed, wall, current))
                        runs.flush()
                        if iteration > 0:
                            samples.append(elapsed)
                    path.unlink()
                    mean = statistics.mean(samples)
                    deviation = statistics.stdev(samples)
                    summary.writerow((*info, len(samples), mean, deviation, value))
                    summaries.flush()
                    print(f"{name}: {len(samples)} runs, value {value}, {mean:.6f} ± {deviation:.6f} s", flush=True)
    print(f"Validated results saved to {args.output}")


def grid_size(text):
    try:
        width, height = map(int, text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}")
    if width < 1 or height < 1 or width * height > MAX_CELLS:
        raise argparse.ArgumentTypeError(f"{text} is not a valid grid size")
    return width, height


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    tests = commands.add_parser("test", help="check fixed, randomized, generated and invalid inputs")
    bench = commands.add_parser("benchmark", help="generate inputs, verify certificates and measure solve time")
    for command in (tests, bench):
        command.add_argument("--binary", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True, help="new directory for result artifacts")
    bench.add_argument("--build-info", type=Path, help="optional file containing compiler details")
    bench.add_argument("--sizes", type=grid_size, nargs="+", default=[(128, 96), (256, 256), (512, 512)])
    bench.add_argument("--families", choices=FAMILIES, nargs="+", default=list(FAMILIES))
    bench.add_argument("--seeds", type=int, nargs="+", default=[17])
    bench.add_argument("--repeats", type=int, default=5)
    bench.add_argument("--warmups", type=int, default=1)
    bench.add_argument("--timeout", type=float, default=3600, help="per invocation, in seconds")
    commands.add_parser("instances", help="regenerate the committed instances")
    single = commands.add_parser("generate", help="write one generated instance")
    single.add_argument("--width", type=int, required=True)
    single.add_argument("--height", type=int, required=True)
    single.add_argument("--family", choices=FAMILIES, required=True)
    single.add_argument("--seed", type=int, required=True)
    single.add_argument("--output", type=Path, required=True)
    certificate = commands.add_parser("check", help="verify a result certificate for an input")
    certificate.add_argument("instance", type=Path)
    certificate.add_argument("result", type=Path, help="result file, or - for standard input")
    args = parser.parse_args()
    if args.command in ("test", "benchmark"):
        args.binary = args.binary.resolve()
    if args.command == "benchmark":
        if args.repeats < 5 or args.warmups < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("benchmark needs at least 5 repeats, nonnegative warmups and a positive timeout")
        if any(len(values) != len(set(values)) for values in (args.sizes, args.families, args.seeds)):
            parser.error("sizes, families and seeds must each contain distinct values")
    try:
        handlers = {"test": test, "benchmark": benchmark, "instances": instances, "generate": generate, "check": check}
        handlers[args.command](args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"harness: {error}\n")


if __name__ == "__main__":
    main()
