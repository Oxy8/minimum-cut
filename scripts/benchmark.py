import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
from tempfile import mkdtemp

from scripts.verify import read_grid, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=Path("build/grid_cut"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("instances", nargs="*", type=Path)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two repetitions required")
    binary = args.binary.resolve()
    paths = args.instances or sorted((Path(__file__).resolve().parents[1] / "instances").glob("*.grid"))
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-"), dir=args.output))
    print(folder, flush=True)
    metadata = dict(platform=platform.platform(), hostname=platform.node(), binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                    job=os.getenv("SLURM_JOB_ID"), repeats=args.repeats)
    (folder / "environment.json").write_text(json.dumps(metadata, indent=2))
    with (folder / "times.csv").open("w", newline="") as raw, (folder / "summary.csv").open("w", newline="") as summary:
        times, summaries = csv.writer(raw), csv.writer(summary)
        times.writerow(("instance", "sha256", "phase", "index", "seconds", "value"))
        summaries.writerow(("instance", "sha256", "width", "height", "samples", "mean_s", "sample_sd_s", "value"))
        for path in paths:
            w, h, cells = read_grid(path)
            digest = sha256(path.read_bytes()).hexdigest()
            samples = []
            for i in range(args.repeats + 1):
                run = subprocess.run([binary, path], capture_output=True, text=True, check=True)
                value = verify(w, h, cells, run.stdout)
                label, text = run.stderr.split()
                seconds = float(text)
                if label != "solve_seconds" or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("invalid timer")
                times.writerow((path.name, digest, "measured" if i else "warmup", i, seconds, value))
                raw.flush()
                if i:
                    samples.append(seconds)
            summaries.writerow((path.name, digest, w, h, len(samples), statistics.mean(samples),
                                statistics.stdev(samples), value))
            summary.flush()


if __name__ == "__main__":
    main()
