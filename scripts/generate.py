import argparse
from pathlib import Path
from random import Random


def generate(width, height, family, seed):
    rng = Random(seed)
    cells = []
    for y in range(height):
        for x in range(width):
            right, down = rng.randint(1, 30), rng.randint(1, 30)
            if family == "bridge":
                source = 40 if x == 0 else 0
                sink = 40 if x == width - 1 else 0
                if x == width // 2 - 1:
                    right = 7 if y == height // 2 else 0
            elif family == "patches":
                foreground = ((x // 5 + y // 7) % 2 == 0)
                strength = rng.randint(1, 12)
                source, sink = (strength, 0) if foreground else (0, strength)
            elif family == "noise":
                source, sink = rng.randint(0, 20), rng.randint(0, 20)
            else:
                raise ValueError(family)
            cells.append((source, sink, right if x + 1 < width else 0, down if y + 1 < height else 0))
    return cells


def encode(width, height, cells):
    return f"{width} {height}\n" + "".join(" ".join(map(str, cell)) + "\n" for cell in cells)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--family", choices=("bridge", "patches", "noise"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(value is not None for value in vars(args).values()):
        if any(value is None for value in vars(args).values()):
            parser.error("provide width, height, family, seed and output together")
        if min(args.width, args.height) < 1 or args.width * args.height > 1000000:
            parser.error("invalid grid dimensions")
        cells = generate(args.width, args.height, args.family, args.seed)
        args.output.write_text(encode(args.width, args.height, cells))
        return
    directory = Path(__file__).resolve().parents[1] / "instances"
    for width, height in ((8, 6), (24, 24), (64, 48), (128, 96)):
        for family in ("bridge", "patches", "noise"):
            for seed in (17, 73):
                name = f"{family}-{width}x{height}-s{seed}.grid"
                (directory / name).write_text(encode(width, height, generate(width, height, family, seed)))


if __name__ == "__main__":
    main()
