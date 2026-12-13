import itertools
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from scripts.generate import encode
from scripts.verify import read_grid, verify


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build/grid_cut"


def enumerate_cuts(w, cells):
    best = None
    for bits in itertools.product((0, 1), repeat=len(cells)):
        cost = 0
        for u, (a, b, right, down) in enumerate(cells):
            cost += b if bits[u] else a
            if right and bits[u] != bits[u + 1]:
                cost += right
            if down and bits[u] != bits[u + w]:
                cost += down
        best = cost if best is None else min(best, cost)
    return best


class ReferenceTests(unittest.TestCase):
    def check(self, w, h, cells, expected):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.grid"
            path.write_text(encode(w, h, cells))
            run = subprocess.run([BINARY, path], text=True, capture_output=True, check=True, timeout=10)
            self.assertEqual(verify(w, h, cells, run.stdout), expected)

    def test_fixed(self):
        self.check(1, 1, [(0, 0, 0, 0)], 0)
        self.check(2, 1, [(0, 8, 3, 0), (7, 0, 0, 0)], 3)
        self.check(1, 2, [(9, 0, 0, 4), (0, 6, 0, 0)], 4)
        self.check(2, 1, [(9, 0, 0, 0), (0, 9, 0, 0)], 0)
        self.check(3, 1, [(10**9, 10**9, 0, 0)] * 3, 3 * 10**9)

    def test_exhaustive(self):
        rng = random.Random(982)
        for i in range(100):
            w, h = rng.randint(1, 4), rng.randint(1, 3)
            cells = [(rng.randrange(6), rng.randrange(6), rng.randrange(6) if u % w < w-1 else 0,
                      rng.randrange(6) if u // w < h-1 else 0) for u in range(w*h)]
            with self.subTest(i=i):
                self.check(w, h, cells, enumerate_cuts(w, cells))

    def test_instances(self):
        files = sorted((ROOT / "instances").glob("*.grid"))
        self.assertEqual(len(files), 24)
        for path in files:
            with self.subTest(instance=path.name):
                run = subprocess.run([BINARY, path], text=True, capture_output=True, check=True, timeout=120)
                verify(*read_grid(path), run.stdout)

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.grid"
            for data in ("0 1", "1 1 1 0 0", "1 1 -1 0 0 0", "1 1 0 0 1 0",
                         "2 1 0 0 0 1 0 0 0 0", "1 1 1000000001 0 0 0", "1 1 0 0 0 0 extra"):
                path.write_text(data)
                run = subprocess.run([BINARY, path], capture_output=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(run.stdout)

    def test_bad_certificate(self):
        cells = [(4, 0, 3, 0), (0, 4, 0, 0)]
        with self.assertRaises(ValueError):
            verify(2, 1, cells, "value 3\n1 3 0 2 0\n0 0 3 0 0\n")
