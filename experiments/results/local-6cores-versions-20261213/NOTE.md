# Local comparison of all versions (13/12/2026)

One machine: Intel Core i5-12400F, one socket, 6 cores and 12 hardware
threads, MPICH 5.0.2.

| Configuration | `ai`, `opt`, `opt2` | `opt3` |
|---|---|---|
| `1x1` | 1 rank | 1 rank, 1 thread |
| `1x6` | 6 ranks | 1 rank, 6 threads |
| `1x12` | 12 ranks | 1 rank, 12 threads |

Each configuration ran 1 warmup and 5 measured runs, with the programs taking
turns run by run. Every result was checked by `harness.py check`.

**The `opt3` rows for `bottleneck` are out of date.** They were measured
before `mpi-opt-3` limited strips to one per thread. Its 24 strips at 12
threads made phase 2 take 25 sweeps on 512x512. Use the `bottleneck` rows of
`../local-6cores-versions-bottleneck-20261213`, which reran that family for
all four programs with the final code.

**The `1x12` runs are noisy.** All 12 hardware threads are busy there, so
other processes on the machine (the MPI launcher, the Python harness, the
desktop) preempt ranks now and then, and every rank waits for the slowest.
Some runs took 2 to 5 times longer than the others. Medians describe that
column better than means; `mpi-opt-3/README.md` reports them.
