# MPI grid minimum cut

Exact minimum source-sink cut and maximum flow on a capacitated grid. Input,
output, errors and timing follow `sequential/src/grid_cut.cpp`.

## Requirements

- A C++17 compiler (GCC 8 or newer) and an MPI-3 implementation with an
  `mpicxx` wrapper. Tested with MPICH 5.0.2 and GCC 14.2. Not yet tested with
  Open MPI.
- Python 3.10 or newer for the tests and the experiment.
- No other libraries.

## Build and run

From the repository root:

```sh
source .mpi/bin/activate      # local checkout only
make mpi                      # mpi/build/grid_cut_mpi
mpiexec -n 4 mpi/build/grid_cut_mpi instances/noise-128x96-s17.grid
```

On Hype, build on a compute node and use the site's MPI:

```sh
srun -p hype --nodes=1 --ntasks=1 make mpi
srun -p hype --mpi=pmix_v4 --nodes=1 --ntasks=20 --cpu-bind=cores mpi/build/grid_cut_mpi INSTANCE
```

`make -C mpi MPICXX=...` selects another wrapper. Setting `GRID_CUT_STATS=1`
adds one line to standard error with the block layout, the number of sweeps per
phase and the number of label rounds.

## Method

- **Partition.** One rectangular block per rank, in the layout that uses the most
  ranks and then has the shortest internal boundary. Ranks that cannot get a
  cell (more ranks than cells, or a count that does not fit the grid, such as 7
  on 3x3) take no part in the solve.
- **Sweeps.** All ranks compute exact distance labels (block boundaries between a
  cell and the nearest remaining sink capacity), then each discharges its block
  towards sinks or lower-labelled neighbours, then neighbours exchange the flow
  that crossed. Flow crosses a boundary only towards a lower label, so two ranks
  never push against each other.
- **Discharge.** Boykov-Kolmogorov search trees first. If their work exceeds 150
  units per cell, which happens when flow must travel far, the rank finishes the
  phase with highest-label push-relabel on the same residual graph.
- **Two phases.** The first gives the minimum cut. The second runs the same
  sweeps to return unusable excess to the source, giving a feasible flow.

Only rank 0 reads the input and writes the output. All ranks that own a block
compute the flow and the cut.

## Tests

```sh
make mpi-test
python3 sequential/scripts/harness.py test --binary mpi/build/grid_cut_mpi
```

With Open MPI, more ranks than cores needs
`python3 mpi/scripts/test_mpi.py --binary mpi/build/grid_cut_mpi --mpiexec-flags=--oversubscribe`.

Every result in `mpi-test` is checked with `harness.py check`, and values are
compared with exhaustive search or the sequential reference.

### Verified locally (one machine, 6 cores, 12 threads, MPICH 5.0.2)

| What | Ranks |
|---|---|
| 11 hand-built grids, 32 committed instances, all four families up to 500x40 | 1, 2, 3, 4, 6, 7, 12 |
| Grids from 1x1 to 3x3 with more ranks than cells | 2 to 16 |
| 60 small random grids against exhaustive search, 60 up to 70x70 against the reference | mixed, 1 to 12 |
| 14 invalid invocations | 1, 4 |
| The same suite built with AddressSanitizer and UBSan | as above |
| Sequential harness test suite | 1 |
| 1000x1000, all four families (certificates only, oversubscribed) | 1, 2, 4, 6, 12, 40, 80 |
| Chains of 1,000,000 cells | 1, 12, 40 |

### Requires Hype (not verified)

- Any run across two or four nodes.
- Open MPI, `srun --mpi=pmix_v4` and the cluster compiler.
- Timing with 20, 40 and 80 ranks on real cores. Locally these counts are
  oversubscribed, MPI busy-waits, and times reach minutes (260 s for `transit`
  1000x1000 on 80 ranks). Those times say nothing about Hype.

## Experiment on Hype

```sh
sbatch mpi/scripts/benchmark.slurm
```

The job builds both programs on the compute node and times them on identical
inputs: 256x256, 512x512 and 1000x1000, all four families, with the sequential
reference and MPI on `NODESxRANKS` = 1x1 1x2 1x4 1x8 1x20 1x40 2x2 2x40 4x4
4x40 4x80. Each has one warmup and five measured runs. Output goes to
`mpi/results/hype-JOBID/`: raw times, means, sample standard deviations,
speedups, input SHA-256, compiler and MPI versions, launch commands and the
host and CPU set of every rank.

To adapt it:

```sh
MPI_SETUP=~/mpi-env.sh MPI_TYPE=pmix CONFIGS="1x20 2x40" \
    sbatch mpi/scripts/benchmark.slurm --sizes 512x512 --seeds 17 73
```

`MPI_SETUP` is sourced before building; `SRUN_EXTRA` adds `srun` options. A
configuration that fails or exceeds 900 s is recorded in `raw.csv` and the
experiment continues.

## Local measurements

Mean of five runs after one warmup, in seconds, on the 6-core machine above.
Standard deviations were below 9% of the mean.

| Instance (512x512, seed 17) | Sequential | 1 rank | 2 ranks | 4 ranks | 6 ranks |
|---|---|---|---|---|---|
| segment | 0.175 | 0.042 | 0.034 | 0.025 | 0.032 |
| noise | 5.63 | 0.355 | 0.257 | 0.177 | 0.141 |
| transit | 11.8 | 0.743 | 0.397 | 0.361 | 0.257 |
| bottleneck | 0.281 | 0.033 | 0.289 | 0.221 | 0.123 |

## Limitations

- Most of the gain over the reference comes from the better block algorithm, not
  from parallelism: from 1 to 6 ranks the speedup is at most about 3x.
- `bottleneck` is fastest on one rank. Blocks without a gap in the wall hold
  excess that cannot reach a sink inside them, and discharging it is costly.
- The number of sweeps and label rounds grows with the number of blocks (on
  1000x1000 `transit`: 12 sweeps on 2 ranks, 67 on 80), so more ranks can be
  slower, especially on small grids and across nodes.
- The minimum cut reported can differ from the reference's: the reference gives
  the smallest source side, this program a larger one with the same capacity.
