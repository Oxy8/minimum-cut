# MPI + OpenMP grid minimum cut with two-level labels (mpi-opt-4)

`mpi-opt-4` is `mpi-opt-3` (MPI + OpenMP, one rank per socket, regions per
thread) with the sweep algorithm run at two levels, so that the number of
MPI label rounds depends on the number of ranks, not on the number of
regions. It is meant for several nodes. Input, output, errors and timing are
the same as in every version.

## Build, run, test

```sh
source .mpi/bin/activate                     # local checkout only
make mpi-opt-4                               # mpi-opt-4/build/grid_cut_mpi_opt4 (built with -fopenmp)
OMP_NUM_THREADS=3 mpiexec -n 2 mpi-opt-4/build/grid_cut_mpi_opt4 instances/noise-128x96-s17.grid
make mpi-opt-4-test                          # every result checked by harness.py
OMP_NUM_THREADS=2 make mpi-opt-4-test        # the same with 2 threads per rank
```

On Hype, use one rank per socket, each with a whole socket's CPUs, as for
`mpi-opt-3`:

```sh
OMP_NUM_THREADS=10 srun -p hype --mpi=pmix_v4 --nodes=4 --ntasks=8 --ntasks-per-node=2 \
    --cpus-per-task=20 mpi-opt-4/build/grid_cut_mpi_opt4 INSTANCE
```

The variables of `mpi-opt-3` apply (`OMP_NUM_THREADS`,
`GRID_CUT_REGIONS_PER_THREAD`, `GRID_CUT_REGIONS`, `GRID_CUT_BIND`), plus:

| Variable | Meaning |
|---|---|
| `GRID_CUT_LEVELS=1` or `2` | One level (`mpi-opt-3`'s sweeps) or two. Default: two on several nodes, one on a single node (see below). |
| `GRID_CUT_PIPELINE=0` | Label rounds across ranks wait for each reduction (default: overlapped, see below). |

`GRID_CUT_STATS=1` adds `levels` and, with two levels, `inner_sweeps` and
`inner_rounds`: the sweeps and label rounds inside the rank (no MPI), on the
busiest rank. With two levels, `relabel_rounds` counts the rounds across
ranks only, each with one MPI reduction.

## Why

On Hype, every version's best time was on one node. On 3 and 4 nodes the
label search dominated: transit 1000x1000 at 4x80 took about 2,000 label
rounds, each an MPI reduction plus a neighbour exchange over Gigabit
Ethernet at about 0.5 ms, so about 1 s of its 1.4 s. The work itself (the
drains) took 0.03 s on the busiest rank.

The number of rounds is set by the regions: a label counts the region
boundaries between a cell and the nearest target, a search takes one round
per label level, and more regions mean more levels and more sweeps. It does
not depend on the grid's size (transit at 4x80: 2,330 rounds on 512x512,
2,015 on 1000x1000). In `mpi-opt-3`, every thread's regions count, so 4
nodes (8 ranks, 80 threads) still meant 80 to 320 regions.

## What it does

The sweep algorithm of `mpi-opt` runs at two levels.

**Across ranks**, each rank's block is a single region:
- outer labels count rank boundaries only;
- a sweep drains every block, labels the cells (one MPI round per level),
  pushes excess into the neighbouring ranks, and exchanges that flow.

**Inside a rank**, draining the block and pushing to the next ranks are
discharges among the rank's regions. They use the same sweep algorithm, with
their own labels (region boundaries inside the rank) and exchanges in memory,
so they need no MPI at all (`inner_discharge()` in `src/solver.cpp`):
- **drain:** every cell that may still reach target capacity takes part, and
  the discharge runs until no excess can reach a target inside the block;
- **push to the next ranks**, for each label L that holds excess: only the
  cells labelled L take part, and the boundary cells whose arc leaves the
  rank into a ghost labelled L - 1 become targets ("exits") with that arc's
  residual capacity. The discharge fills them, and what each exit took is
  sent across its arc. Then the same with ghosts labelled L (sideways), as in
  `mpi-opt`.

A sweep across ranks needs from a block exactly what a single region gives in
`mpi-opt`: after the drain, no excess can reach a target inside the block,
and a push moves as much excess labelled L as possible, through cells
labelled L only, into ghosts labelled L - 1 (then L). The discharges inside
the rank run to completion, so they give exactly that, and the labels never
decrease, the phases end, and the final labels give the cut as in `mpi-opt`.

**Outer label search.** A level first spreads over all regions of the rank
in memory, as often as it reaches a new region, because a boundary between
regions of the same rank does not count. Only then does the level cross to
the neighbouring ranks (MPI exchange) and the ranks reduce the three stop
conditions (one `MPI_Allreduce`).

**Overlapped rounds.** By default each level's reduction is an
`MPI_Iallreduce` that completes during the next level's work and exchange,
and the search acts on it one level later. A breadth-first search may run
one level too far:
- if no seeds are left, that level finds nothing;
- if every cell holding excess already has its label, the extra level gives
  exact labels to cells that would otherwise be marked "pending".

**Skipped drains.** A rank whose regions all drained and have received no
flow since then skips its drain, because nothing can have changed.

**One node: one level.** On a single node, MPI label rounds go through shared
memory and cost microseconds. There the extra discharges inside the rank cost
more than the rounds they save, so `mpi-opt-4` runs `mpi-opt-3`'s sweeps
(labels count every region boundary). Two levels start when the ranks span
more than one node. `GRID_CUT_LEVELS` forces either.

## Label rounds at Hype's shapes

The label-round counts do not depend on the machine or on the thread count:
dynamic scheduling only changes which thread handles a region. They were
counted locally with Hype's rank count and with each rank's regions forced to
the layout `mpi-opt-3` chose on Hype (`GRID_CUT_REGIONS`). `mpi-opt-3` with
those settings reproduces Hype's counts exactly (transit at 4x80, 1 region
per thread: 62+8 sweeps, 1,738 rounds).

4x80 (8 ranks of 10 threads), 1000x1000:

| Input | `opt3-k1` on Hype: MPI rounds | `opt4`, regions as `opt3-k1` | `opt4`, regions as `opt3` (4 per thread) |
|---|---|---|---|
| transit | 1,738 | 427 (inner: 1,661) | 332 (inner: 5,652) |
| noise | 269 | 149 (inner: 689) | 133 (inner: 1,993) |
| bottleneck | 611 | 4 (inner: 113) | |
| segment | 17 | 22 (inner: 53) | |

On Hype, `opt3-k1` at 4x80 spent about 0.5 ms per MPI round (transit: 0.94 s
of label search in 1.56 s). An inner round is three OpenMP loops over the
rank's regions, in memory.
- **Bottleneck:** each rank's strip now solves its part alone, in memory.
  `opt3-k1` needed 3+47 sweeps across ranks because its regions inside a rank
  were thinner strips.
- **Segment:** a few more rounds than `opt3-k1`, from the overlapped rounds'
  extra level (one per search, and segment needs only 6 searches).

The work inside the discharges stays about the same. On transit (8 ranks of
1 thread), the search trees took 112 million steps against `mpi-opt-3`'s 141
million, and push-relabel 82 million against 61 million.

## Local timing

Development machine, 6 cores, 2 ranks of 3 threads, forced to two levels, 5
measured runs each (raw data not kept). Here MPI rounds are nearly free, so
this shows the cost of the two levels, not their gain:

| Input | `opt3` | `opt4` (two levels) | `opt4` / `opt3` |
|---|---|---|---|
| segment 1000x1000 | 0.096 | 0.128 | 0.75x |
| noise 1000x1000 | 0.461 | 0.548 | 0.84x |
| transit 1000x1000 | 0.660 | 0.837 | 0.79x |
| bottleneck 1000x1000 | 0.064 | 0.067 | 0.96x |
| segment 512x512 | 0.022 | 0.027 | 0.79x |
| noise 512x512 | 0.113 | 0.129 | 0.88x |
| transit 512x512 | 0.162 | 0.281 | 0.58x |
| bottleneck 512x512 | 0.015 | 0.016 | 0.95x |

So `mpi-opt-4` keeps one level on one node. Whether two levels pay on Hype
depends on what an MPI round costs there against these extra discharges;
`experiments/hype-opt4.slurm` measures it.
