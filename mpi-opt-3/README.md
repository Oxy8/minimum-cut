# Optimized MPI + OpenMP grid minimum cut (mpi-opt-3)

`mpi-opt-3` is `mpi-opt-2` (`mpi-opt` with every rank pinned to cores) plus
OpenMP. The intended launch is one MPI rank per socket. Each rank cuts its
block into regions, several per thread, and its threads discharge the
regions with dynamic scheduling. Every region runs exactly the sweep
algorithm of `mpi-opt` (`mpi-opt/README.md`), so the method and its
correctness carry over. Input, output, errors and timing are the same as in
every version.

## Build, run, test

```sh
source .mpi/bin/activate                     # local checkout only
make mpi-opt-3                               # mpi-opt-3/build/grid_cut_mpi_opt3 (built with -fopenmp)
OMP_NUM_THREADS=6 mpiexec -n 1 mpi-opt-3/build/grid_cut_mpi_opt3 instances/noise-128x96-s17.grid
make mpi-opt-3-test                          # 571 results checked by harness.py
OMP_NUM_THREADS=3 make mpi-opt-3-test        # the same with 3 threads per rank
```

On Hype, use one rank per socket, each with a whole socket's CPUs:

```sh
OMP_NUM_THREADS=10 srun -p hype --mpi=pmix_v4 --nodes=2 --ntasks=4 --ntasks-per-node=2 \
    --cpus-per-task=20 mpi-opt-3/build/grid_cut_mpi_opt3 INSTANCE
```

`OMP_NUM_THREADS=20` uses both hardware threads of every core.

| Variable | Meaning |
|---|---|
| `OMP_NUM_THREADS` | Threads per rank. Default: one per core of the rank's share of its node. Never more than the share's hardware threads. |
| `GRID_CUT_REGIONS_PER_THREAD` | Regions per thread. Default 4; strips are one per thread. |
| `GRID_CUT_REGIONS=CxR` | Forces the regions' layout on every rank's block. |
| `GRID_CUT_BIND=0` | Turns off all pinning, of ranks and threads. |
| `OMP_PROC_BIND`, `OMP_PLACES` | If set, the OpenMP runtime places the threads instead. |

`GRID_CUT_STATS=1` adds two things to `mpi-opt`'s statistics:
- the regions' layout and the number of threads;
- for every rank, its CPUs and the CPUs of each of its threads.

## Why

The MPI versions give each rank one fixed block, and all ranks move from
sweep to sweep in lockstep. Analysing `noise` 1000x1000 with 40 ranks
(traces replayed on the model of Hype) showed three things:
- **Most of the time is waiting.** Only about 30 % of the time is
  computation. The rest is ranks waiting at the reductions of the label
  rounds and at neighbour exchanges, for whichever rank is slowest.
- **The slowest rank keeps changing.** In each sweep, the few blocks that
  received excess do a burst of work while the others are idle, and it is a
  different block from one sweep to the next.
- **The first local solve is uneven.** The slowest block takes 2.2 times the
  average.

A better static split cannot fix this, because the busy blocks move.
Shifting work between ranks at run time would mean moving block data between
processes. Threads that share a rank's memory can do it for free: a thread
that finishes a quiet region simply takes the next one.

## What it does

1. **Pinning** (`src/placement.hpp`). The ranks of a node split its cores
   into contiguous shares; with one rank per socket, each rank gets a whole
   socket. Each rank then pins its threads inside its share, as `mpi-opt-2`
   pins ranks: one thread per core, or one per hardware thread when there
   are more threads than cores. The thread count is `OMP_NUM_THREADS`, or
   one per core of the share, and never more than the share's hardware
   threads. Idle OpenMP threads spin while they wait, so threads sharing a
   hardware thread take its time from the one doing the work. Before this
   cap, 6 ranks of 3 threads, each rank on one core, kept every thread
   55–90 % busy even on tiny grids, and solves were about 100 times slower.
   With more ranks than cores, a rank's share is a single hardware thread.
   All of this happens before the input is read,
   so a rank's memory is allocated on its own socket. This matters even more
   than for `mpi-opt-2`, because Linux would otherwise move the threads too.
2. **Regions** (`solve()`). Each rank lays out regions on its block with the
   same `choose_layout` that lays out blocks on the grid. That includes the
   tie rule following the flow and the strip rule for walls. The target is 4
   regions per thread; with a single thread, one region; strips, one per
   thread (see below).
3. **Dynamic scheduling** (class `Regions` and `each()`). Every step of a
   sweep is an OpenMP loop over the regions with `schedule(dynamic, 1)`:
   - the local drain;
   - each level of the label search;
   - the ghost push;
   - both passes of every boundary exchange.

   So the regions that received excess in a sweep spread over all the
   rank's cores.
4. **Exchanges** (`Regions::run()`). Neighbouring regions of a rank exchange
   boundary values in memory. Values that cross the rank's block boundary
   travel in one MPI message per neighbouring rank and side, as in
   `mpi-opt`. An exchange has two passes: every region first writes what it
   sends, then every region reads what it receives. A thread therefore only
   ever changes the region it is working on, so no locks are needed.
5. **MPI threading.** MPI starts with `MPI_THREAD_FUNNELED`. Only the main
   thread calls MPI, always between the parallel loops. The label search's
   end-of-round test combines all regions of a rank before the single
   reduction among ranks. That reduction now has one participant per socket
   instead of one per core.

Engine statistics are summed over regions. With `GRID_CUT_STATS`, sweep times
are wall time, since thread CPU time would miss the other threads' work.

### Why more regions than threads

With one region per thread, dynamic scheduling has nothing to even out: the
busy region's thread still holds up the step. With several regions per
thread, a busy area is split among several regions that different threads
can take, and the quiet ones fill the gaps.

Measured here with one rank, 6 threads and 1000x1000 grids (seconds, sweeps
in parentheses). `mpi-opt-2` with 6 ranks took 0.116 (segment), 0.619
(noise), 0.913 (transit) and 0.057 (bottleneck).

| Regions per thread | segment | noise | transit | bottleneck |
|---|---|---|---|---|
| 1 | 0.101 | 0.629 (19+1) | 0.896 (12+1) | 0.053 |
| 2 | 0.093 | 0.493 (17+1) | 0.739 (25+2) | 0.052 |
| 3 | 0.088 | 0.466 (21+2) | 0.650 (37+2) | 0.077 |
| 4 | 0.080 | 0.417 (20+1) | 0.621 (39+3) | 0.064 |
| 6 | 0.083 | 0.384 (23+1) | 0.587 (38+5) | 0.187 (1+39) |
| 8 | 0.084 | 0.387 (21+1) | 0.708 (62+5) | 0.056 |

What the table shows:
- **With one region per thread**, the hybrid only ties MPI. The gain comes
  from splitting finer and balancing, not from exchanging in memory.
- **Around 4 per thread** is best. More regions mean more boundaries, so
  more sweeps, and from 6 to 8 per thread transit gets slower again.
- **Bottleneck is erratic once strips get thin.** Flow returning to the
  source in phase 2 crosses one strip per sweep. With 4 strips per thread on
  512x512, phase 2 took 25 sweeps instead of none (0.028 s instead of
  0.011 s). With 12 threads, 2 strips per thread did the same (0.037 s
  against 0.012 s). One strip per thread was as fast as two in every case
  measured, so strips are one per thread, as many as the MPI versions use.

The same holds on smaller blocks, which is what a rank gets on several
nodes. On 512x512 with 6 threads, 4 per thread took 0.106 s on noise
(`mpi-opt-2`: 0.141 s) and 0.151 s on transit (0.170 s). On 256x256, noise
took 0.020 s (0.031 s).

## Results

Measured on the development machine: one socket, 6 cores and 12 hardware
threads. All four versions ran on the same cores, taking turns run by run;
each had 1 warmup and 5 measured runs, and every result was checked. Raw
data:
- `experiments/results/local-6cores-versions-20261213`: the full run;
- `experiments/results/local-6cores-versions-bottleneck-20261213`: bottleneck
  rerun with the final strip rule.

Each row gives mean seconds for the AI version / `mpi-opt` / `mpi-opt-2` /
`mpi-opt-3`, then the gain of `mpi-opt-3` over `mpi-opt-2` and over the AI.

**6 cores.** `ai`, `opt` and `opt2` ran 6 ranks; `opt3` ran 1 rank with 6
threads.

| Instance | ai / opt / opt2 / opt3 (s) | opt3 vs opt2 | opt3 vs ai |
|---|---|---|---|
| segment 1000x1000 | 0.093 / 0.086 / 0.090 / 0.080 | 1.13x | 1.17x |
| noise 1000x1000 | 0.714 / 0.626 / 0.633 / 0.422 | 1.50x | 1.69x |
| transit 1000x1000 | 1.206 / 0.932 / 0.923 / 0.628 | 1.47x | 1.92x |
| bottleneck 1000x1000 | 0.626 / 0.057 / 0.057 / 0.057 | 0.99x | 10.9x |
| segment 512x512 | 0.029 / 0.023 / 0.020 / 0.019 | 1.04x | 1.55x |
| noise 512x512 | 0.138 / 0.142 / 0.144 / 0.107 | 1.35x | 1.29x |
| transit 512x512 | 0.254 / 0.181 / 0.171 / 0.151 | 1.13x | 1.68x |
| bottleneck 512x512 | 0.106 / 0.013 / 0.012 / 0.012 | 1.02x | 8.9x |

**12 hardware threads.** `ai`, `opt` and `opt2` ran 12 ranks; `opt3` ran 1
rank with 12 threads. These are medians, because with every hardware thread
busy, other processes on the machine stretched some runs 2 to 5 times (see
the note in the raw data).

| Instance | ai / opt / opt2 / opt3 (s) | opt3 vs opt2 | opt3 vs ai |
|---|---|---|---|
| segment 1000x1000 | 0.102 / 0.095 / 0.096 / 0.083 | 1.15x | 1.23x |
| noise 1000x1000 | 0.497 / 0.495 / 0.532 / 0.338 | 1.57x | 1.47x |
| transit 1000x1000 | 1.327 / 0.986 / 0.957 / 0.695 | 1.38x | 1.91x |
| bottleneck 1000x1000 | 0.733 / 0.061 / 0.062 / 0.054 | 1.15x | 13.6x |
| segment 512x512 | 0.034 / 0.032 / 0.025 / 0.021 | 1.20x | 1.61x |
| noise 512x512 | 0.149 / 0.114 / 0.116 / 0.101 | 1.15x | 1.48x |
| transit 512x512 | 0.276 / 0.207 / 0.203 / 0.234 | 0.86x | 1.18x |
| bottleneck 512x512 | 0.124 / 0.014 / 0.014 / 0.012 | 1.12x | 10.1x |

**1 core.** `opt3` has one region, so it runs exactly `mpi-opt`'s algorithm,
and its median times match `mpi-opt-2` within 3 %.

What this shows:
- **Where the gain is.** `noise` and `transit`, the families where a sweep's
  work lands on a few blocks, gain 1.4 to 1.6 times over `mpi-opt-2` on
  1000x1000.
- **Bottleneck.** Each strip solves its part alone, so there is nothing to
  balance, and `opt3` ties `opt2`.
- **The one loss: transit on 512x512 with 12 threads (0.86x).** 48 regions of
  about 5,500 cells took 69 sweeps, where `opt2`'s 12 blocks took 35. Flow
  crossing the grid has to cross every column of regions. The Hype job's
  ablation (`ABLATION=1`, `opt3-k2`: 2 regions per thread) measures whether
  fewer regions are better on small blocks.

## Limits

- **Not in the simulator.** The trace-driven model of Hype (`experiments/sim`)
  can't model this version: its tracer measures one thread's CPU time per
  rank, and the model has no threads.
- **More regions, more sweeps.** Each label round still ends with a reduction
  among ranks, and on Gigabit Ethernet each costs tens of microseconds. With
  4 nodes, 8 ranks hold 320 regions, against `mpi-opt`'s 80 blocks: more
  label rounds, but each reduction has 8 participants instead of 80. Which
  effect wins is for Hype to show.
- **Hyperthreads help one family and hurt another.** With 12 threads on the
  6 cores here, noise was faster (0.34 s against 0.42 s) and transit slower
  (0.72 s against 0.62 s). Hype's `1x40` configuration measures this.
- **One rank per socket, two sockets per node.** This machine has a single
  socket, so it couldn't show the benefit of keeping each rank's memory on
  its own socket. Two ranks of 3 threads were slightly slower here than one
  rank of 6, as expected without that benefit.
