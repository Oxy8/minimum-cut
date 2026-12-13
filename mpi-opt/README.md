# Optimized MPI grid minimum cut

Exact minimum source-sink cut and maximum flow on a capacitated grid, with the
same input, output, errors and timing as `sequential/src/grid_cut.cpp` and as
the AI-generated MPI version in `mpi/`. This directory starts from `mpi/` and
changes the code itself; the method (parallel region discharge with distance
labels counted in block boundaries, two phases) stays the same.

Two later versions build on this one: `mpi-opt-2/` adds pinning of every rank
to cores (Slurm on Hype does not do it), and `mpi-opt-3/` adds OpenMP threads
that balance the work of a sweep inside each rank. Each has its own README.

## Build, run, test

```sh
source .mpi/bin/activate                    # local checkout only
make mpi-opt                                # mpi-opt/build/grid_cut_mpi_opt
mpiexec -n 4 mpi-opt/build/grid_cut_mpi_opt instances/noise-128x96-s17.grid
make mpi-opt-test                           # 571 results checked by harness.py
```

On Hype (build on a compute node):

```sh
srun -p hype --nodes=1 --ntasks=1 make mpi-opt
srun -p hype --mpi=pmix_v4 --nodes=4 --ntasks=80 --cpu-bind=cores \
     --distribution=block:block mpi-opt/build/grid_cut_mpi_opt INSTANCE
```

`GRID_CUT_STATS=1` adds to standard error the layout, the number of sweeps per
phase and label rounds, the work of the two engines and the time per stage
(slowest rank / mean). Other variables for experiments are listed at the top
of `src/solver.cpp`; none is needed to run.

## What changed, and why

Each change came from measuring where the time went: real runs here (6 cores),
profiles (`gprof`) and traces replayed on a model of Hype with 20 to 80 ranks,
2 sockets per node and 1 to 4 nodes (see `experiments/README.md`).

### Algorithm inside a sweep

1. **Drain before relabelling, push after.** The AI version discharges each
   block towards its own targets and towards neighbours in one step, using
   labels computed before the step. A block then ships excess to a neighbour
   whose target capacity the neighbour's own excess fills in the same sweep,
   and the two keep swapping it. On `bottleneck` with 2 ranks this made the AI
   version 10 times slower than with 1. Now each sweep drains locally, then
   computes labels, then pushes what is left to neighbours.
2. **Labels breadth-first, one level per round.** The AI version lowers labels
   whenever a better one arrives, so a block is relabelled many times per
   label computation. Now round k gives label k to exactly the cells whose
   distance is k: every cell is labelled once. The search also stops as soon
   as every cell holding excess has its label (except in phase 1's last
   search, whose labels define the cut), and the end of a phase is detected in
   the same reduction.
3. **Excess moves down, never around.** Excess labelled L goes through cells
   labelled L into ghosts labelled L - 1, then into ghosts labelled L. Such
   moves never shorten another cell's distance, so labels only grow, as in
   push-relabel. Before, excess could move uphill and wander between blocks
   for dozens of sweeps.
4. **No work without news.** A block that received no flow skips its drain
   (sending excess out cannot open a new path to a target), and a block
   without labelled excess skips its ghost push.
5. **Engines.** The push-relabel gap heuristic removed the cells above a gap by
   scanning the whole block (598 scans of a million cells on `transit` with one
   rank); a list per height now touches exactly those cells. The switch from
   search trees to push-relabel also happens early when every augmentation is
   a long walk (as on `transit`), not only after a fixed budget; during a
   ghost push, where every path ends on the boundary and looks long, it waits
   for more work first (on `noise` the trees remain the faster engine there:
   1.09 s instead of 1.67 s with 2 ranks). Excess first goes straight into
   neighbouring cells with target capacity, which settles part of the flow
   before any tree is grown.

### Decomposition and placement

6. **Layout.** The AI version always takes the layout with the shortest
   boundary. When two layouts tie, it takes the one with fewer columns
   (8x10 for 80 ranks). The shortest boundary stays as the starting point,
   with two changes:
   - **Ties follow the flow.** A tie (5x2 or 2x5 for 10 ranks) goes to the
     layout whose block boundaries the terminal flow crosses least often.
     Along each axis, take the share of source capacity and the share of
     sink capacity on one side of a boundary; their difference is the flow
     that must cross that boundary (a transport distance in one dimension).
     - With the source on the left and the sink on the right (`transit`),
       this means few columns. For 10 ranks, 2x5 instead of 5x2: 1.20 s
       instead of 1.64 s on the model of Hype. For 6 ranks, 2x3 instead of
       3x2: 0.92 s instead of 1.10 s here.
     - With terminals everywhere there is no direction. The tie then goes
       to fewer columns, as in the AI version, so that the comparison
       measures the code and not the layout. No orientation was faster in
       general:
       - locally, with 6 ranks, `noise` 1000x1000 took 0.56 s with 3x2 and
         0.62 s with 2x3, but `noise` 512x512 took 0.15 s with 3x2 and
         0.14 s with 2x3;
       - on the model of Hype, `noise` with 20 ranks took 0.45 s with 5x4
         and 0.58 s with 4x5, but with 40 ranks 0.61 s with 8x5 and 0.50 s
         with 5x8.

       Each orientation won about half of the cases measured (fewer columns:
       8 of 14, not counting two ties).
   - **Strips when the cut is a wall.** Strips are taken when two things
     hold:
     - the source and sink capacity lie in different blocks of the chosen
       layout, but inside the same horizontal (or vertical) strip;
     - the strips' own cheapest cuts line up with the grid's cheapest cut, as
       with a wall with openings.

     Each strip can then solve its part almost alone. On `bottleneck` this
     gives 1x80 instead of 8x10: 0.29 s instead of 0.47 s on 4 nodes of the
     model. With 2 ranks, the split now follows the flow: 1x2 instead of
     2x1, which cut the grid exactly at the wall (0.08 s instead of the AI's
     1.7 s). When the cuts do not line up (`transit`: random capacities),
     flow would have to spread across dozens of strip boundaries, so the 2-D
     layout is kept.
7. **Topology-aware block placement.** At startup (before the input is read)
   every rank learns its node and socket. Blocks are handed out row by row to
   ranks sorted by node and socket, so neighbouring blocks share a socket and
   most boundaries never cross a node, whatever order Slurm gives the ranks
   (`--distribution=block:cyclic` included). With `GRID_CUT_ONE_PER_CORE=1`,
   ranks bound to the two hyperthreads of one core leave the work to one of
   them; here (12 ranks bound to 6 cores) that was 3 to 6 % faster on `noise`
   and `bottleneck` but 9 % slower on `transit`, so it is off by default.
   Ranks without a block wait at the end without spinning, so they do not
   slow down the rank sharing their core.

   On Hype, Slurm does not pin ranks to cores (`--cpu-bind` has no effect;
   see `experiments/README.md`). Each rank's socket is read once, at startup,
   so the socket-aware placement holds only while Linux leaves the ranks
   where they started. Placement by node is unaffected, and
   `GRID_CUT_ONE_PER_CORE` does nothing there.

### Input and output

8. **Pipelined, compact distribution and collection.** The AI version packs
   the whole input (16 bytes per cell) before `MPI_Scatterv`, and gathers the
   whole result (20 bytes per cell) into a buffer before reordering it. Now
   rank 0 sends each block as soon as it is ready, blocks on other nodes
   first; those travel as variable-length integers (about 4 to 6 bytes per
   cell each way), so the network carries a quarter of the data. Results are
   decoded straight into their place in the output as each block arrives.
   Blocks on rank 0's own node still go as plain integers through shared
   memory, where copying is cheaper than encoding.

## Gain of each change

| Change | Gain | How it was measured |
|---|---|---|
| 1 to 5 together | `bottleneck` 1000x1000, 2 ranks: 1.71 s down to 0.080 s (21x). `noise`, 2 ranks: 1.67 s down to 1.12 s (1.49x); 4 ranks: 0.97 s down to 0.69 s (1.42x). `transit`, 2 ranks: 2.02 s down to 1.38 s (1.46x). | Locally, with the same layout as the AI version (1x2 and 2x2), so the layout plays no part. |
| 5: engines | With 1 rank: `segment` 1.31x, `transit` 1.29x, `bottleneck` 1.17x, `noise` 1.13x. The later switch during ghost pushes: `noise` with 2 ranks went from 1.67 s to 1.09 s. | Locally. One rank means one block and no messages, so only the engines differ. |
| 3: sideways step | `transit` with 4 to 6 ranks: 2 to 4 % faster, within the run-to-run variation. `noise` and `bottleneck`: no measurable difference. | Locally, with `GRID_CUT_SIDEWAYS=0` against the default. |
| 6: strips | `bottleneck` with 20, 40 and 80 ranks (4 nodes): 0.43, 0.50 and 0.47 s with the AI version's layout (4x5, 5x8, 8x10), against 0.16, 0.37 and 0.29 s with strips. | On the model of Hype; both runs use the optimized code. |
| 6: ties follow the flow | `transit`: 1.64 s down to 1.20 s with 10 ranks (model), and 1.10 s down to 0.92 s with 6 ranks (locally), compared with an earlier rule that preferred fewer rows. Against the AI version the effect is none, because the AI already picks these layouts by its own rule. | Model of Hype and locally. |
| 7: placement | Not measurable on one machine. One computing rank per core: 3 to 6 % faster on `noise` and `bottleneck`, 9 % slower on `transit`, so it is off by default. | Locally, 12 ranks bound to 6 cores. |
| 8: distribution and collection | `segment` (solves quickly, so moving the data dominates), 4 nodes x 80 ranks: over Gigabit Ethernet, which Hype uses, 0.253 s down to 0.075 s from the encoding alone (3.4x). On the InfiniBand model, encoding would be 7 % slower (0.040 s against 0.038 s). | On the model of Hype, with `GRID_CUT_ENCODE=never` against the default. |

Changes 1 to 4 (drain before push, labels breadth-first, banded pushes, no
work without news) were built one on top of another. Only their combined
gain was measured, not each one alone.

## Tried and dropped

Each of these was measured and made things worse, or helped one family and
hurt another:

- **Keeping the search trees from one ghost push to the next.** On
  `bottleneck` with 40 ranks, the run grew from 3+28 to 3+54 sweeps.
  Banded pushes (change 3) replaced this.
- **Strictly downhill pushes only** (ghosts labelled L - 1, never L).
  `transit` slowed down, so excess may also move into ghosts of its own
  label. The sideways step can still be turned off with
  `GRID_CUT_SIDEWAYS=0`.
- **Growing only the excess tree in a ghost push**, not trees from the
  ghosts. The idea was to avoid re-attaching subtrees each time a boundary
  arc fills (adoption is about 75 % of the tree work on `noise`). Instead,
  paths got longer and searches fell back to push-relabel. With 6 ranks,
  `noise` went from 0.56 to 0.84 s. The same idea in local drains helped
  `segment` by 13 % but slowed `bottleneck` from 0.06 to 0.29 s.
- **One threshold for the switch to push-relabel**, counted per
  augmentation. `noise` needs 5000 or more and `transit` with 6 ranks needs
  2500 or less, so no single value works. The threshold is now counted per
  cell, and is higher during ghost pushes.
- **One computing rank per core** (`GRID_CUT_ONE_PER_CORE=1`); see change 7.

## Where it does not win

- **Locally, `noise` 512x512 with 6 ranks** takes 0.142 s, against 0.131 s
  for the AI version (0.92x). With 4 ranks the two are equal (1.01x).
  - On small blocks, a sweep's fixed cost (labels, pushes, exchanges)
    matters more than its work.
  - Here the optimized version needs as many sweeps as the AI version (13
    in phase 1).
  - With 4 ranks it needs more (20 against 14).
- **`noise` with 20 ranks on the model of Hype** wins by only 1.09x
  (0.58 s against 0.64 s).
  - With the layout the AI version also uses (4x5), only about 30 % of the
    time is computation. The rest is spent waiting in label rounds and
    their reductions, and in the neighbour exchanges.
  - The slowest rank changes from one sweep to the next, because whichever
    block receives excess does a burst of work. A static split into equal
    blocks cannot even this out.
  - The other tied layout, 5x4, would take 0.45 s, but no rule found
    beforehand which orientation is faster (see change 6).
- **Encoding on a fast network.** On the InfiniBand model, encoding the
  blocks for other nodes costs more than it saves: `segment` with 4 nodes
  takes 0.040 s against 0.038 s with plain integers. Hype's InfiniBand port
  is down and MPI runs over Gigabit Ethernet, where encoding pays off, so
  this does not apply there. On a cluster with working InfiniBand, run with
  `GRID_CUT_ENCODE=never`.
- **Phase 2 on `bottleneck` with strips** takes 38 to 47 sweeps with 40 to
  80 ranks. Stranded excess spreads one strip per sweep toward the few
  strips that still have capacity back to the source. Region discharge only
  moves flow between neighbouring blocks, so this is a limit of the method.

## Results

Raw data: `experiments/results/local-6cores-20261213/`. It holds every run
(`runs.csv`), the means (`summary.csv`, `report.md`), per-stage statistics
(`stats/`) and the simulated Hype times (`simulated-hype.txt`).

### Locally

One machine with 6 cores and 12 hardware threads, MPICH 5.0.2. The figures
are mean seconds of 5 runs after one warmup; every result was checked by
`harness.py check`. The standard deviation is at most 4 % of the mean for
runs longer than 0.05 s, and up to 12 % for the shortest (0.01 to 0.03 s). The gain is the AI version's time divided by the optimized
version's time.

| Instance (1000x1000) | 1 rank | 2 ranks | 4 ranks | 6 ranks |
|---|---|---|---|---|
| segment AI / opt | 0.167 / 0.128 (1.31x) | 0.194 / 0.154 (1.26x) | 0.119 / 0.100 (1.19x) | 0.092 / 0.087 (1.06x) |
| noise AI / opt | 1.548 / 1.375 (1.13x) | 1.673 / 1.120 (1.49x) | 0.971 / 0.686 (1.42x) | 0.710 / 0.623 (1.14x) |
| transit AI / opt | 4.188 / 3.246 (1.29x) | 2.022 / 1.382 (1.46x) | 1.755 / 1.124 (1.56x) | 1.186 / 0.915 (1.30x) |
| bottleneck AI / opt | 0.166 / 0.142 (1.17x) | 1.709 / 0.080 (21.4x) | 1.221 / 0.057 (21.4x) | 0.613 / 0.056 (10.9x) |

At 512x512 the gains are:

| Family | Gain (1, 2, 4, 6 ranks) |
|---|---|
| segment | 1.12x to 1.34x |
| noise | 1.13x, 1.17x, 1.01x, 0.92x |
| transit | 1.44x to 1.68x |
| bottleneck | 1.10x, 15.8x, 17.2x, 7.9x |

### Predicted for Hype

These are traces of the 1000x1000 instances replayed on the model in
`experiments/sim/`, in seconds (AI / optimized). The model was calibrated
with the smoke test on Hype: its CPUs take 1.5 times as long as the machine
the traces were taken on, and MPI between nodes runs over Gigabit Ethernet
because the InfiniBand port is down (see `experiments/README.md`).

| Instance | 1x10 | 1x20 | 1x40 | 2x40 | 4x80 |
|---|---|---|---|---|---|
| segment | 0.135 / 0.102 | 0.090 / 0.068 | 0.110 / 0.088 | 0.226 / 0.072 | 0.300 / 0.075 |
| noise | 0.856 / 0.706 | 0.639 / 0.584 | 0.611 / 0.502 | 0.561 / 0.344 | 0.601 / 0.338 |
| transit | 1.609 / 1.197 | 1.395 / 1.004 | 1.678 / 1.375 | 1.296 / 0.999 | 1.724 / 1.057 |
| bottleneck | 0.405 / 0.244 | 0.671 / 0.165 | 0.725 / 0.366 | 0.621 / 0.257 | 0.790 / 0.290 |

The optimized version is faster in all 20 cases, by 1.09x to 4.08x:
- **one node:** 1.09x to 1.39x, except `bottleneck` (1.66x to 4.08x);
- **two and four nodes:** 1.30x to 4.01x, where moving less data over
  Gigabit Ethernet adds to the algorithmic gains.

The model still guesses the cost of two ranks sharing a core (`--ht-factor
1.6`), and it assumes ranks pinned in Slurm's order, which Hype does not do.
The runs on Hype (`experiments/hype.slurm`) are the measurement.
