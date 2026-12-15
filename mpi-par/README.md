# MPI grid minimum cut, parallel changes only (mpi-par)

`mpi-par` separates two kinds of change that `mpi-opt` and `mpi-opt-2` made
to the AI version (`mpi/`):
- **parallel and MPI changes**: how the work is split over the ranks, in
  what order the ranks do it, and how they communicate;
- **general changes**: the engine that every rank runs on its own block,
  which would make a one-process program faster too.

`mpi-par` is `mpi-opt-2` with the AI version's engine. It keeps every
parallel and MPI change and the pinning, and by default undoes the four
general changes. So on the same inputs and cores:
- `ai` / `par` is the gain of the parallel and MPI changes alone;
- `par` / `opt2` is the gain of the general changes on top of them.

Input, output, errors and timing are the same as in every version.

## Build, run, test

```sh
source .mpi/bin/activate                     # local checkout only
make mpi-par                                 # mpi-par/build/grid_cut_mpi_par
mpiexec -n 4 mpi-par/build/grid_cut_mpi_par instances/noise-128x96-s17.grid
make mpi-par-test                            # 571 results checked by harness.py
```

On Hype, as `mpi-opt-2`, and `experiments/hype-par.slurm` for the
comparison.

## The two kinds of change

Parallel and MPI changes (kept; see `mpi-opt/README.md` and
`mpi-opt-2/README.md`):
- a sweep drains each block into its own targets before the labels are
  computed, then pushes only to lower (or equal) labels across a boundary,
  so excess no longer moves back and forth between ranks;
- labels are computed breadth-first, one level per round, and the end of a
  phase is found in the last round instead of a separate reduction;
- blocks that received nothing skip their drain;
- the layout of blocks follows the flow (strips when the terminals line up);
- blocks go to ranks node by node and socket by socket;
- rank 0 sends each block as soon as it is packed, compressed for other
  nodes, and results come back the same way;
- exchange buffers are allocated once;
- every rank pins itself to cores (`mpi-opt-2`).

General changes (undone by default, one switch each):

| Switch | AI engine (default) | `mpi-opt-2`'s engine |
|---|---|---|
| `GRID_CUT_AI_SWITCH` | the search trees give way to push-relabel only after 150 steps per cell | also as soon as each augmenting path costs over 1 000 steps on average (after 8 steps per cell; 50 in a ghost push) |
| `GRID_CUT_ONE_HOP` | none | before the trees, excess goes along single arcs into neighbours with target capacity |
| `GRID_CUT_AI_GAP` | a gap scans every cell labelled since the last global relabel | each height keeps a list of its cells, so a gap visits only the cells it removes |
| `GRID_CUT_AI_RESETS` | a global relabel clears the whole height arrays | it clears only the entries the last one used |

`GRID_CUT_ENGINE=opt` turns all four changes on, and the program then does
exactly what `mpi-opt-2` does (same sweeps, label rounds and engine work, in
every test). After it, each of `GRID_CUT_AI_SWITCH=0|1`,
`GRID_CUT_ONE_HOP=0|1`, `GRID_CUT_AI_GAP=0|1` and `GRID_CUT_AI_RESETS=0|1`
sets one change, so one can be added to the AI engine or taken out of
`mpi-opt-2`'s. With `GRID_CUT_STATS=1` the program prints which engine
it ran (`engine switch ai one_hop 0 gap ai resets ai`).

The search trees themselves (growth, augmentation, adoption of orphans) are
the same code in both engines: the AI version's, with counters added.

## Where the changes are

`src/region.hpp`: the four flags (`ai_switch`, `one_hop`, `ai_gap`,
`ai_resets`) and the branches they select in `prepare`, `trees_too_slow`,
`search_trees`, `global_relabel`, `gap` and `discharge_cell`. The AI branches
follow `mpi/src/region.hpp` line by line. `src/solver.cpp`:
`engine_from_environment`. Everything else is `mpi-opt-2`.

## Local check

Local machine (6 cores, MPICH), 1000x1000 inputs, mean of 5 runs.
`ai/par` is the gain of the parallel and MPI changes, `par/opt2` the gain of
the engine changes, and the last column the one engine change that gives it
(added alone to `par`):

| Input | Ranks | ai (s) | par (s) | opt2 (s) | ai/par | par/opt2 | Change that gives par/opt2 |
|---|---|---|---|---|---|---|---|
| segment | 1 | 0.169 | 0.129 | 0.128 | 1.31 | 1.01 | none (no gain to explain) |
| noise | 1 | 1.550 | 1.553 | 1.369 | 1.00 | 1.13 | one-hop pushes, 1.12 |
| transit | 1 | 4.259 | 4.170 | 3.183 | 1.02 | 1.31 | early switch, 1.29 |
| bottleneck | 1 | 0.166 | 0.144 | 0.142 | 1.16 | 1.01 | none (no gain to explain) |
| segment | 4 | 0.119 | 0.097 | 0.100 | 1.23 | 0.97 | none (no gain to explain) |
| noise | 4 | 0.971 | 0.758 | 0.693 | 1.28 | 1.09 | one-hop pushes, 1.11 |
| transit | 4 | 1.774 | 1.312 | 1.123 | 1.35 | 1.17 | early switch, 1.20 |
| bottleneck | 4 | 1.235 | 0.059 | 0.057 | 20.97 | 1.04 | none (no gain to explain) |

On transit 512x512 the early switch gives more (`par/opt2` 1.61 with one
rank, 1.42 with four). The lists per height and the partial resets change
nothing measurable anywhere (between 0.89 and 1.07, inside the noise of
these runs).

`ai/par` is not 1 with one rank on segment (1.31) and bottleneck (1.16): some
of the kept changes also save work in a single process. On segment, `par`
finishes after the first drain (0 sweeps, 2 label rounds) where the AI
version needs a sweep (1 sweep, 3 rounds). Pinning is not the reason: with
`GRID_CUT_BIND=0`, `par` is as fast. So the parallel gain proper is best read
as how `ai/par` grows with the ranks.
