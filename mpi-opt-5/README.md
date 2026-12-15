# Optimized MPI grid minimum cut, fixed for Hype's network (mpi-opt-5)

`mpi-opt-5` is `mpi-opt-2` plus three changes to how its ranks use MPI. The
algorithm, the engine, the layout, the block placement and the pinning are
those of `mpi-opt-2` (see `mpi-opt/README.md` and `mpi-opt-2/README.md`).
Input, output, errors and timing are the same as in every version.

Each change answers something `experiments/hype-explain.slurm` measured on
Hype: 3 nodes, Open MPI 4.1 over Gigabit Ethernet (job 845277).

## Build, run, test

```sh
source .mpi/bin/activate                     # local checkout only
make mpi-opt-5                               # mpi-opt-5/build/grid_cut_mpi_opt5
mpiexec -n 4 mpi-opt-5/build/grid_cut_mpi_opt5 instances/noise-128x96-s17.grid
make mpi-opt-5-test                          # 571 results checked by harness.py
```

On Hype:

```sh
srun -p hype --mpi=pmix_v4 --nodes=2 --ntasks=40 mpi-opt-5/build/grid_cut_mpi_opt5 INSTANCE
```

With `GRID_CUT_STATS=1`, a line `transport pml ob1 collect_window 4
finish_linger_ms 500` shows the settings of a run.

## 1. Shared memory inside a node

**What was wrong.** Open MPI on Hype chooses its transport by priority:
- the `cm` PML with the `ofi` MTL (libfabric's provider on the Ethernet card)
  has priority 25;
- `ob1`, which uses shared memory (`vader`) inside a node and TCP between
  nodes, has 20.

With `cm`, no BTL runs at all, so even two ranks of one node exchange
messages through the network stack. One label round (an exchange with the
neighbours and an allreduce, no work) took:

| Ranks | Open MPI's choice (`cm`) | `ob1` forced |
|---|---|---|
| 2 on one node | 22 µs | 1.4 µs |
| 20 on one node | 103–140 µs | 6–8 µs |
| 60 on 3 nodes | 350–367 µs | 298–311 µs |

**The change.** Before `MPI_Init`, the program sets `OMPI_MCA_pml=ob1` and
`OMPI_MCA_btl=self,vader,tcp`, unless the environment already set them
(`choose_transport()` in `src/main.cpp`). Open MPI reads these variables
during `MPI_Init`. Other MPI libraries ignore them.
`GRID_CUT_TRANSPORT=default` leaves the choice to Open MPI, for comparison.

**What to expect.** Little, on its own. On one node the label rounds were
only about 5 % of `opt2`'s time: 3–4 % faster at 1x20, 2–9 % at 2x40, nothing
at 3x60. It matters more when rounds are short, and it is the right setting
in any case.

## 2. Ranks of other nodes send their results a few at a time

**What was wrong.** At the end, every rank sends its block's result to
rank 0 at the same moment. Packets from the other nodes overflowed the
switch port of rank 0's node:
- the senders retransmitted;
- rank 0's node received out of order;
- no network card dropped anything.

A lost packet then stalled the collect by about 0.2 s:

| Case | Stalled runs |
|---|---|
| 3x60, 512x512 | 4 of 30 |
| 3x60, 1000x1000 | 9 of 15 |
| 3x120 | most runs |

**The change.** Rank 0 hands out tokens: empty messages that let a rank send
(`collect()` in `src/solver.cpp`).
- Ranks of rank 0's node send at once, as before. Their blocks go through
  shared memory.
- Of the ranks on other nodes, the first 4 get a token right away, and one
  more gets one each time a block from another node has arrived.

Rank 0 waits for the blocks in a fixed order. When it waits for the i-th
block from another node, i + 4 tokens are out, so the pacing cannot
deadlock. `GRID_CUT_COLLECT_WINDOW=K` sets the window, and 0 turns pacing
off.

**What was measured** (`opt2` with the same switch):

| Senders at a time | Stalled runs, 3x60 512x512 | Median collect | 1000x1000: stalled | median solve |
|---|---|---|---|---|
| all (40) | 4 of 30 | 11 ms | 9 of 15 | 0.293 s |
| 16 | 0 of 30 | 10 ms | | |
| 4 | 0 of 30 | 11 ms | 0 of 15 | 0.098 s |
| 1 | 0 of 30 | 18 ms | 0 of 15 | 0.112 s |

At 3x120, segment 512x512 went from a median of 0.288 s to 0.084 s.

## 3. On several nodes, ranks stay 500 ms after the final barrier

**What was wrong.** Some runs on several nodes hung in the final barrier
(`finish()`). In each of the 20 hung runs out of 240 at 3x120:
- one rank on rank 0's node was still waiting in the barrier;
- every rank of the other nodes had already exited.

That a rank has completed the barrier does not mean its own last barrier
message has reached its peer. A rank that exits right away can take that
message with it. The paced collect did not help: 12 of 120 runs hung with
it, against 8 of 120 without.

**The change.** When the ranks span more than one node, every rank stays
500 ms after the barrier and keeps MPI progressing (`MPI_Iprobe` every
millisecond) before `MPI_Finalize`. `GRID_CUT_FINISH_LINGER_MS=N` sets the
time, and 0 leaves at once. With a 500 ms wait, 0 of 240 runs hung.

The wait does not count in `solve_seconds`: the result is written and the
time taken before it. A run on several nodes lasts 0.5 s longer from launch
to exit.

## Testing it

The tests pass both with the defaults and with `GRID_CUT_FAKE_NODES=3
GRID_CUT_COLLECT_WINDOW=1 GRID_CUT_FINISH_LINGER_MS=0`. The second setting
makes the program act as on 3 nodes on one machine, so every rank outside
"node 0" waits for its token.

The measurements on Hype are in `experiments/hype-final.slurm`:
- its `main` part compares `opt5` with every other version;
- its `ablation` part turns off one change at a time.
