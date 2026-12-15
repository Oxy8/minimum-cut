# Optimized MPI grid minimum cut, with pinning (mpi-opt-2)

`mpi-opt-2` is `mpi-opt` plus one change: every rank pins itself to cores
when it starts. The algorithm, layout, block placement and data transfers
are those of `mpi-opt`; see `mpi-opt/README.md` for them. Input, output,
errors and timing are the same as in every version.

## Build, run, test

```sh
source .mpi/bin/activate                     # local checkout only
make mpi-opt-2                               # mpi-opt-2/build/grid_cut_mpi_opt2
mpiexec -n 4 mpi-opt-2/build/grid_cut_mpi_opt2 instances/noise-128x96-s17.grid
make mpi-opt-2-test                          # 571 results checked by harness.py
```

On Hype:

```sh
srun -p hype --mpi=pmix_v4 --nodes=2 --ntasks=40 mpi-opt-2/build/grid_cut_mpi_opt2 INSTANCE
```

`GRID_CUT_STATS=1` prints, besides `mpi-opt`'s statistics, one line per rank:
its node, whether it pinned itself, and its CPUs. `GRID_CUT_BIND=0` turns the
pinning off, for comparison; the program then behaves exactly like
`mpi-opt`.

Two more switches exist for `experiments/hype-explain.slurm`. Both are off
unless set, and change nothing else:
- `GRID_CUT_COLLECT_WINDOW=K`: at most K ranks send their result block to
  rank 0 at a time. Rank 0 sends a token (an empty message) to the first K
  senders, and one more each time a block arrives. This tests whether the
  0.2 s stalls of the collect stage on 4 nodes come from all ranks sending
  at once.
- `GRID_CUT_FINISH_SLEEP_MS=N`: after the final barrier, each rank waits N ms
  before `MPI_Finalize`. This tests whether the rare hangs in that barrier
  come from ranks exiting too early.

## Why

Pinning means restricting each process to specific cores. Normally the
launcher does it (`srun --cpu-bind=cores`). On Hype it does not:
- Slurm there has only the `task/cgroup` plugin, not `task/affinity`, which
  is what pins tasks;
- the smoke test showed every rank allowed on all 40 hardware threads of its
  node (`Cpus_allowed_list: 0-39`), and `--cpu-bind=verbose` printed nothing.

Unpinned, Linux decides where each rank runs, and may move it at any time:
- **Two ranks on one core.** Two ranks can share the two hardware threads of
  one core while other cores idle. The smoke test caught ranks on the same
  CPU.
- **Memory on the wrong socket.** A rank allocates its block in the memory of
  the socket it starts on. If it later moves to the other socket, every
  access to its block crosses the link between the sockets.
- **Placement-aware choices become guesses.** `mpi-opt` reads each rank's
  socket once, to give neighbouring blocks to ranks of the same socket. That
  only holds while the ranks stay put.

## What it does

At startup, before the input is read or anything is allocated
(`src/placement.hpp`, called from `make_context`):

1. The ranks of each node find each other (`MPI_Comm_split_type`) and check
   that they may all use the same CPUs. If not, the launcher has already
   pinned them, and its choice is kept.
2. Each rank reads the node's layout from `/sys/devices/system/cpu`: which
   CPUs are the hardware threads of which core, on which socket. This is
   read, not assumed. Hype numbers the second thread of core c as CPU c+20,
   while the machine used for development numbers the two threads of a core
   0–1, 2–3, and so on.
3. Rank k of the n ranks on the node pins itself:
   - with no more ranks than cores, to core k × cores / n, with both its
     hardware threads. The ranks spread evenly over both sockets, and
     neighbouring ranks, which get neighbouring blocks, sit on neighbouring
     cores;
   - with more ranks than cores, to one hardware thread. Ranks fill the
     cores in order, so ranks 2c and 2c+1 share core c, and so do their
     neighbouring blocks' data in the core's caches.

On Hype's layout this gives:

| Ranks per node | CPUs of the ranks |
|---|---|
| 2 | 0,20 and 10,30: one per socket |
| 10 | 0,20, 2,22, ..., 18,38: five per socket, every other core |
| 20 | one core each |
| 40 | 0, 20, 1, 21, ...: two per core, one hardware thread each |

`mpi-opt`'s block placement then sees each rank's real socket and core, and
these stay fixed, so neighbouring blocks really are on the same socket.
`GRID_CUT_ONE_PER_CORE=1` (see `mpi-opt/README.md`), which needs ranks bound
to cores, also works again.

## Results

Measured on the development machine: one socket, 6 cores and 12 hardware
threads. `mpi-opt` and `mpi-opt-2` took turns run by run, with 5 measured
runs each (raw data and notes in
`experiments/results/local-6cores-versions-20261213` and
`local-6cores-versions-bottleneck-20261213`).

| Gain of `opt2` over `opt` | 1000x1000 | 512x512 |
|---|---|---|
| 6 ranks (means) | segment 0.96x, noise 0.99x, transit 1.01x, bottleneck 1.00x | segment 1.19x, noise 0.99x, transit 1.06x, bottleneck 1.08x |
| 12 ranks (medians) | segment 0.99x, noise 0.93x, transit 1.03x, bottleneck 0.98x | segment 1.26x, noise 0.98x, transit 1.02x, bottleneck 1.01x |

On this machine, pinning changes little: most results are within ±5 %. The
largest loss is noise 1000x1000 with 12 ranks (0.93x, against 0.99x with
6). The machine lacks what pinning is for:
- there is one socket and one memory, so a rank that moves never ends up
  away from its memory;
- with 6 ranks on 6 cores, Linux already gives each rank its own core.

The largest gains are on the small 512x512 segment grid (1.19x with 6
ranks, 1.26x with 12).

An earlier, non-interleaved measurement had suggested a 34 % slowdown on
segment 1000x1000 with 6 ranks. The interleaved runs did not reproduce it
(0.090 s against 0.086 s).

What pinning is meant to fix exists on Hype: two sockets with separate
memory, and ranks caught sharing a CPU. `experiments/hype-versions.slurm`
measures `opt2` against `opt` there.
