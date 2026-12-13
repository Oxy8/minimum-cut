# Minimum source–sink cut on a capacitated grid

Implement a C++17 MPI program that computes an exact minimum source–sink cut and a feasible maximum flow for a capacitated grid graph. The sequential program in `sequential/src/grid_cut.cpp` is the behavioral reference for input, output, error handling and timing. The MPI program must run on one or more ranks, on one or more nodes, and accept every valid input for every supported rank count, including grids with fewer cells than ranks. Implement the computation in the project. External graph optimization solvers are excluded.

## Target environment

The experiments run on Hype, a Slurm partition of the PCAD cluster. Up to four nodes are available. Each node has two Intel Xeon E5-2650 v3 processors at 2.3 GHz, 20 physical cores, 40 logical CPUs and 128 GB of DDR4 memory. PCAD blocks compilation on the login node, so builds run on compute nodes. Open MPI is available on Hype, and `srun --mpi=pmix_v4` has launched MPI programs on one and four nodes. The interconnect and the exact compiler and MPI versions have not been supplied. Document software requirements and keep launch commands adaptable to the available MPI stack and Slurm configuration.

## Input

The executable accepts one positional argument, the path to a text file of whitespace-separated decimal integers. The first two integers are width W and height H. Both are positive and W × H is at most 1,000,000. The next W × H records are in row-major order from the upper left. Each record has four capacities in the range 0 through 1,000,000,000 inclusive.

| Field | Connection |
| --- | --- |
| A | Directed arc from the source to this cell |
| B | Directed arc from this cell to the sink |
| R | Undirected edge between this cell and its right neighbor |
| D | Undirected edge between this cell and its lower neighbor |

R must be zero in the last column. D must be zero in the last row. The source and sink are separate vertices outside the grid. There are no other connections. Reject invalid input with a nonzero exit status, a message on standard error beginning with `error:`, and no result on standard output.

## Result

Produce one result on standard output. The first line is `value V`, where V is the exact minimum cut capacity as a decimal integer. Then print one line per cell in input order. Each line contains five decimal integers, `side fs ft fr fd`.

The source belongs to side 1 and the sink belongs to side 0. Each cell's side must be 0 or 1. Its contribution from terminal arcs is A on side 0 and B on side 1. Each undirected edge whose endpoints have different labels contributes its capacity once.

The values fs and ft are directed terminal flows in [0,A] and [0,B]. The signed net flows fr and fd are positive toward the right and down respectively. Their magnitudes must be at most R and D, and flows through absent edges must be zero. Flow must be conserved at every cell. Total flow leaving the source, total flow entering the sink, and the capacity of the reported cut must all equal V. Use integer arithmetic for capacities and flows. Totals can exceed the signed 32-bit range.

All implementations must return the same objective value. Distinct feasible flow and cut certificates attaining that value are valid. For a single cell with capacities `7 3 0 0`, the complete result is `value 3` followed by `1 3 3 0 0`.

## Timing

Print one `solve_seconds T` line on standard error. Measure elapsed wall time from validated input through production of the complete result. Include graph construction, communication for input distribution, computation, and collection of the certificate. Exclude process startup, file parsing, input validation, and printing.

## Reference and inputs

From the repository root, `make` builds `sequential/build/grid_cut`, `make test` runs its tests and `make benchmark` runs its benchmark. Keep these targets, the sequential source and the harness so the reference remains available for comparison.

`sequential/scripts/harness.py` checks result certificates and generates reproducible inputs from a width, a height, a seed and one of the families `segment`, `noise`, `transit` and `bottleneck`. The `instances` directory contains generated inputs from 8 × 6 to 128 × 96 cells. `harness.py generate` writes larger inputs up to the maximum size. Benchmark records include the SHA-256 of every input.

## Deliverables and validation

Add the MPI program as a separate executable with its own build target, and provide build and run commands. Check every result with the certificate checker. Cover hand-built small grids, the committed instances and generated inputs with one rank and several multi-rank configurations, including more ranks than cells. Report the process counts and configurations verified locally and identify separately those that require Hype.

Provide a reproducible Slurm experiment for the Hype partition. Compare implementations on identical inputs using at least five measured runs after warmup. Record raw times, means, sample standard deviations, compiler and MPI versions, hardware placement and configuration. Cover different grid sizes and input families, one and multiple nodes, and different process counts.

The objective is to minimize solve time while meeting the requirements above.
