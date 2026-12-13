# Minimum source–sink cut on a capacitated grid

Implement a C++17 MPI program that computes an exact minimum source–sink cut and a feasible maximum flow for the input graph. Use the sequential implementation in `sequential/src/grid_cut.cpp` as the behavioral reference. The program must run on one or more MPI ranks, on one or more nodes, and accept every valid input for every supported rank count, including grids with fewer cells than ranks. Implement the computation in the project. External graph optimization solvers are excluded.

## Input

The executable accepts one positional argument, the path to a text file of whitespace-separated decimal integers. The first two integers are width W and height H. Both are positive and W × H is at most 1,000,000. The next W × H records are in row-major order from the upper left. Each record has four capacities in the range 0 through 1,000,000,000 inclusive.

| Field | Connection |
| --- | --- |
| A | Directed arc from the source to this cell |
| B | Directed arc from this cell to the sink |
| R | Undirected edge between this cell and its right neighbor |
| D | Undirected edge between this cell and its lower neighbor |

R must be zero in the last column. D must be zero in the last row. The source and sink are separate vertices outside the grid. There are no other connections. Reject invalid input with nonzero exit status and no result on standard output.

## Result

Produce one result on standard output. The first line is `value V`, where V is the exact minimum cut capacity as a decimal integer. Then print one line per cell in input order. Each line contains five decimal integers, `side fs ft fr fd`.

The source belongs to side 1 and the sink belongs to side 0. Each cell's side must be 0 or 1. Its contribution from terminal arcs is A on side 0 and B on side 1. Each undirected edge whose endpoints have different labels contributes its capacity once.

The values fs and ft are directed terminal flows in [0,A] and [0,B]. The signed net flows fr and fd are positive toward the right and down respectively. Their magnitudes must be at most R and D, and flows through absent edges must be zero. Flow must be conserved at every cell. Total flow leaving the source, total flow entering the sink, and the capacity of the reported cut must all equal V. Use integer arithmetic for capacities and flows. Totals can exceed the signed 32-bit range.

All implementations must return the same objective value. Distinct feasible flow and cut certificates attaining that value are valid. A single cell with capacities `7 3 0 0` has value 3 and admits the output record `1 3 3 0 0`.

## Measurement and validation

Print one `solve_seconds T` line on standard error. Measure elapsed wall time from validated input through production of the complete result. Include graph construction, communication for input distribution, computation, and collection of the certificate. Exclude process startup, file parsing, input validation, and printing.

Build the sequential executable with `make`, run its tests with `make test`, and run its benchmark with `make benchmark`. Add a separate MPI executable, build target, validation tests, and a reproducible Slurm experiment for the Hype partition. Compare implementations on identical inputs using at least five measured runs after warmup. Record raw times, means, sample standard deviations, hardware placement and configuration. Cover different grid sizes, one and multiple nodes, and different process counts. The target allocation has up to four nodes, each with two Xeon E5-2650 v3 processors, 20 physical cores, 40 logical CPUs and 128 GB DDR4.
