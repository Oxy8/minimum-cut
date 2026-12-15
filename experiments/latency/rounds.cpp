// Cost of one label round of the MPI solvers, without the solver.
//
// gridcut::relabel (mpi-opt, mpi-opt-2, mpi-opt-3) does one round per label
// level: every rank swaps one boundary's worth of labels with its (up to) four
// neighbours in the grid of blocks (MPI_Irecv, MPI_Isend, MPI_Waitall), then
// joins a reduction of three ints (MPI_Allreduce). This program times exactly
// that with no work in between, so the time per round is the floor set by the
// network and MPI. Multiplied by a run's relabel_rounds (GRID_CUT_STATS), it
// says how much of the relabel stage is waiting for messages.
//
// Variants, each on the same grid of ranks:
//   allreduce  the reduction alone
//   exchange   the neighbour exchange alone
//   round      both, as in relabel()
//   pipelined  both, but each reduction is an MPI_Iallreduce completed one
//              round later, overlapping the next exchange. A breadth-first
//              search may stop one level late, so relabel() could do this.
// Every variant runs ROUNDS rounds REPEATS times, after a warm-up that opens
// every connection. A variant's result is its best repeat, timed on the
// slowest rank.
//
// With ROUNDS_PIN=1 every rank pins itself to one core first, spreading the
// ranks of a node evenly over its cores in socket order (as mpi-opt-2 does):
// Slurm on Hype does not bind tasks, so without it Linux may move them.
//
// Usage: rounds [ROUNDS [INTS [REPEATS]]]   (defaults 1000, 125, 3)
// INTS is the length of one boundary (125 = a 1000-cell side cut 8 ways).
// Output, from rank 0, one CSV line per variant:
//   ranks,nodes,columns,rows,ints,variant,microseconds_per_round
#include <mpi.h>

#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

enum Variant { ALLREDUCE, EXCHANGE, ROUND, PIPELINED };
const char* const variant_names[] = {"allreduce", "exchange", "round", "pipelined"};

struct Grid {
    int columns = 1, rows = 1;
    int neighbour[4] = {MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL, MPI_PROC_NULL};  // left, right, up, down
};

// Ranks fill the grid row by row, so consecutive ranks (which srun's block
// distribution puts on the same node) are left and right neighbours.
Grid make_grid(int rank, int size) {
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    Grid grid;
    grid.columns = dims[0];
    grid.rows = dims[1];
    const int x = rank % grid.columns, y = rank / grid.columns;
    if (x > 0) grid.neighbour[0] = rank - 1;
    if (x + 1 < grid.columns) grid.neighbour[1] = rank + 1;
    if (y > 0) grid.neighbour[2] = rank - grid.columns;
    if (y + 1 < grid.rows) grid.neighbour[3] = rank + grid.columns;
    return grid;
}

// What a rank sends toward direction d arrives at that neighbour from the
// opposite direction, d ^ 1; the tag is the direction of travel.
void exchange(const Grid& grid, std::vector<int> (&out)[4], std::vector<int> (&in)[4]) {
    MPI_Request requests[8];
    for (int d = 0; d < 4; ++d)
        MPI_Irecv(in[d].data(), static_cast<int>(in[d].size()), MPI_INT, grid.neighbour[d], d ^ 1, MPI_COMM_WORLD,
                  &requests[d]);
    for (int d = 0; d < 4; ++d)
        MPI_Isend(out[d].data(), static_cast<int>(out[d].size()), MPI_INT, grid.neighbour[d], d, MPI_COMM_WORLD,
                  &requests[4 + d]);
    MPI_Waitall(8, requests, MPI_STATUSES_IGNORE);
}

// Seconds per round on the slowest rank.
double run(Variant variant, int rounds, const Grid& grid, std::vector<int> (&out)[4], std::vector<int> (&in)[4]) {
    int flags[3] = {0, 0, 0}, result[3] = {0, 0, 0};
    MPI_Request pending = MPI_REQUEST_NULL;
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    for (int k = 0; k < rounds; ++k) {
        if (variant != ALLREDUCE) exchange(grid, out, in);
        if (variant == PIPELINED) {
            MPI_Wait(&pending, MPI_STATUS_IGNORE);  // the previous round's reduction
            flags[0] = k & 1;
            MPI_Iallreduce(flags, result, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD, &pending);
        } else if (variant != EXCHANGE) {
            flags[0] = k & 1;
            MPI_Allreduce(flags, result, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        }
    }
    MPI_Wait(&pending, MPI_STATUS_IGNORE);
    const double elapsed = MPI_Wtime() - start;
    double slowest = 0;
    MPI_Allreduce(&elapsed, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return slowest / rounds;
}

int topology_value(int cpu, const char* name) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + name);
    int value = 0;
    return file >> value ? value : 0;
}

// Pins local rank `index` of `count` to one CPU: the first hardware thread of
// every core in (socket, core) order, spread evenly; with more ranks than
// cores, every allowed hardware thread in that order. Returns the CPU or -1.
int pin(int index, int count) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return -1;
    std::vector<std::tuple<int, int, int>> threads;  // (socket, core, cpu)
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &allowed))
            threads.emplace_back(topology_value(cpu, "physical_package_id"), topology_value(cpu, "core_id"), cpu);
    std::sort(threads.begin(), threads.end());
    std::vector<int> cores;
    for (std::size_t k = 0; k < threads.size(); ++k)
        if (k == 0 || std::get<0>(threads[k]) != std::get<0>(threads[k - 1]) ||
            std::get<1>(threads[k]) != std::get<1>(threads[k - 1]))
            cores.push_back(std::get<2>(threads[k]));
    if (static_cast<int>(cores.size()) < count) {
        cores.clear();
        for (const auto& t : threads) cores.push_back(std::get<2>(t));
    }
    if (cores.empty()) return -1;
    const int cpu = cores[static_cast<std::size_t>(index) * cores.size() / std::max(count, 1) % cores.size()];
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    return sched_setaffinity(0, sizeof one, &one) == 0 ? cpu : -1;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 1000;
    const int ints = argc > 2 ? std::atoi(argv[2]) : 125;
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 3;
    if (rounds < 1 || ints < 1 || repeats < 1) {
        if (rank == 0) std::fprintf(stderr, "usage: rounds [ROUNDS [INTS [REPEATS]]]\n");
        MPI_Finalize();
        return 1;
    }

    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int local_rank = 0, local_size = 1, leader = 0, nodes = 0;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    if (const char* wanted = std::getenv("ROUNDS_PIN"); wanted && std::atoi(wanted) != 0) {
        int failed = pin(local_rank, local_size) < 0, failures = 0;
        MPI_Allreduce(&failed, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (rank == 0 && failures) std::fprintf(stderr, "rounds: %d ranks could not pin themselves\n", failures);
    }
    leader = local_rank == 0;
    MPI_Allreduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_free(&local);

    const Grid grid = make_grid(rank, size);
    std::vector<int> out[4], in[4];
    for (int d = 0; d < 4; ++d) {
        out[d].assign(ints, rank);
        in[d].assign(ints, 0);
    }

    for (Variant variant : {ALLREDUCE, EXCHANGE, ROUND, PIPELINED}) {
        run(variant, std::max(1, std::min(rounds, 100)), grid, out, in);  // warm-up: opens the connections
        double best = 0;
        for (int r = 0; r < repeats; ++r) {
            const double seconds = run(variant, rounds, grid, out, in);
            best = r == 0 ? seconds : std::min(best, seconds);
        }
        if (rank == 0)
            std::printf("%d,%d,%d,%d,%d,%s,%.2f\n", size, nodes, grid.columns, grid.rows, ints, variant_names[variant],
                        best * 1e6);
    }
    MPI_Finalize();
    return 0;
}
