// Distributed minimum cut and maximum flow on a capacitated grid.
#pragma once

#include <mpi.h>

#include <cstdint>
#include <string>
#include <vector>

namespace gridcut {

constexpr int input_fields = 4;   // A B R D
constexpr int result_fields = 5;  // side fs ft fr fd

// Where the ranks run. Built once at startup, before any input is read.
struct Context {
    MPI_Comm comm = MPI_COMM_NULL;
    int rank = 0, ranks = 1;
    std::vector<int> node;    // node number of every rank (0 = the node of rank 0)
    std::vector<int> socket;  // processor package of every rank, as far as it can be told
    std::vector<int> core;    // physical core a rank is bound to (package * 4096 + core id), -1 if not bound to one
    int nodes = 1;
    std::string binding;      // this rank: "pinned", "off", "launcher" or "not pinned" (placement.hpp)
    std::string cpus;         // this rank: the CPUs it may run on
    int threads = 1;          // this rank: OpenMP threads
    std::string thread_cpus;  // this rank: where each thread runs ("0,20|1,21|...")
};

// Collective over comm.
Context make_context(MPI_Comm comm);

// With GRID_CUT_STATS: rank 0 prints where every rank runs. Collective.
void report_placement(const Context& context);

// Waits for every rank without spinning (after the timed part), so that ranks
// left without a block do not slow down a working rank on the same core.
void finish(const Context& context);

struct Statistics {
    int columns = 0, rows = 0;  // blocks of the process layout
    int region_columns = 0, region_rows = 0, threads = 1;  // rank 0's regions and threads
    int sweeps[2] = {0, 0};     // discharge sweeps of the two phases
    int relabel_rounds = 0;     // label rounds across ranks (one MPI reduction each)
    std::int64_t inner_sweeps = 0, inner_rounds = 0;  // inside the rank, no MPI (slowest rank)
    int levels = 2;             // 2: two-level labels; 1: mpi-opt-3's sweeps (single node)
    double balance = 0;         // layout choice: share of terminal flow that must cross blocks
    double alignment = -1;      // layout choice: alignment of the strips considered (-1: none)
    std::vector<double> stage_max;  // per stage, slowest rank (seconds); filled with GRID_CUT_STATS
    std::vector<double> stage_sum;  // per stage, summed over ranks
    std::int64_t tree_work = 0, push_work = 0, switches = 0, global_relabels = 0, gaps = 0, augmentations = 0,
                 orphans = 0;
    std::int64_t sent_bytes = 0, received_bytes = 0;
};

struct Result {
    std::int64_t value = 0;
    std::vector<std::int32_t> cells;  // result_fields per cell, in input order
    Statistics statistics;
};

// Collective over context.comm. Rank 0 supplies width, height and
// input_fields capacities per cell; the other arguments are ignored elsewhere.
// The result is complete on rank 0 and empty on the other ranks.
Result solve(const Context& context, int width, int height, const std::vector<std::int32_t>& capacities);

extern const char* const stage_names[];
extern const int stage_count;

}  // namespace gridcut
