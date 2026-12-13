// Distributed minimum cut and maximum flow on a capacitated grid.
#pragma once

#include <mpi.h>

#include <cstdint>
#include <vector>

namespace gridcut {

constexpr int input_fields = 4;   // A B R D
constexpr int result_fields = 5;  // side fs ft fr fd

struct Statistics {
    int columns = 0, rows = 0;  // blocks of the process layout
    int sweeps[2] = {0, 0};     // discharge sweeps of the two phases
    int relabel_rounds = 0;
};

struct Result {
    std::int64_t value = 0;
    std::vector<std::int32_t> cells;  // result_fields per cell, in input order
    Statistics statistics;
};

// Collective over comm. Rank 0 supplies width, height and input_fields
// capacities per cell; the other arguments are ignored elsewhere. The result is
// complete on rank 0 and empty on the other ranks.
Result solve(MPI_Comm comm, int width, int height, const std::vector<std::int32_t>& capacities);

}
