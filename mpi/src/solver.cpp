// Parallel region discharge (after Delong & Boykov and Shekhovtsov & Hlavac).
//
// Every rank owns one rectangular block. A sweep has three steps:
//   1. all ranks compute exact distance labels, the number of block boundaries
//      that separate a cell from the nearest remaining target capacity;
//   2. each rank discharges its block, sending excess to targets or across a
//      boundary towards a lower label;
//   3. neighbours exchange the flow that crossed their common boundary.
// Flow only ever goes from a label to a strictly lower one across a boundary,
// so two ranks never push against each other in the same sweep.
//
// Phase 1 drains source excess into the sink arcs and yields the minimum cut.
// Phase 2 runs the same sweeps with the source flows as targets, which returns
// the stranded excess and turns the preflow into a flow.
#include "solver.hpp"

#include "region.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace gridcut {
namespace {

struct Layout {
    int columns = 1, rows = 1;
};

// Uses as many ranks as can each own a cell, then minimises the cut boundary.
Layout choose_layout(int width, int height, int ranks) {
    Layout best;
    std::int64_t best_boundary = 0;
    int best_ranks = 0;
    for (int columns = 1; columns <= std::min(width, ranks); ++columns) {
        int rows = std::min(ranks / columns, height);
        int used = columns * rows;
        std::int64_t boundary = static_cast<std::int64_t>(columns - 1) * height +
                                static_cast<std::int64_t>(rows - 1) * width;
        if (used > best_ranks || (used == best_ranks && boundary < best_boundary)) {
            best = {columns, rows};
            best_ranks = used;
            best_boundary = boundary;
        }
    }
    return best;
}

struct Block {
    int x = 0, y = 0, width = 0, height = 0;
};

Block block_of(int rank, const Layout& layout, int width, int height) {
    auto split = [](int length, int parts, int i) {
        return static_cast<int>(static_cast<std::int64_t>(length) * i / parts);
    };
    int column = rank % layout.columns, row = rank / layout.columns;
    Block block;
    block.x = split(width, layout.columns, column);
    block.y = split(height, layout.rows, row);
    block.width = split(width, layout.columns, column + 1) - block.x;
    block.height = split(height, layout.rows, row + 1) - block.y;
    return block;
}

class Exchange {
public:
    Exchange(MPI_Comm comm, const Layout& layout, const Region& region) : comm(comm) {
        int rank;
        MPI_Comm_rank(comm, &rank);
        int column = rank % layout.columns, row = rank / layout.columns;
        neighbour[LEFT] = column > 0 ? rank - 1 : MPI_PROC_NULL;
        neighbour[RIGHT] = column + 1 < layout.columns ? rank + 1 : MPI_PROC_NULL;
        neighbour[UP] = row > 0 ? rank - layout.columns : MPI_PROC_NULL;
        neighbour[DOWN] = row + 1 < layout.rows ? rank + layout.columns : MPI_PROC_NULL;
        for (int dir = 0; dir < 4; ++dir) length[dir] = region.side_length(dir);
    }

    bool exists(int dir) const { return neighbour[dir] != MPI_PROC_NULL; }

    // Sends send(dir, i) to each neighbour and passes what it sent back to
    // receive(dir, i, value), where dir is the local side facing it.
    template <class T, class Send, class Receive>
    void run(MPI_Datatype type, Send send, Receive receive) {
        std::array<std::vector<T>, 4> outgoing, incoming;
        std::array<MPI_Request, 8> requests;
        int count = 0;
        for (int dir = 0; dir < 4; ++dir) {
            if (!exists(dir)) continue;
            incoming[dir].resize(length[dir]);
            outgoing[dir].resize(length[dir]);
            MPI_Irecv(incoming[dir].data(), length[dir], type, neighbour[dir], dir ^ 1, comm, &requests[count++]);
            for (int i = 0; i < length[dir]; ++i) outgoing[dir][i] = send(dir, i);
            MPI_Isend(outgoing[dir].data(), length[dir], type, neighbour[dir], dir, comm, &requests[count++]);
        }
        MPI_Waitall(count, requests.data(), MPI_STATUSES_IGNORE);
        for (int dir = 0; dir < 4; ++dir)
            for (int i = 0; i < static_cast<int>(incoming[dir].size()); ++i) receive(dir, i, incoming[dir][i]);
    }

private:
    MPI_Comm comm;
    int neighbour[4];
    int length[4];
};

bool any_rank(MPI_Comm comm, bool local) {
    int mine = local, all = 0;
    MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_LOR, comm);
    return all != 0;
}

void relabel(MPI_Comm comm, Region& region, Exchange& exchange, Statistics& statistics) {
    region.reset_labels();
    region.propagate_labels();
    bool changed = true;
    while (changed) {
        ++statistics.relabel_rounds;
        exchange.run<std::int32_t>(
            MPI_INT32_T, [&](int dir, int i) { return region.label[region.boundary(dir, i)]; },
            [&](int dir, int i, std::int32_t label) { region.offer_ghost_label(dir, i, label); });
        changed = any_rank(comm, region.propagate_labels());
    }
}

// Runs sweeps until no excess can reach target capacity anywhere. The labels
// left behind are exact for the final residual graph.
void drain(MPI_Comm comm, Region& region, Exchange& exchange, int& sweeps, Statistics& statistics) {
    region.begin_phase();
    while (true) {
        relabel(comm, region, exchange, statistics);
        if (!any_rank(comm, region.has_active_excess())) return;
        ++sweeps;
        region.discharge();
        exchange.run<Flow>(
            MPI_INT64_T, [&](int dir, int i) { return region.outflow(dir, i); },
            [&](int dir, int i, Flow flow) {
                int u = region.boundary(dir, i);
                region.excess[u] += flow;
                region.res[dir][u] += static_cast<std::int32_t>(flow);
            });
    }
}

// Solves the block and returns result_fields numbers per owned cell.
std::vector<std::int32_t> solve_block(MPI_Comm comm, const Layout& layout, const Block& block,
                                      const std::vector<std::int32_t>& input, Statistics& statistics) {
    Region region(block.width, block.height);
    Exchange exchange(comm, layout, region);
    const int cells = block.width * block.height;
    auto field = [&](int x, int y, int k) { return input[(static_cast<std::size_t>(y) * block.width + x) * input_fields + k]; };

    for (int y = 0; y < block.height; ++y)
        for (int x = 0; x < block.width; ++x) {
            int u = region.index(x, y);
            std::int32_t right = field(x, y, 2), down = field(x, y, 3);
            region.res[RIGHT][u] = right;
            region.res[DOWN][u] = down;
            if (x + 1 < block.width) region.res[LEFT][u + 1] = right;
            if (y + 1 < block.height) region.res[UP][u + region.stride] = down;
        }
    // The capacity of a boundary edge is stored with its left or upper cell.
    exchange.run<std::int32_t>(
        MPI_INT32_T,
        [&](int dir, int i) {
            int u = region.boundary(dir, i);
            return dir == RIGHT || dir == DOWN ? region.res[dir][u] : 0;
        },
        [&](int dir, int i, std::int32_t capacity) {
            if (dir == LEFT || dir == UP) region.res[dir][region.boundary(dir, i)] = capacity;
        });

    // Flow straight from the source to the sink through one cell is settled at
    // once. Excess and target capacity beyond what the grid edges can carry are
    // dropped; the extra unit keeps such a cell on the sink side.
    std::vector<std::int32_t> direct(cells);
    std::vector<Flow> supply(cells), demand(cells);
    for (int y = 0, k = 0; y < block.height; ++y)
        for (int x = 0; x < block.width; ++x, ++k) {
            int u = region.index(x, y);
            std::int32_t a = field(x, y, 0), b = field(x, y, 1);
            direct[k] = std::min(a, b);
            Flow incident = 0;
            for (const auto& arcs : region.res) incident += arcs[u];
            supply[k] = std::min<Flow>(a - direct[k], incident);
            demand[k] = std::min<Flow>(b - direct[k], incident + 1);
            region.excess[u] = supply[k];
            region.target[u] = demand[k];
        }

    drain(comm, region, exchange, statistics.sweeps[0], statistics);

    std::vector<std::int32_t> result(static_cast<std::size_t>(cells) * result_fields);
    for (int y = 0, k = 0; y < block.height; ++y)
        for (int x = 0; x < block.width; ++x, ++k) {
            int u = region.index(x, y);
            std::int32_t* out = &result[static_cast<std::size_t>(k) * result_fields];
            out[0] = region.label[u] == unreachable;
            out[2] = static_cast<std::int32_t>(direct[k] + demand[k] - region.target[u]);
            // Excess still at its own source arc was never really sent.
            Flow unsent = std::min(region.excess[u], supply[k]);
            region.excess[u] -= unsent;
            region.target[u] = supply[k] - unsent;
        }

    drain(comm, region, exchange, statistics.sweeps[1], statistics);

    for (int y = 0, k = 0; y < block.height; ++y)
        for (int x = 0; x < block.width; ++x, ++k) {
            int u = region.index(x, y);
            if (region.excess[u] != 0) throw std::logic_error("excess left after returning flow");
            std::int32_t* out = &result[static_cast<std::size_t>(k) * result_fields];
            out[1] = static_cast<std::int32_t>(direct[k] + region.target[u]);
            out[3] = static_cast<std::int32_t>(static_cast<Flow>(field(x, y, 2)) - region.res[RIGHT][u]);
            out[4] = static_cast<std::int32_t>(static_cast<Flow>(field(x, y, 3)) - region.res[DOWN][u]);
        }
    return result;
}

// Calls visit(offset in the grid, offset in the packed buffer, row width) for
// every row of every block, in the order the packed buffer stores them.
template <class Visit>
void for_each_row(const Layout& layout, int width, int height, Visit visit) {
    std::size_t packed = 0;
    for (int rank = 0; rank < layout.columns * layout.rows; ++rank) {
        Block block = block_of(rank, layout, width, height);
        for (int y = 0; y < block.height; ++y) {
            visit(static_cast<std::size_t>(block.y + y) * width + block.x, packed, block.width);
            packed += block.width;
        }
    }
}

}

Result solve(MPI_Comm comm, int width, int height, const std::vector<std::int32_t>& capacities) {
    int rank, ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    int dimensions[2] = {width, height};
    MPI_Bcast(dimensions, 2, MPI_INT, 0, comm);
    width = dimensions[0];
    height = dimensions[1];

    Result result;
    const Layout layout = choose_layout(width, height, ranks);
    const int active = layout.columns * layout.rows;
    result.statistics.columns = layout.columns;
    result.statistics.rows = layout.rows;
    // Ranks without a cell have nothing to compute and leave here.
    MPI_Comm workers;
    MPI_Comm_split(comm, rank < active ? 0 : MPI_UNDEFINED, rank, &workers);
    if (workers == MPI_COMM_NULL) return result;

    const Block block = block_of(rank, layout, width, height);
    MPI_Datatype cell_in, cell_out;
    MPI_Type_contiguous(input_fields, MPI_INT32_T, &cell_in);
    MPI_Type_contiguous(result_fields, MPI_INT32_T, &cell_out);
    MPI_Type_commit(&cell_in);
    MPI_Type_commit(&cell_out);

    std::vector<int> counts(active), starts(active);
    for (int r = 0; r < active; ++r) {
        Block other = block_of(r, layout, width, height);
        counts[r] = other.width * other.height;
    }
    for (int r = 1; r < active; ++r) starts[r] = starts[r - 1] + counts[r - 1];

    std::vector<std::int32_t> packed;
    if (rank == 0) {
        packed.resize(capacities.size());
        for_each_row(layout, width, height, [&](std::size_t cell, std::size_t at, int length) {
            std::copy_n(&capacities[cell * input_fields], length * input_fields, &packed[at * input_fields]);
        });
    }
    std::vector<std::int32_t> input(static_cast<std::size_t>(counts[rank]) * input_fields);
    MPI_Scatterv(packed.data(), counts.data(), starts.data(), cell_in, input.data(), counts[rank], cell_in, 0, workers);

    std::vector<std::int32_t> local = solve_block(workers, layout, block, input, result.statistics);

    Flow delivered = 0;
    for (std::size_t k = 2; k < local.size(); k += result_fields) delivered += local[k];
    MPI_Reduce(&delivered, &result.value, 1, MPI_INT64_T, MPI_SUM, 0, workers);

    const std::size_t total = static_cast<std::size_t>(width) * height;
    if (rank == 0) packed.resize(total * result_fields);
    MPI_Gatherv(local.data(), counts[rank], cell_out, packed.data(), counts.data(), starts.data(), cell_out, 0, workers);
    if (rank == 0) {
        result.cells.resize(total * result_fields);
        for_each_row(layout, width, height, [&](std::size_t cell, std::size_t at, int length) {
            std::copy_n(&packed[at * result_fields], length * result_fields, &result.cells[cell * result_fields]);
        });
    }

    MPI_Type_free(&cell_in);
    MPI_Type_free(&cell_out);
    MPI_Comm_free(&workers);
    return result;
}

}
