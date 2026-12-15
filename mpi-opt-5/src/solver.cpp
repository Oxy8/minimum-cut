// Parallel region discharge (after Delong & Boykov and Shekhovtsov & Hlavac).
//
// Every rank owns one rectangular block. A sweep has four steps:
//   1. each rank drains its excess into target capacity inside its block;
//   2. all ranks compute exact distance labels, the number of block boundaries
//      that separate a cell from the nearest remaining target capacity;
//   3. each rank sends the excess it could not place into copies ("ghosts")
//      of its neighbours' boundary cells: excess labelled L into ghosts
//      labelled L - 1, then what is left into ghosts labelled L, in both
//      cases only through cells labelled L (see Region::push_to_ghosts);
//   4. neighbours exchange the flow that crossed their common boundary.
// Labels never decrease from one sweep to the next, and a phase ends when no
// excess has a label left.
//
// Phase 1 drains source excess into the sink arcs and yields the minimum cut.
// Phase 2 runs the same sweeps with the source flows as targets, which returns
// the stranded excess and turns the preflow into a flow.
//
// Changes from the AI version (mpi/src/solver.cpp):
//   - steps 1 and 3 are separate, with the labels computed in between, so
//     neighbours no longer swap excess that neither can deliver;
//   - labels are computed one level per round (breadth-first across ranks),
//     and the label search stops as soon as every cell holding excess has its
//     label, except in phase 1's last search, whose labels give the cut;
//   - the layout keeps the AI's shortest boundary, but between layouts of
//     equal boundary takes the one the terminal flow crosses least often
//     (Terminals::distance()), and strips when clearly better: source and
//     sink capacity inside each strip and the strips' own cheapest cuts
//     lining up (alignment()), as with a wall with openings;
//   - blocks go to ranks node by node and socket by socket, so most block
//     boundaries are inside a socket whatever the rank placement;
//   - rank 0 sends each block as soon as it is packed, and blocks on other
//     nodes travel as variable-length integers, both ways (distribute(),
//     collect()); results go straight to their place in the grid;
//   - the end of a phase is detected in the last label round instead of a
//     separate reduction, and exchange buffers are allocated once.
//
// Changes in mpi-opt-2 (from mpi-opt): every rank pins itself to its share of
// the node's cores at startup, before it allocates anything (placement.hpp),
// because Slurm on Hype does not bind ranks to cores.
//
// Changes in mpi-opt-5 (from mpi-opt-2), all three against what
// experiments/hype-explain.slurm found on Hype's Gigabit Ethernet:
//   - the ranks of other nodes send their results to rank 0 at most 4 at a
//     time (collect()): all at once, their packets overflowed the switch, and
//     a lost one stalled the collect by 0.2 s in up to half the runs on 3 and
//     4 nodes;
//   - on several nodes every rank stays alive, and keeps MPI progressing, for
//     500 ms after the final barrier (finish()): some runs hung there because a
//     rank of another node exited while a peer still waited for its last
//     barrier message;
//   - Open MPI uses shared memory between the ranks of a node (main.cpp,
//     choose_transport()).
//
// Environment variables for experiments (none is needed to run):
//   GRID_CUT_STATS=1       layout, sweeps, work and time per stage on stderr
//   GRID_CUT_SWEEPS=1      with GRID_CUT_STATS: CPU time per sweep
//   GRID_CUT_TRACE_FLOW=1  with GRID_CUT_STATS: excess left after every sweep
//   GRID_CUT_TRACE_RANKS=1 with the above: excess and target of every block
//   GRID_CUT_LAYOUT=CxR    force a layout
//   GRID_CUT_ENCODE=never|remote|always   which blocks travel encoded
//   GRID_CUT_FAKE_NODES=N  pretend to run on N nodes (traces for simulation)
//   GRID_CUT_SIDEWAYS=0    ghost pushes to lower labels only
//   GRID_CUT_TREE_BUDGET, GRID_CUT_LONG_PATH_AFTER, GRID_CUT_LONG_PATH_WORK,
//   GRID_CUT_LONG_PATH_AFTER_PUSH when the search trees give way to push-relabel
//   GRID_CUT_DEBUG_SWITCH=1  one line per tree search: work, adoption work, augmentations
//   GRID_CUT_ONE_PER_CORE=1  ranks sharing a core: only one computes
//   GRID_CUT_BIND=0        no pinning (placement.hpp), for comparison
//   GRID_CUT_COLLECT_WINDOW=K  at most K ranks of other nodes send their block
//                          to rank 0 at a time (default 4; 0: all at once)
//   GRID_CUT_FINISH_LINGER_MS=N  on several nodes, stay N ms after the final
//                          barrier (default 500; 0: leave at once)
//   GRID_CUT_TRANSPORT=default   Open MPI's own choice of transport (main.cpp)
#include "solver.hpp"

#include "placement.hpp"
#include "region.hpp"

#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

namespace gridcut {

const char* const stage_names[] = {"layout+distribute", "build", "drain", "relabel", "ghost push", "flow exchange",
                                   "collect"};
const int stage_count = 7;

namespace {

enum Stage { DISTRIBUTE, BUILD, DRAIN, RELABEL, GHOST_PUSH, FLOW_EXCHANGE, COLLECT };

double thread_seconds() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

// Wall time per stage of this rank, kept only for GRID_CUT_STATS, and the
// CPU time of the drain and the ghost push of every sweep.
class Stages {
public:
    explicit Stages(bool on) : on(on), seconds(stage_count, 0.0) {}
    template <class F>
    void time(Stage stage, F&& work) {
        if (!on) {
            work();
            return;
        }
        auto start = std::chrono::steady_clock::now();
        work();
        seconds[stage] += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    const bool on;
    std::vector<double> seconds;
    std::vector<double> sweep_drain, sweep_push;  // CPU seconds per sweep, both phases
};

int split(int length, int parts, int i) { return static_cast<int>(static_cast<std::int64_t>(length) * i / parts); }

struct Layout {
    int columns = 1, rows = 1;
    double balance = 0;     // share of terminal flow that must cross blocks
    double alignment = -1;  // of the strips considered, if any (see alignment())
};

struct Block {
    int x = 0, y = 0, width = 0, height = 0;
};

Block block_of(int index, const Layout& layout, int width, int height) {
    int column = index % layout.columns, row = index / layout.columns;
    Block block;
    block.x = split(width, layout.columns, column);
    block.y = split(height, layout.rows, row);
    block.width = split(width, layout.columns, column + 1) - block.x;
    block.height = split(height, layout.rows, row + 1) - block.y;
    return block;
}

// Source and sink capacity summed on a coarse grid of bins, as 2-D prefix
// sums, to estimate for any layout how much terminal flow cannot be matched
// inside its own block.
class Terminals {
public:
    Terminals(int width, int height, const std::vector<std::int32_t>& capacities)
        : width(width), height(height) {
        step_x = (width + 511) / 512;
        step_y = (height + 511) / 512;
        bins_x = (width + step_x - 1) / step_x;
        bins_y = (height + step_y - 1) / step_y;
        source.assign(static_cast<std::size_t>(bins_x + 1) * (bins_y + 1), 0);
        sink.assign(source.size(), 0);
        // Rows are sampled; the estimate only has to rank layouts.
        const int sample = std::max(1, height / 256);
        for (int y = 0; y < height; y += sample) {
            const std::int32_t* row = &capacities[static_cast<std::size_t>(y) * width * input_fields];
            std::int64_t* s = &source[at(0, y / step_y + 1)];
            std::int64_t* t = &sink[at(0, y / step_y + 1)];
            for (int x = 0; x < width; ++x) {
                std::int64_t surplus = static_cast<std::int64_t>(row[x * input_fields]) - row[x * input_fields + 1];
                if (surplus > 0) s[x / step_x + 1] += surplus;
                else t[x / step_x + 1] -= surplus;
            }
        }
        for (int by = 1; by <= bins_y; ++by)
            for (int bx = 1; bx <= bins_x; ++bx) {
                std::size_t k = at(bx, by);
                source[k] += source[k - 1] + source[k - bins_x - 1] - source[k - bins_x - 2];
                sink[k] += sink[k - 1] + sink[k - bins_x - 1] - sink[k - bins_x - 2];
            }
    }

    // Share of the matchable terminal flow that has to cross block boundaries.
    double crossing(const Layout& layout) const {
        std::int64_t total = std::min(sum(source, 0, 0, bins_x, bins_y), sum(sink, 0, 0, bins_x, bins_y));
        if (total == 0) return 0.0;
        std::int64_t local = 0;
        for (int index = 0; index < layout.columns * layout.rows; ++index) {
            Block b = block_of(index, layout, width, height);
            int x0 = bin(b.x, step_x, bins_x), x1 = bin(b.x + b.width, step_x, bins_x);
            int y0 = bin(b.y, step_y, bins_y), y1 = bin(b.y + b.height, step_y, bins_y);
            local += std::min(sum(source, x0, y0, x1, y1), sum(sink, x0, y0, x1, y1));
        }
        return static_cast<double>(total - std::min(local, total)) / static_cast<double>(total);
    }

    // Block boundaries the terminal flow has to cross, per unit of flow, at
    // least: along each axis, source and sink capacity, each scaled to a total
    // of one, are two distributions, and a boundary is crossed by the
    // difference of their shares on one side of it (the transport distance in
    // one dimension). Source on the left and sink on the right: one per
    // column boundary; terminals mixed everywhere: close to zero.
    double distance(const Layout& layout) const {
        const double s = static_cast<double>(sum(source, 0, 0, bins_x, bins_y));
        const double t = static_cast<double>(sum(sink, 0, 0, bins_x, bins_y));
        if (s == 0 || t == 0) return 0.0;
        double crossed = 0;
        for (int c = 1; c < layout.columns; ++c) {
            int bx = bin(split(width, layout.columns, c), step_x, bins_x);
            crossed += std::abs(sum(source, 0, 0, bx, bins_y) / s - sum(sink, 0, 0, bx, bins_y) / t);
        }
        for (int r = 1; r < layout.rows; ++r) {
            int by = bin(split(height, layout.rows, r), step_y, bins_y);
            crossed += std::abs(sum(source, 0, 0, bins_x, by) / s - sum(sink, 0, 0, bins_x, by) / t);
        }
        return crossed;
    }

private:
    std::size_t at(int bx, int by) const { return static_cast<std::size_t>(by) * (bins_x + 1) + bx; }
    static int bin(int coordinate, int step, int bins) {
        return std::min(bins, (coordinate + step / 2) / step);
    }
    std::int64_t sum(const std::vector<std::int64_t>& p, int x0, int y0, int x1, int y1) const {
        if (x1 <= x0 || y1 <= y0) return 0;
        return p[at(x1, y1)] - p[at(x0, y1)] - p[at(x1, y0)] + p[at(x0, y0)];
    }

    int width, height, step_x, step_y, bins_x, bins_y;
    std::vector<std::int64_t> source, sink;
};

// How well the strips' own minimum cuts line up: the cheapest straight cut
// across each strip (a column of right arcs for horizontal strips, a row of
// down arcs for vertical ones), summed over the strips, divided by the
// cheapest straight cut across the whole grid. Near 1, the cuts of the strips
// together cut the grid, so every strip can solve its part almost alone (a
// wall with a few openings). Well below 1, a strip cuts cheaper where its
// neighbours do not, so flow has to spread between strips, crossing a strip
// boundary per strip on its way (random capacities: about 0.5 for 80 strips
// of a 1000 x 1000 grid).
double alignment(const Layout& strips, int width, int height, const std::vector<std::int32_t>& capacities) {
    const bool horizontal = strips.columns == 1;
    const int parts = horizontal ? strips.rows : strips.columns;
    const int cuts = horizontal ? width - 1 : height - 1;
    if (cuts <= 0) return 0.0;
    std::vector<int> part_of(horizontal ? height : width);
    for (int part = 0; part < parts; ++part) {
        const int length = horizontal ? height : width;
        for (int i = split(length, parts, part); i < split(length, parts, part + 1); ++i) part_of[i] = part;
    }
    std::vector<std::int64_t> cut(static_cast<std::size_t>(parts) * cuts, 0);
    for (int y = 0; y < height; ++y) {
        const std::int32_t* row = &capacities[static_cast<std::size_t>(y) * width * input_fields];
        if (horizontal) {
            std::int64_t* c = &cut[static_cast<std::size_t>(part_of[y]) * cuts];
            for (int x = 0; x < cuts; ++x) c[x] += row[x * input_fields + 2];
        } else if (y < cuts) {
            for (int x = 0; x < width; ++x)
                cut[static_cast<std::size_t>(part_of[x]) * cuts + y] += row[x * input_fields + 3];
        }
    }
    std::int64_t strip_sum = 0;
    for (int part = 0; part < parts; ++part)
        strip_sum += *std::min_element(&cut[static_cast<std::size_t>(part) * cuts],
                                       &cut[static_cast<std::size_t>(part + 1) * cuts]);
    std::int64_t whole = -1;
    for (int i = 0; i < cuts; ++i) {
        std::int64_t total = 0;
        for (int part = 0; part < parts; ++part) total += cut[static_cast<std::size_t>(part) * cuts + i];
        if (whole < 0 || total < whole) whole = total;
    }
    return whole == 0 ? 1.0 : static_cast<double>(strip_sum) / static_cast<double>(whole);
}

// Uses as many ranks as can each own a cell. Among those layouts, takes the
// shortest internal boundary, like the AI version. Between layouts with the
// same boundary (5 x 2 and 2 x 5), the AI takes fewer columns; here the one
// whose boundaries the terminal flow crosses least often (distance()) goes
// first: source on the left and sink on the right want few columns (transit,
// 10 ranks: 2 x 5 rather than 5 x 2, 1.6 s instead of 2.1 s on the model of
// Hype). Without such a direction, fewer columns, as the AI version: which
// orientation is faster then depends on the instance and the rank count
// (noise, 6 ranks: 3 x 2 took 12 sweeps and 2 x 3 took 19 on 1000 x 1000, but
// 2 x 3 was faster on 512 x 512), and keeping the AI's layout leaves the
// comparison to the code. Strips replace that choice when clearly better: when
// the source and sink capacity lie in different blocks of that layout but
// inside the same strip, and the strips' cuts line up (alignment), each strip
// solves its part with little help. Thin strips are otherwise a poor choice:
// their long boundaries take many sweeps and label rounds when flow must
// spread across them.
Layout choose_layout(int width, int height, int ranks, const std::vector<std::int32_t>& capacities) {
    std::vector<Layout> candidates;
    int most = 0;
    for (int columns = 1; columns <= std::min(width, ranks); ++columns) {
        int rows = std::min(ranks / columns, height);
        most = std::max(most, columns * rows);
        candidates.push_back({columns, rows, 0, -1});
    }
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [&](const Layout& l) { return l.columns * l.rows != most; }),
                     candidates.end());
    auto boundary = [&](const Layout& l) {
        return static_cast<std::int64_t>(l.columns - 1) * height + static_cast<std::int64_t>(l.rows - 1) * width;
    };
    if (candidates.size() == 1) return candidates[0];

    Terminals terminals(width, height, capacities);
    std::int64_t shortest = boundary(candidates[0]);
    for (const Layout& l : candidates) shortest = std::min(shortest, boundary(l));
    std::vector<Layout> tied;
    std::vector<double> distances;
    for (const Layout& l : candidates)
        if (boundary(l) == shortest) {
            tied.push_back(l);
            distances.push_back(terminals.distance(l));
        }
    const double least = *std::min_element(distances.begin(), distances.end());
    constexpr double same_distance = 0.05;
    std::size_t first = 0;  // candidates come in order of columns: fewest first
    while (distances[first] > least + same_distance) ++first;
    Layout best = tied[first];

    constexpr double local = 0.05, apart = 0.25, aligned = 0.95;
    best.balance = terminals.crossing(best);
    for (Layout strips : candidates) {
        if ((strips.columns != 1 && strips.rows != 1) || (strips.columns == best.columns && strips.rows == best.rows))
            continue;
        strips.balance = terminals.crossing(strips);
        if (strips.balance > local || best.balance < strips.balance + apart) continue;
        strips.alignment = alignment(strips, width, height, capacities);
        if (strips.alignment >= aligned) return strips;
        best.alignment = std::max(best.alignment, strips.alignment);  // reported: the strips were rejected
    }
    return best;
}

// Ranks in the order they receive blocks (row-major): rank 0 first, then node
// by node and socket by socket, so neighbouring blocks share a node and
// usually a socket.
std::vector<int> block_owners(const Context& context, const std::vector<char>& computing) {
    std::vector<int> order;
    for (int r = 0; r < context.ranks; ++r)
        if (computing[r]) order.push_back(r);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        auto key = [&](int r) { return std::array<int, 3>{context.node[r], r == 0 ? -1 : context.socket[r], r}; };
        return key(a) < key(b);
    });
    return order;
}

class Exchange {
public:
    Exchange(MPI_Comm comm, const Layout& layout, int block, const Region& region) : comm(comm) {
        int column = block % layout.columns, row = block / layout.columns;
        neighbour[LEFT] = column > 0 ? block - 1 : MPI_PROC_NULL;
        neighbour[RIGHT] = column + 1 < layout.columns ? block + 1 : MPI_PROC_NULL;
        neighbour[UP] = row > 0 ? block - layout.columns : MPI_PROC_NULL;
        neighbour[DOWN] = row + 1 < layout.rows ? block + layout.columns : MPI_PROC_NULL;
        for (int dir = 0; dir < 4; ++dir) {
            length[dir] = region.side_length(dir);
            if (!exists(dir)) continue;
            out32[dir].resize(length[dir]);
            in32[dir].resize(length[dir]);
            out64[dir].resize(length[dir]);
            in64[dir].resize(length[dir]);
        }
    }

    bool exists(int dir) const { return neighbour[dir] != MPI_PROC_NULL; }

    // Sends send(dir, i) to each neighbour and passes what it sent back to
    // receive(dir, i, value), where dir is the local side facing it.
    template <class T, class Send, class Receive>
    void run(Send send, Receive receive) {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "32- or 64-bit values");
        auto& outgoing = buffers<T>(true);
        auto& incoming = buffers<T>(false);
        MPI_Datatype type = sizeof(T) == 4 ? MPI_INT32_T : MPI_INT64_T;
        MPI_Request requests[8];
        int count = 0;
        for (int dir = 0; dir < 4; ++dir) {
            if (!exists(dir)) continue;
            MPI_Irecv(incoming[dir].data(), length[dir], type, neighbour[dir], dir ^ 1, comm, &requests[count++]);
        }
        for (int dir = 0; dir < 4; ++dir) {
            if (!exists(dir)) continue;
            for (int i = 0; i < length[dir]; ++i) outgoing[dir][i] = send(dir, i);
            MPI_Isend(outgoing[dir].data(), length[dir], type, neighbour[dir], dir, comm, &requests[count++]);
        }
        MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
        for (int dir = 0; dir < 4; ++dir) {
            if (!exists(dir)) continue;
            for (int i = 0; i < length[dir]; ++i) receive(dir, i, incoming[dir][i]);
        }
    }

private:
    template <class T>
    std::array<std::vector<T>, 4>& buffers(bool outgoing) {
        if constexpr (sizeof(T) == 4) return outgoing ? out32 : in32;
        else return outgoing ? out64 : in64;
    }

    MPI_Comm comm;
    int neighbour[4];
    int length[4];
    std::array<std::vector<std::int32_t>, 4> out32, in32;
    std::array<std::vector<std::int64_t>, 4> out64, in64;
};

// Labels for the current residual graph, breadth-first across all ranks. Returns
// whether any excess can still reach target capacity somewhere. The search
// stops as soon as every cell holding excess has its label; it runs to the end
// (exact labels everywhere, as the cut needs) whenever it returns false.
// Only when may_skip is set (the flow-return phase, whose labels are not used
// afterwards) does it return false at once if no rank holds excess.
// One reduction per level carries all three conditions.
bool relabel(MPI_Comm comm, Region& region, Exchange& exchange, Statistics& statistics, bool may_skip) {
    region.start_labels();
    for (std::int32_t level = 0;; ++level) {
        ++statistics.relabel_rounds;
        region.expand(level);
        exchange.run<std::int32_t>(
            [&](int dir, int i) { return region.label[region.boundary(dir, i)]; },
            [&](int dir, int i, std::int32_t value) { region.offer_ghost_label(dir, i, value, level); });
        int flags[3] = {region.has_seeds(), region.any_labelled_holder(), region.any_unlabelled_holder()};
        MPI_Allreduce(MPI_IN_PLACE, flags, 3, MPI_INT, MPI_MAX, comm);
        if (may_skip && !flags[1] && !flags[2]) return false;
        if (!flags[0]) return flags[1] != 0;
        if (flags[1] && !flags[2]) {
            region.mark_pending();
            return true;
        }
    }
}

// Runs sweeps until no excess can reach target capacity anywhere. The labels
// left behind are exact for the final residual graph.
void drain(MPI_Comm comm, Region& region, Exchange& exchange, int& sweeps, Statistics& statistics, Stages& stages,
           bool returning) {
    region.begin_phase();
    for (int sweep = 0;; ++sweep) {
        double cpu = stages.on ? thread_seconds() : 0.0;
        stages.time(DRAIN, [&] { region.drain_local(); });
        if (stages.on) stages.sweep_drain.push_back(thread_seconds() - cpu);
        if (stages.on && std::getenv("GRID_CUT_TRACE_FLOW")) {
            // Diagnostics: target capacity and excess left, summed over ranks,
            // and how many ranks still hold excess.
            Flow mine[3] = {0, 0, 0};
            for (int y = 0; y < region.height; ++y)
                for (int u = region.index(0, y), end = u + region.width; u < end; ++u) {
                    mine[0] += region.target[u];
                    mine[1] += region.excess[u];
                }
            mine[2] = mine[1] > 0;
            Flow total[3] = {0, 0, 0};
            MPI_Reduce(mine, total, 3, MPI_INT64_T, MPI_SUM, 0, comm);
            int rank;
            MPI_Comm_rank(comm, &rank);
            if (rank == 0)
                std::fprintf(stderr, "%s sweep %d remaining target %lld excess %lld on %lld ranks\n",
                             returning ? "return" : "drain", sweep, static_cast<long long>(total[0]),
                             static_cast<long long>(total[1]), static_cast<long long>(total[2]));
            if (std::getenv("GRID_CUT_TRACE_RANKS")) {
                // Excess and remaining target capacity of every block, in block order.
                int size;
                MPI_Comm_size(comm, &size);
                std::vector<Flow> every(2 * static_cast<std::size_t>(size));
                Flow two[2] = {mine[1], mine[0]};
                MPI_Gather(two, 2, MPI_INT64_T, every.data(), 2, MPI_INT64_T, 0, comm);
                if (rank == 0) {
                    std::string line;
                    for (int r = 0; r < size; ++r)
                        if (every[2 * r] > 0 || every[2 * r + 1] > 0)
                            line += " " + std::to_string(r) + ":" + std::to_string(every[2 * r]) + "/" +
                                    std::to_string(every[2 * r + 1]);
                    std::fprintf(stderr, "  blocks excess/target:%s\n", line.c_str());
                }
            }
        }
        bool active = false;
        stages.time(RELABEL, [&] { active = relabel(comm, region, exchange, statistics, returning); });
        if (!active) {
            if (stages.on) stages.sweep_push.push_back(0.0);
            return;
        }
        ++sweeps;
        cpu = stages.on ? thread_seconds() : 0.0;
        stages.time(GHOST_PUSH, [&] { region.push_to_ghosts(); });
        if (stages.on) stages.sweep_push.push_back(thread_seconds() - cpu);
        stages.time(FLOW_EXCHANGE, [&] {
            exchange.run<Flow>([&](int dir, int i) { return region.outflow(dir, i); },
                               [&](int dir, int i, Flow flow) { region.receive(dir, i, flow); });
        });
    }
}

// Solves the block and returns result_fields numbers per owned cell.
std::vector<std::int32_t> solve_block(MPI_Comm comm, const Layout& layout, int index, const Block& block,
                                      const std::vector<std::int32_t>& input, Statistics& statistics,
                                      Stages& stages) {
    Region region(block.width, block.height);
    if (const char* budget = std::getenv("GRID_CUT_TREE_BUDGET")) region.tree_budget_per_cell = std::atoll(budget);
    if (const char* after = std::getenv("GRID_CUT_LONG_PATH_AFTER")) region.long_path_after_per_cell = std::atoll(after);
    if (const char* work = std::getenv("GRID_CUT_LONG_PATH_WORK")) region.long_path_work = std::atoll(work);
    if (const char* after = std::getenv("GRID_CUT_LONG_PATH_AFTER_PUSH"))
        region.long_path_after_per_cell_push = std::atoll(after);
    if (const char* sideways = std::getenv("GRID_CUT_SIDEWAYS")) region.allow_sideways = std::atoi(sideways) != 0;
    region.debug_switch = std::getenv("GRID_CUT_DEBUG_SWITCH") != nullptr;
    Exchange exchange(comm, layout, index, region);
    const int cells = block.width * block.height;
    auto field = [&](int x, int y, int k) {
        return input[(static_cast<std::size_t>(y) * block.width + x) * input_fields + k];
    };
    std::vector<std::int32_t> direct(cells);
    std::vector<Flow> supply(cells), demand(cells);

    stages.time(BUILD, [&] {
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
            [&](int dir, int i) {
                int u = region.boundary(dir, i);
                return dir == RIGHT || dir == DOWN ? region.res[dir][u] : 0;
            },
            [&](int dir, int i, std::int32_t capacity) {
                if (dir == LEFT || dir == UP) region.res[dir][region.boundary(dir, i)] = capacity;
            });

        // Flow straight from the source to the sink through one cell is settled
        // at once. Excess and target capacity beyond what the grid edges can
        // carry are dropped; the extra unit keeps such a cell on the sink side.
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
    });

    drain(comm, region, exchange, statistics.sweeps[0], statistics, stages, false);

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

    drain(comm, region, exchange, statistics.sweeps[1], statistics, stages, true);

    for (int y = 0, k = 0; y < block.height; ++y)
        for (int x = 0; x < block.width; ++x, ++k) {
            int u = region.index(x, y);
            if (region.excess[u] != 0) throw std::logic_error("excess left after returning flow");
            std::int32_t* out = &result[static_cast<std::size_t>(k) * result_fields];
            out[1] = static_cast<std::int32_t>(direct[k] + region.target[u]);
            out[3] = static_cast<std::int32_t>(static_cast<Flow>(field(x, y, 2)) - region.res[RIGHT][u]);
            out[4] = static_cast<std::int32_t>(static_cast<Flow>(field(x, y, 3)) - region.res[DOWN][u]);
        }
    const EngineStatistics& e = region.stats;
    statistics.tree_work = e.tree_work;
    statistics.push_work = e.push_work;
    statistics.switches = e.switches;
    statistics.global_relabels = e.global_relabels;
    statistics.gaps = e.gaps;
    statistics.augmentations = e.augmentations;
    statistics.orphans = e.orphans;
    return result;
}

// ---- input and result transfer ---------------------------------------------
//
// Rank 0 holds the whole input and must hold the whole result. Blocks owned by
// ranks on other nodes travel as variable-length integers: 7 bits per byte,
// low bits first, the high bit set when another byte follows. Capacities and
// flows are mostly small, so a cell's 4 capacities take 4 to 8 bytes instead
// of 16 and its 5 results 4 to 8 bytes instead of 20; the network, not the
// encoding, is the slow part between nodes. Blocks on rank 0's own node go as
// plain integers through shared memory, where copying is cheaper than coding.

constexpr int input_tag = 101, result_tag = 102, token_tag = 103;

// How many ranks of other nodes may send their result block to rank 0 at the
// same time (GRID_CUT_COLLECT_WINDOW, default 4; 0 means all of them). At 3x60
// on Hype, 40 senders at once stalled 4 of 30 runs by 0.2 s and 9 of 15 on a
// 1000x1000 grid; at most 1, 4 or 16 at a time stalled none (median collect
// 19, 11 and 10 ms on 512x512; 49 and 36 ms for 1 and 4 on 1000x1000).
int collect_window() {
    const char* window = std::getenv("GRID_CUT_COLLECT_WINDOW");
    return window ? std::max(0, std::atoi(window)) : 4;
}

// How long every rank stays after the final barrier when the ranks span
// several nodes (GRID_CUT_FINISH_LINGER_MS, default 500 ms; 0 to leave at
// once). Measured at 3x120 on Hype: 20 of 240 runs hung without it, 0 of 240
// with a 500 ms wait.
int finish_linger_ms() {
    const char* linger = std::getenv("GRID_CUT_FINISH_LINGER_MS");
    return linger ? std::max(0, std::atoi(linger)) : 500;
}
constexpr std::size_t max_bytes_per_cell = 20;  // 4 or 5 values of at most 5 bytes

inline std::uint8_t* put(std::uint8_t* out, std::uint32_t value) {
    while (value >= 0x80) {
        *out++ = static_cast<std::uint8_t>(value | 0x80);
        value >>= 7;
    }
    *out++ = static_cast<std::uint8_t>(value);
    return out;
}

inline const std::uint8_t* get(const std::uint8_t* in, std::uint32_t& value) {
    std::uint32_t byte = *in++;
    value = byte & 0x7f;
    for (int shift = 7; byte >= 0x80; shift += 7) {
        byte = *in++;
        value |= (byte & 0x7f) << shift;
    }
    return in;
}

inline std::uint32_t zigzag(std::int32_t v) {
    return (static_cast<std::uint32_t>(v) << 1) ^ static_cast<std::uint32_t>(v >> 31);
}
inline std::int32_t unzigzag(std::uint32_t u) {
    return static_cast<std::int32_t>(u >> 1) ^ -static_cast<std::int32_t>(u & 1);
}

// The rows of block b in a grid-ordered array with `fields` values per cell.
template <class T>
T* row_of(T* grid, int width, const Block& b, int fields, int y) {
    return grid + (static_cast<std::size_t>(b.y + y) * width + b.x) * fields;
}

// Which blocks travel encoded: GRID_CUT_ENCODE=never|remote|always, default
// remote (blocks owned by a rank on another node than rank 0).
std::vector<char> encoded_blocks(const Context& context, const std::vector<int>& owners, int active) {
    std::string mode = std::getenv("GRID_CUT_ENCODE") ? std::getenv("GRID_CUT_ENCODE") : "remote";
    std::vector<char> encoded(active, 0);
    for (int k = 1; k < active; ++k)
        encoded[k] = mode == "always" || (mode == "remote" && context.node[owners[k]] != context.node[0]);
    return encoded;
}

// Blocks owned by a rank on another node than rank 0: their results reach
// rank 0 through the network, paced by collect().
std::vector<char> remote_blocks(const Context& context, const std::vector<int>& owners, int active) {
    std::vector<char> remote(active, 0);
    for (int k = 1; k < active; ++k) remote[k] = context.node[owners[k]] != context.node[0];
    return remote;
}

// Rank 0 sends every block as soon as it is ready, the encoded ones (other
// nodes) first so that their network transfers overlap the rest of the work.
void distribute(MPI_Comm workers, const Layout& layout, int width, int height, int index,
                const std::vector<char>& encoded, const std::vector<std::int32_t>& capacities,
                std::vector<std::int32_t>& input) {
    const int active = layout.columns * layout.rows;
    const Block mine = block_of(index, layout, width, height);
    const std::size_t cells = static_cast<std::size_t>(mine.width) * mine.height;
    if (index != 0) {
        if (encoded[index]) {
            std::unique_ptr<std::uint8_t[]> bytes(new std::uint8_t[cells * max_bytes_per_cell]);
            MPI_Recv(bytes.get(), static_cast<int>(cells * max_bytes_per_cell), MPI_BYTE, 0, input_tag, workers,
                     MPI_STATUS_IGNORE);
            const std::uint8_t* in = bytes.get();
            for (std::size_t k = 0; k < cells * input_fields; ++k) {
                std::uint32_t value;
                in = get(in, value);
                input[k] = static_cast<std::int32_t>(value);
            }
        } else {
            MPI_Recv(input.data(), static_cast<int>(cells * input_fields), MPI_INT32_T, 0, input_tag, workers,
                     MPI_STATUS_IGNORE);
        }
        return;
    }
    const std::size_t total = static_cast<std::size_t>(width) * height;
    std::unique_ptr<std::uint8_t[]> bytes(new std::uint8_t[total * max_bytes_per_cell]);
    std::unique_ptr<std::int32_t[]> plain(new std::int32_t[total * input_fields]);
    std::size_t byte_at = 0, plain_at = 0;
    std::vector<MPI_Request> requests;
    requests.reserve(active);
    for (int pass = 0; pass < 2; ++pass)
        for (int k = 1; k < active; ++k) {
            if (encoded[k] != (pass == 0)) continue;
            const Block b = block_of(k, layout, width, height);
            requests.emplace_back();
            if (encoded[k]) {
                std::uint8_t* start = bytes.get() + byte_at;
                std::uint8_t* out = start;
                for (int y = 0; y < b.height; ++y) {
                    const std::int32_t* row = row_of(capacities.data(), width, b, input_fields, y);
                    for (int v = 0; v < b.width * input_fields; ++v) out = put(out, static_cast<std::uint32_t>(row[v]));
                }
                MPI_Isend(start, static_cast<int>(out - start), MPI_BYTE, k, input_tag, workers, &requests.back());
                byte_at += static_cast<std::size_t>(out - start);
            } else {
                std::int32_t* start = plain.get() + plain_at;
                for (int y = 0; y < b.height; ++y)
                    std::copy_n(row_of(capacities.data(), width, b, input_fields, y), b.width * input_fields,
                                start + static_cast<std::size_t>(y) * b.width * input_fields);
                const std::size_t count = static_cast<std::size_t>(b.width) * b.height * input_fields;
                MPI_Isend(start, static_cast<int>(count), MPI_INT32_T, k, input_tag, workers, &requests.back());
                plain_at += count;
            }
        }
    for (int y = 0; y < mine.height; ++y)
        std::copy_n(row_of(capacities.data(), width, mine, input_fields, y), mine.width * input_fields,
                    &input[static_cast<std::size_t>(y) * mine.width * input_fields]);
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
}

// Every rank sends its results to rank 0, which places each block in the
// grid-ordered result as it arrives: the blocks of its own node first. The
// ranks of other nodes send only when rank 0 lets them, with a token (an empty
// message): the first `window` of them at once, then one more each time a
// block from another node has arrived. Rank 0 waits for the blocks in a fixed
// order, and when it waits for the i-th block of another node, i + window
// tokens are out, so the pacing cannot deadlock.
void collect(MPI_Comm workers, const Layout& layout, int width, int height, int index,
             const std::vector<char>& encoded, const std::vector<char>& remote,
             const std::vector<std::int32_t>& local, Result& result) {
    const int active = layout.columns * layout.rows;
    const Block mine = block_of(index, layout, width, height);
    const std::size_t cells = static_cast<std::size_t>(mine.width) * mine.height;
    const int window = collect_window();
    if (index != 0) {
        if (window > 0 && remote[index]) MPI_Recv(nullptr, 0, MPI_BYTE, 0, token_tag, workers, MPI_STATUS_IGNORE);
        if (encoded[index]) {
            std::unique_ptr<std::uint8_t[]> bytes(new std::uint8_t[cells * max_bytes_per_cell]);
            std::uint8_t* out = bytes.get();
            for (std::size_t c = 0; c < cells; ++c) {
                const std::int32_t* r = &local[c * result_fields];
                out = put(out, (static_cast<std::uint32_t>(r[1]) << 1) | static_cast<std::uint32_t>(r[0]));
                out = put(out, static_cast<std::uint32_t>(r[2]));
                out = put(out, zigzag(r[3]));
                out = put(out, zigzag(r[4]));
            }
            MPI_Send(bytes.get(), static_cast<int>(out - bytes.get()), MPI_BYTE, 0, result_tag, workers);
        } else {
            MPI_Send(local.data(), static_cast<int>(cells * result_fields), MPI_INT32_T, 0, result_tag, workers);
        }
        return;
    }
    const std::size_t total = static_cast<std::size_t>(width) * height;
    result.cells.resize(total * result_fields);
    std::unique_ptr<std::uint8_t[]> bytes(new std::uint8_t[total * max_bytes_per_cell]);
    std::unique_ptr<std::int32_t[]> plain(new std::int32_t[total * result_fields]);
    std::vector<int> order;
    std::vector<MPI_Request> requests;
    std::vector<std::size_t> at(active, 0);
    std::size_t byte_at = 0, plain_at = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (int k = 1; k < active; ++k) {
            if (encoded[k] != (pass == 1)) continue;
            const Block b = block_of(k, layout, width, height);
            const std::size_t n = static_cast<std::size_t>(b.width) * b.height;
            order.push_back(k);
            requests.emplace_back();
            if (encoded[k]) {
                at[k] = byte_at;
                MPI_Irecv(bytes.get() + byte_at, static_cast<int>(n * max_bytes_per_cell), MPI_BYTE, k, result_tag,
                          workers, &requests.back());
                byte_at += n * max_bytes_per_cell;
            } else {
                at[k] = plain_at;
                MPI_Irecv(plain.get() + plain_at, static_cast<int>(n * result_fields), MPI_INT32_T, k, result_tag,
                          workers, &requests.back());
                plain_at += n * result_fields;
            }
        }
    // The senders of other nodes, in the order their blocks are waited for;
    // the first `window` get a token now, so that their transfers overlap the
    // blocks of rank 0's own node.
    std::vector<int> paced;
    if (window > 0)
        for (int k : order)
            if (remote[k]) paced.push_back(k);
    std::size_t tokens = 0;
    while (tokens < paced.size() && tokens < static_cast<std::size_t>(window))
        MPI_Send(nullptr, 0, MPI_BYTE, paced[tokens++], token_tag, workers);
    for (int y = 0; y < mine.height; ++y)
        std::copy_n(&local[static_cast<std::size_t>(y) * mine.width * result_fields], mine.width * result_fields,
                    row_of(result.cells.data(), width, mine, result_fields, y));
    for (std::size_t j = 0; j < order.size(); ++j) {
        MPI_Wait(&requests[j], MPI_STATUS_IGNORE);
        if (remote[order[j]] && tokens < paced.size())
            MPI_Send(nullptr, 0, MPI_BYTE, paced[tokens++], token_tag, workers);
        const int k = order[j];
        const Block b = block_of(k, layout, width, height);
        if (encoded[k]) {
            const std::uint8_t* in = bytes.get() + at[k];
            for (int y = 0; y < b.height; ++y) {
                std::int32_t* r = row_of(result.cells.data(), width, b, result_fields, y);
                for (int x = 0; x < b.width; ++x, r += result_fields) {
                    std::uint32_t value;
                    in = get(in, value);
                    r[0] = static_cast<std::int32_t>(value & 1);
                    r[1] = static_cast<std::int32_t>(value >> 1);
                    in = get(in, value);
                    r[2] = static_cast<std::int32_t>(value);
                    in = get(in, value);
                    r[3] = unzigzag(value);
                    in = get(in, value);
                    r[4] = unzigzag(value);
                }
            }
        } else {
            const std::int32_t* in = plain.get() + at[k];
            for (int y = 0; y < b.height; ++y)
                std::copy_n(in + static_cast<std::size_t>(y) * b.width * result_fields, b.width * result_fields,
                            row_of(result.cells.data(), width, b, result_fields, y));
        }
    }
}

using placement::topology_value;

int package_of_this_cpu() {
    int cpu = sched_getcpu();
    return cpu < 0 ? 0 : std::max(0, topology_value(cpu, "physical_package_id"));
}

// The physical core this rank is bound to, or -1 if its affinity spans more
// than one core (or cannot be read).
int bound_core() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return -1;
    int found = -1;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        int package = topology_value(cpu, "physical_package_id"), core = topology_value(cpu, "core_id");
        if (package < 0 || core < 0) return -1;
        int id = package * 4096 + core;
        if (found >= 0 && id != found) return -1;
        found = id;
    }
    return found;
}

// Ranks that get a block: all of them. With GRID_CUT_ONE_PER_CORE=1, when
// ranks are bound to the hyperthreads of one core (e.g. 40 ranks on a node of
// 20 cores) only the lowest of them computes and the others wait without
// spinning. Measured here (12 ranks bound to 6 cores): 3 to 6 % faster on
// noise and bottleneck, but 9 % slower on transit, whose push-relabel gains
// from the second hardware thread; so it is an experiment, not the default.
std::vector<char> computing_ranks(const Context& context) {
    std::vector<char> computing(context.ranks, 1);
    if (!std::getenv("GRID_CUT_ONE_PER_CORE")) return computing;
    for (int r = 0; r < context.ranks; ++r)
        if (context.core[r] < 0) return computing;
    for (int r = 1; r < context.ranks; ++r)
        for (int q = 0; q < r && computing[r]; ++q)
            if (computing[q] && context.node[q] == context.node[r] && context.core[q] == context.core[r])
                computing[r] = 0;
    return computing;
}

void reduce_statistics(MPI_Comm comm, Statistics& s, const Stages& stages) {
    {
        // Per sweep: CPU time of the slowest rank and the mean, for drain and push.
        int n = static_cast<int>(stages.sweep_drain.size());
        std::vector<double> mine(2 * n), most(2 * n), all(2 * n);
        for (int k = 0; k < n; ++k) {
            mine[2 * k] = stages.sweep_drain[k];
            mine[2 * k + 1] = k < static_cast<int>(stages.sweep_push.size()) ? stages.sweep_push[k] : 0.0;
        }
        MPI_Reduce(mine.data(), most.data(), 2 * n, MPI_DOUBLE, MPI_MAX, 0, comm);
        MPI_Reduce(mine.data(), all.data(), 2 * n, MPI_DOUBLE, MPI_SUM, 0, comm);
        int rank, size;
        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);
        if (rank == 0 && std::getenv("GRID_CUT_SWEEPS")) {
            double path = 0, mean = 0;
            for (int k = 0; k < n; ++k) {
                path += most[2 * k] + most[2 * k + 1];
                mean += (all[2 * k] + all[2 * k + 1]) / size;
                std::fprintf(stderr, "sweep %3d drain max %.5f mean %.5f push max %.5f mean %.5f\n", k, most[2 * k],
                             all[2 * k] / size, most[2 * k + 1], all[2 * k + 1] / size);
            }
            std::fprintf(stderr, "critical path (sum of per-sweep max CPU) %.4f s, mean per rank %.4f s\n", path, mean);
        }
    }
    std::vector<double> times = stages.seconds;
    s.stage_max.assign(stage_count, 0.0);
    s.stage_sum.assign(stage_count, 0.0);
    MPI_Reduce(times.data(), s.stage_max.data(), stage_count, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(times.data(), s.stage_sum.data(), stage_count, MPI_DOUBLE, MPI_SUM, 0, comm);
    std::int64_t local[7] = {s.tree_work, s.push_work, s.switches, s.global_relabels, s.gaps, s.augmentations, s.orphans};
    std::int64_t total[7] = {0, 0, 0, 0, 0, 0, 0};
    MPI_Reduce(local, total, 7, MPI_INT64_T, MPI_SUM, 0, comm);
    s.augmentations = total[5];
    s.orphans = total[6];
    s.tree_work = total[0];
    s.push_work = total[1];
    s.switches = total[2];
    s.global_relabels = total[3];
    s.gaps = total[4];
}

}  // namespace

Context make_context(MPI_Comm comm) {
    Context context;
    context.comm = comm;
    MPI_Comm_rank(comm, &context.rank);
    MPI_Comm_size(comm, &context.ranks);
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, context.rank, MPI_INFO_NULL, &local);
    // Pin before anything is allocated, so that memory comes from this
    // rank's socket (placement.hpp).
    context.binding = placement::pin_rank(local);
    context.cpus = placement::current_cpus();
    int leader = context.rank;
    MPI_Allreduce(MPI_IN_PLACE, &leader, 1, MPI_INT, MPI_MIN, local);
    MPI_Comm_free(&local);
    int mine[3] = {leader, package_of_this_cpu(), bound_core()};
    std::vector<int> all(3 * static_cast<std::size_t>(context.ranks));
    MPI_Allgather(mine, 3, MPI_INT, all.data(), 3, MPI_INT, comm);
    std::vector<int> leaders;
    for (int r = 0; r < context.ranks; ++r) leaders.push_back(all[3 * r]);
    std::sort(leaders.begin(), leaders.end());
    leaders.erase(std::unique(leaders.begin(), leaders.end()), leaders.end());
    context.nodes = static_cast<int>(leaders.size());
    context.node.resize(context.ranks);
    context.socket.resize(context.ranks);
    context.core.resize(context.ranks);
    for (int r = 0; r < context.ranks; ++r) {
        context.node[r] = static_cast<int>(std::lower_bound(leaders.begin(), leaders.end(), all[3 * r]) - leaders.begin());
        context.socket[r] = all[3 * r + 1];
        context.core[r] = all[3 * r + 2];
    }
    // For simulation only: GRID_CUT_FAKE_NODES=N pretends that the ranks run on
    // N nodes of two sockets, filled in rank order like srun's block
    // distribution, so that a trace taken on one machine shows what the
    // program does on N nodes (see experiments/sim).
    if (const char* fake = std::getenv("GRID_CUT_FAKE_NODES")) {
        const int n = std::clamp(std::atoi(fake), 1, context.ranks);
        context.nodes = n;
        for (int r = 0; r < context.ranks; ++r) {
            const int node = static_cast<int>(static_cast<std::int64_t>(r) * n / context.ranks);
            const int first = static_cast<int>((static_cast<std::int64_t>(node) * context.ranks + n - 1) / n);
            const int next = static_cast<int>((static_cast<std::int64_t>(node + 1) * context.ranks + n - 1) / n);
            context.node[r] = node;
            context.socket[r] = (r - first) * 2 / std::max(1, next - first);
            context.core[r] = -1;
        }
    }
    return context;
}

void report_placement(const Context& context) {
    constexpr int size = 256;
    char line[size] = {};
    std::snprintf(line, size, "placement rank %d node %d %s cpus %s", context.rank, context.node[context.rank],
                  context.binding.c_str(), context.cpus.c_str());
    std::vector<char> lines(context.rank == 0 ? static_cast<std::size_t>(size) * context.ranks : 0);
    MPI_Gather(line, size, MPI_CHAR, lines.data(), size, MPI_CHAR, 0, context.comm);
    if (context.rank == 0)
        for (int r = 0; r < context.ranks; ++r) std::fprintf(stderr, "%.*s\n", size, &lines[static_cast<std::size_t>(r) * size]);
}

std::string pacing_settings() {
    return "collect_window " + std::to_string(collect_window()) + " finish_linger_ms " +
           std::to_string(finish_linger_ms());
}

void finish(const Context& context) {
    MPI_Request request;
    MPI_Ibarrier(context.comm, &request);
    for (int done = 0; !done;) {
        MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (!done) usleep(100);
    }
    // On several nodes, stay a while and keep MPI progressing. That this rank
    // has completed the barrier does not mean its own last barrier message has
    // reached its peer: on Hype a rank stayed in the barrier on rank 0's node
    // while every rank of the other nodes had exited (20 of 240 runs at 3x120),
    // and staying 500 ms removed every hang. Rank 0's output is already
    // written, and solve_seconds stops before this.
    if (context.nodes > 1) {
        const double until = MPI_Wtime() + finish_linger_ms() / 1000.0;
        while (MPI_Wtime() < until) {
            int flag = 0;
            MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, context.comm, &flag, MPI_STATUS_IGNORE);
            usleep(1000);
        }
    }
}

Result solve(const Context& context, int width, int height, const std::vector<std::int32_t>& capacities) {
    MPI_Comm comm = context.comm;
    const int rank = context.rank;
    Stages stages(std::getenv("GRID_CUT_STATS") != nullptr);
    Result result;

    // Rank 0 picks the layout; everyone learns it with the grid size.
    Layout layout;
    const std::vector<char> computing = computing_ranks(context);
    const int usable = static_cast<int>(std::count(computing.begin(), computing.end(), 1));
    stages.time(DISTRIBUTE, [&] {
        if (rank != 0) return;
        layout = choose_layout(width, height, usable, capacities);
        // For experiments: GRID_CUT_LAYOUT=CxR forces a layout (if it fits).
        if (const char* forced = std::getenv("GRID_CUT_LAYOUT")) {
            int columns = 0, rows = 0;
            if (std::sscanf(forced, "%dx%d", &columns, &rows) == 2 && columns >= 1 && rows >= 1 &&
                columns <= width && rows <= height && columns * rows <= usable)
                layout = {columns, rows, -1, -1};
        }
    });
    double header[6] = {static_cast<double>(width),  static_cast<double>(height), static_cast<double>(layout.columns),
                        static_cast<double>(layout.rows), layout.balance,          layout.alignment};
    MPI_Bcast(header, 6, MPI_DOUBLE, 0, comm);
    width = static_cast<int>(header[0]);
    height = static_cast<int>(header[1]);
    layout = {static_cast<int>(header[2]), static_cast<int>(header[3]), header[4], header[5]};
    const int active = layout.columns * layout.rows;
    result.statistics.columns = layout.columns;
    result.statistics.rows = layout.rows;
    result.statistics.balance = layout.balance;
    result.statistics.alignment = layout.alignment;

    // Blocks go to ranks in topology order; ranks without a block leave.
    const std::vector<int> owners = block_owners(context, computing);
    int index = -1;
    for (int k = 0; k < active; ++k)
        if (owners[k] == rank) index = k;
    MPI_Comm workers;
    MPI_Comm_split(comm, index >= 0 ? 0 : MPI_UNDEFINED, index, &workers);
    if (workers == MPI_COMM_NULL) return result;

    const Block block = block_of(index, layout, width, height);
    const std::vector<char> encoded = encoded_blocks(context, owners, active);
    const std::vector<char> remote = remote_blocks(context, owners, active);
    std::vector<std::int32_t> input(static_cast<std::size_t>(block.width) * block.height * input_fields);
    stages.time(DISTRIBUTE, [&] { distribute(workers, layout, width, height, index, encoded, capacities, input); });

    std::vector<std::int32_t> local =
        solve_block(workers, layout, index, block, input, result.statistics, stages);

    stages.time(COLLECT, [&] {
        Flow delivered = 0;
        for (std::size_t k = 2; k < local.size(); k += result_fields) delivered += local[k];
        MPI_Reduce(&delivered, &result.value, 1, MPI_INT64_T, MPI_SUM, 0, workers);
        collect(workers, layout, width, height, index, encoded, remote, local, result);
    });

    if (stages.on) reduce_statistics(workers, result.statistics, stages);
    MPI_Comm_free(&workers);
    return result;
}

}  // namespace gridcut
