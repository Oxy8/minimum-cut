// Parallel region discharge (after Delong & Boykov and Shekhovtsov & Hlavac).
//
// Every rank owns one rectangular block, cut into regions that its OpenMP
// threads discharge (see "the regions of a rank" below). A sweep has four
// steps, each over all regions of all ranks:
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
// Changes in mpi-opt-3 (from mpi-opt-2): MPI + OpenMP. A rank (one per socket
// is the intended launch) cuts its block into regions, 4 per thread, and every
// step of a sweep runs over the regions with dynamic scheduling, so the busy
// regions of a sweep spread over the rank's cores (class Regions). Regions of
// a rank exchange boundary values in memory; MPI is called only by the main
// thread, between the parallel loops (MPI_THREAD_FUNNELED). The rank pins
// itself to a share of the node's cores and each thread to one of them.
//
// Changes in mpi-opt-4 (from mpi-opt-3): on several nodes the sweeps run at
// two levels (see "the two levels" below). Across ranks, each rank's block is
// a single region, so labels count rank boundaries and the label search takes
// one MPI round per rank along a path, not per region; inside a rank, the
// block's drain and its pushes into the next ranks are discharges among the
// rank's regions, in memory. Each level's reduction overlaps the next level
// (MPI_Iallreduce). On one node, where MPI rounds are cheap, it runs
// mpi-opt-3's sweeps.
//
// Environment variables for experiments (none is needed to run):
//   GRID_CUT_STATS=1       layout, sweeps, work and time per stage on stderr
//   GRID_CUT_SWEEPS=1      with GRID_CUT_STATS: wall time per sweep
//   GRID_CUT_TRACE_FLOW=1  with GRID_CUT_STATS: excess left after every sweep
//   GRID_CUT_LAYOUT=CxR    force a layout
//   GRID_CUT_ENCODE=never|remote|always   which blocks travel encoded
//   GRID_CUT_FAKE_NODES=N  pretend to run on N nodes (traces for simulation)
//   GRID_CUT_SIDEWAYS=0    ghost pushes to lower labels only
//   GRID_CUT_TREE_BUDGET, GRID_CUT_LONG_PATH_AFTER, GRID_CUT_LONG_PATH_WORK,
//   GRID_CUT_LONG_PATH_AFTER_PUSH when the search trees give way to push-relabel
//   GRID_CUT_DEBUG_SWITCH=1  one line per tree search: work, adoption work, augmentations
//   GRID_CUT_ONE_PER_CORE=1  ranks sharing a core: only one computes
//   GRID_CUT_BIND=0        no pinning of ranks or threads (placement.hpp), for comparison
//   OMP_NUM_THREADS=N      threads per rank (default: one per core of its share)
//   GRID_CUT_REGIONS_PER_THREAD=K  regions per thread (default 4; strips at most 2)
//   GRID_CUT_REGIONS=CxR   force the regions' layout on every rank's block
//   GRID_CUT_LEVELS=1|2    one level (mpi-opt-3's sweeps) or two (default: two on several nodes)
//   GRID_CUT_PIPELINE=0    two levels: wait for each label round's reduction
#include "solver.hpp"

#include "placement.hpp"
#include "region.hpp"

#include <omp.h>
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

// Wall time per stage of this rank, kept only for GRID_CUT_STATS, and the
// wall time of the drain and the ghost push of every sweep (all threads).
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
    std::vector<double> sweep_drain, sweep_push;  // wall seconds per sweep (all threads), both phases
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

// ---- the regions of a rank (mpi-opt-3) ----------------------------------------
//
// A rank's block is cut into regions, several per OpenMP thread, laid out like
// blocks are (choose_layout on the rank's block). Every step of a sweep (drain,
// each label level, ghost push) runs over the regions with dynamic scheduling:
// a thread that finishes a quiet region takes the next one while another works
// through a busy one, which is how the work of the few regions that received
// excess in a sweep spreads over the rank's cores instead of holding up the
// whole sweep. Each region is the same Region as in mpi-opt, so every sweep
// does exactly what mpi-opt does with one rank per region.
//
// Regions of the same rank exchange boundary values in memory. Values that
// cross the rank's block boundary travel in one MPI message per neighbouring
// rank, as in mpi-opt, and only the calling (master) thread calls MPI
// (MPI_THREAD_FUNNELED). An exchange takes two passes over the regions: each
// region writes what it sends (into a box per side for its neighbouring
// regions, or into the rank's outgoing message), then each region reads what
// it receives. A thread therefore only ever changes the region it works on.

struct Part {
    Block block;  // inside the rank's block
    int column = 0, row = 0;
};

// Which sides an exchange covers (mpi-opt-4): between regions of the rank,
// facing other ranks, or both.
enum Sides { INSIDE, ACROSS, ALL };

class Regions {
public:
    Regions(MPI_Comm comm, const Layout& layout, int index, const Block& mine, const Layout& sub)
        : comm(comm), sub(sub) {
        const int column = index % layout.columns, row = index / layout.columns;
        neighbour[LEFT] = column > 0 ? index - 1 : MPI_PROC_NULL;
        neighbour[RIGHT] = column + 1 < layout.columns ? index + 1 : MPI_PROC_NULL;
        neighbour[UP] = row > 0 ? index - layout.columns : MPI_PROC_NULL;
        neighbour[DOWN] = row + 1 < layout.rows ? index + layout.columns : MPI_PROC_NULL;
        length[LEFT] = length[RIGHT] = mine.height;
        length[UP] = length[DOWN] = mine.width;
        for (int dir = 0; dir < 4; ++dir) {
            if (!exists(dir)) continue;
            out32[dir].resize(length[dir]);
            in32[dir].resize(length[dir]);
            out64[dir].resize(length[dir]);
            in64[dir].resize(length[dir]);
        }
        const int count = sub.columns * sub.rows;
        parts.resize(count);
        regions.resize(count);
        boxes32.resize(count);
        boxes64.resize(count);
        for (int k = 0; k < count; ++k) {
            parts[k].block = block_of(k, sub, mine.width, mine.height);
            parts[k].column = k % sub.columns;
            parts[k].row = k / sub.columns;
            for (int dir = 0; dir < 4; ++dir) {
                if (local(k, dir) < 0) continue;
                const int n = dir == LEFT || dir == RIGHT ? parts[k].block.height : parts[k].block.width;
                boxes32[k][dir].resize(n);
                boxes64[k][dir].resize(n);
            }
        }
    }

    int size() const { return static_cast<int>(parts.size()); }
    const Part& part(int k) const { return parts[k]; }
    Region& operator[](int k) { return *regions[k]; }
    std::vector<std::unique_ptr<Region>> regions;

    // Sends send(k, dir, i) from side dir of region k to the region facing it
    // (here or on the neighbouring rank), and passes what region k receives on
    // side dir to receive(k, dir, i, value). mpi-opt-4: `sides` limits the
    // exchange to the sides between regions of this rank (INSIDE, no MPI) or
    // to the sides facing other ranks (ACROSS).
    template <class T, class Send, class Receive>
    void run(Send send, Receive receive) { run<T>(ALL, send, receive); }

    template <class T, class Send, class Receive>
    void run(Sides sides, Send send, Receive receive) {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "32- or 64-bit values");
        auto& outgoing = buffers<T>(true);
        auto& incoming = buffers<T>(false);
        auto& boxes = box_set<T>();
        const int count = size();
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < count; ++k)
            for (int dir = 0; dir < 4; ++dir) {
                const int n = regions[k]->side_length(dir);
                T* out = nullptr;
                if (local(k, dir) >= 0) {
                    if (sides != ACROSS) out = boxes[k][dir].data();
                } else if (exists(dir) && sides != INSIDE) {
                    out = outgoing[dir].data() + offset(k, dir);
                }
                if (out)
                    for (int i = 0; i < n; ++i) out[i] = send(k, dir, i);
            }
        if (sides != INSIDE) {
            MPI_Datatype type = sizeof(T) == 4 ? MPI_INT32_T : MPI_INT64_T;
            MPI_Request requests[8];
            int pending = 0;
            for (int dir = 0; dir < 4; ++dir)
                if (exists(dir))
                    MPI_Irecv(incoming[dir].data(), length[dir], type, neighbour[dir], dir ^ 1, comm,
                              &requests[pending++]);
            for (int dir = 0; dir < 4; ++dir)
                if (exists(dir))
                    MPI_Isend(outgoing[dir].data(), length[dir], type, neighbour[dir], dir, comm,
                              &requests[pending++]);
            MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < count; ++k)
            for (int dir = 0; dir < 4; ++dir) {
                const int n = regions[k]->side_length(dir);
                const int m = local(k, dir);
                const T* in = nullptr;
                if (m >= 0) {
                    if (sides != ACROSS) in = boxes[m][dir ^ 1].data();
                } else if (exists(dir) && sides != INSIDE) {
                    in = incoming[dir].data() + offset(k, dir);
                }
                if (in)
                    for (int i = 0; i < n; ++i) receive(k, dir, i, in[i]);
            }
    }

    // Whether side dir of region k faces another rank.
    bool across(int k, int dir) const { return local(k, dir) < 0 && exists(dir); }

private:
    // The region next to region k on side dir, or -1 (the rank's side).
    int local(int k, int dir) const {
        const Part& p = parts[k];
        switch (dir) {
        case LEFT: return p.column > 0 ? k - 1 : -1;
        case RIGHT: return p.column + 1 < sub.columns ? k + 1 : -1;
        case UP: return p.row > 0 ? k - sub.columns : -1;
        default: return p.row + 1 < sub.rows ? k + sub.columns : -1;
        }
    }
    // Where side dir of region k starts along the rank's side dir.
    int offset(int k, int dir) const { return dir == LEFT || dir == RIGHT ? parts[k].block.y : parts[k].block.x; }
    bool exists(int dir) const { return neighbour[dir] != MPI_PROC_NULL; }

    template <class T>
    std::array<std::vector<T>, 4>& buffers(bool outgoing) {
        if constexpr (sizeof(T) == 4) return outgoing ? out32 : in32;
        else return outgoing ? out64 : in64;
    }
    template <class T>
    std::vector<std::array<std::vector<T>, 4>>& box_set() {
        if constexpr (sizeof(T) == 4) return boxes32;
        else return boxes64;
    }

    MPI_Comm comm;
    Layout sub;
    std::vector<Part> parts;
    int neighbour[4];
    int length[4];
    std::array<std::vector<std::int32_t>, 4> out32, in32;
    std::array<std::vector<std::int64_t>, 4> out64, in64;
    std::vector<std::array<std::vector<std::int32_t>, 4>> boxes32;
    std::vector<std::array<std::vector<std::int64_t>, 4>> boxes64;
};

// Runs work(region) for every region, spread over the threads.
template <class Work>
void each(Regions& team, Work work) {
    const int count = team.size();
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) work(team[k]);
}

// ---- the two levels (mpi-opt-4) ------------------------------------------------
//
// The sweep algorithm runs at two levels. Across ranks, each rank's block is
// one region: outer labels count rank boundaries, and a sweep drains every
// block, labels the cells with one MPI round per level, pushes excess into the
// neighbouring ranks and exchanges that flow (drain() below). Inside a rank,
// draining the block and pushing to the next ranks are both discharges among
// the rank's regions (inner_discharge()), by the same sweep algorithm with its
// own labels and exchanges in memory, so they cost no MPI round at all.
//
// A sweep across ranks needs from a block what a single Region gives: after
// the drain, no excess can reach target capacity inside the block; a push
// moves as much excess labelled L as it can, through cells labelled L only,
// into ghosts labelled L - 1 (then L). A discharge inside the rank runs until
// no open cell holding excess can reach a target, so it gives exactly that,
// and labels, termination and the final cut follow as in mpi-opt.

// Labels for a discharge inside the rank (the engine's labels): breadth-first
// across the rank's regions, without MPI. Returns whether any open cell
// holding excess can reach target capacity; stops as soon as every such cell
// has its label, or at once if no open cell holds excess.
bool inner_relabel(Regions& team, Statistics& statistics) {
    each(team, [](Region& region) { region.start_labels(); });
    for (std::int32_t level = 0;; ++level) {
        ++statistics.inner_rounds;
        each(team, [level](Region& region) { region.expand(level); });
        team.run<std::int32_t>(
            INSIDE, [&](int k, int dir, int i) { return team[k].label[team[k].boundary(dir, i)]; },
            [&](int k, int dir, int i, std::int32_t value) { team[k].offer_ghost_label(dir, i, value, level); });
        bool seeds = false, labelled = false, unlabelled = false;
        for (int k = 0; k < team.size(); ++k) {
            seeds |= team[k].has_seeds();
            labelled |= team[k].any_labelled_holder();
            unlabelled |= team[k].any_unlabelled_holder();
        }
        if (!labelled && !unlabelled) return false;
        if (!seeds) return labelled;
        if (labelled && !unlabelled) {
            each(team, [](Region& region) { region.mark_pending(); });
            return true;
        }
    }
}

// Moves as much excess as possible into target capacity, among the cells that
// enter(band) opens: the sweep algorithm among the rank's regions (drain,
// labels, pushes into the next region, exchange in memory), until no open
// cell holding excess can reach target capacity.
void inner_discharge(Regions& team, std::int32_t band, Statistics& statistics) {
    if (band < 0) {
        // A drain: nothing to do if no region received flow since it drained.
        bool any = false;
        for (int k = 0; k < team.size() && !any; ++k) any = team[k].has_received();
        if (!any) return;
    }
    each(team, [band](Region& region) { region.enter(band); });
    for (;;) {
        each(team, [](Region& region) { region.drain_local(); });
        if (!inner_relabel(team, statistics)) return;
        ++statistics.inner_sweeps;
        each(team, [](Region& region) { region.push_to_ghosts(); });
        team.run<Flow>(
            INSIDE, [&](int k, int dir, int i) { return team[k].outflow(dir, i); },
            [&](int k, int dir, int i, Flow flow) { team[k].receive(dir, i, flow); });
    }
}

// Outer labels for the current residual graph, breadth-first across ranks:
// one MPI round per level, as in mpi-opt, but a level first spreads over all
// regions of the rank (in memory, as often as it reaches a new region), since
// only rank boundaries count. One reduction per level carries all three
// conditions. Returns whether any excess can still reach target capacity
// somewhere, with the same early stops as mpi-opt.
//
// Overlapped rounds (pipeline): a level's reduction is an MPI_Iallreduce that
// completes during the next level's work and exchange, and the search acts
// on it one level later. A breadth-first search may run one level too far:
// with no seeds left that level finds nothing, and when every holder already
// has its label the extra level only gives exact labels to cells that would
// otherwise be marked pending.
bool outer_relabel(MPI_Comm comm, Regions& team, Statistics& statistics, bool may_skip, bool pipeline) {
    each(team, [](Region& region) { region.outer_start(); });
    enum Outcome { GO_ON, NONE, SOME };
    auto decide = [&](const int* flags) {
        if (may_skip && !flags[1] && !flags[2]) return NONE;
        if (!flags[0]) return flags[1] ? SOME : NONE;
        if (flags[1] && !flags[2]) {
            each(team, [](Region& region) { region.outer_mark_pending(); });
            return SOME;
        }
        return GO_ON;
    };
    int flags[3] = {0, 0, 0}, reduced[3] = {0, 0, 0};
    MPI_Request request = MPI_REQUEST_NULL;
    for (std::int32_t level = 0;; ++level) {
        ++statistics.relabel_rounds;
        for (bool again = true; again;) {
            each(team, [level](Region& region) { region.outer_expand(level); });
            team.run<std::int32_t>(
                INSIDE, [&](int k, int dir, int i) { return team[k].outer[team[k].boundary(dir, i)]; },
                [&](int k, int dir, int i, std::int32_t value) { team[k].outer_offer(dir, i, value, level); });
            again = false;
            for (int k = 0; k < team.size(); ++k) again |= team[k].outer_has_seeds();
            if (again) ++statistics.inner_rounds;
        }
        team.run<std::int32_t>(
            ACROSS, [&](int k, int dir, int i) { return team[k].outer[team[k].boundary(dir, i)]; },
            [&](int k, int dir, int i, std::int32_t value) { team[k].outer_offer(dir, i, value, level); });
        if (request != MPI_REQUEST_NULL) {
            MPI_Wait(&request, MPI_STATUS_IGNORE);  // the previous level's reduction
            const Outcome outcome = decide(reduced);
            if (outcome != GO_ON) return outcome == SOME;
        }
        flags[0] = flags[1] = flags[2] = 0;
        for (int k = 0; k < team.size(); ++k) {
            flags[0] |= team[k].outer_has_seeds();
            flags[1] |= team[k].any_outer_labelled_holder();
            flags[2] |= team[k].any_outer_unlabelled_holder();
        }
        if (pipeline) {
            MPI_Iallreduce(flags, reduced, 3, MPI_INT, MPI_MAX, comm, &request);
        } else {
            MPI_Allreduce(flags, reduced, 3, MPI_INT, MPI_MAX, comm);
            const Outcome outcome = decide(reduced);
            if (outcome != GO_ON) return outcome == SOME;
        }
    }
}

// Moves excess into the neighbouring ranks, as Region::push_to_ghosts does
// into neighbouring blocks: excess labelled L, through cells labelled L only,
// into ghosts labelled L - 1, then (sideways) what is left into ghosts
// labelled L. The exits of each band and ghost label become target capacity,
// and a discharge inside the rank fills them (Region::add_exits()).
void outer_push(Regions& team, Statistics& statistics, bool sideways) {
    const int count = team.size();
    std::vector<std::vector<std::int32_t>> found(count);
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) {
        team[k].clear_exits();
        team[k].outer_bands(found[k]);
    }
    std::vector<std::int32_t> bands;
    for (const auto& some : found)
        for (std::int32_t band : some)
            if (band >= 1 && std::find(bands.begin(), bands.end(), band) == bands.end()) bands.push_back(band);
    std::sort(bands.begin(), bands.end());
    for (int side = 0; side <= (sideways ? 1 : 0); ++side)
        for (std::int32_t band : bands) {
            const std::int32_t exit = band - 1 + side;
            int any = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(| : any)
            for (int k = 0; k < count; ++k)
                for (int dir = 0; dir < 4; ++dir)
                    if (team.across(k, dir) && team[k].add_exits(dir, band, exit)) any = 1;
            if (!any) continue;
            inner_discharge(team, band, statistics);
            each(team, [](Region& region) { region.settle_exits(); });
        }
}

double wall_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Runs sweeps across ranks until no excess can reach target capacity anywhere.
// The outer labels left behind are exact for the final residual graph.
void drain(MPI_Comm comm, Regions& team, int& sweeps, Statistics& statistics, Stages& stages, bool returning,
           bool pipeline) {
    each(team, [](Region& region) { region.begin_phase(); });
    const bool sideways = team.size() > 0 && team[0].allow_sideways;
    for (int sweep = 0;; ++sweep) {
        double start = stages.on ? wall_seconds() : 0.0;
        stages.time(DRAIN, [&] { inner_discharge(team, -1, statistics); });
        if (stages.on) stages.sweep_drain.push_back(wall_seconds() - start);
        if (stages.on && std::getenv("GRID_CUT_TRACE_FLOW")) {
            // Diagnostics: target capacity and excess left, summed over ranks,
            // and how many ranks still hold excess.
            Flow mine[3] = {0, 0, 0};
            for (int k = 0; k < team.size(); ++k) {
                Region& region = team[k];
                for (int y = 0; y < region.height; ++y)
                    for (int u = region.index(0, y), end = u + region.width; u < end; ++u) {
                        mine[0] += region.target[u];
                        mine[1] += region.excess[u];
                    }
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
        }
        bool active = false;
        stages.time(RELABEL, [&] { active = outer_relabel(comm, team, statistics, returning, pipeline); });
        if (!active) {
            if (stages.on) stages.sweep_push.push_back(0.0);
            return;
        }
        ++sweeps;
        start = stages.on ? wall_seconds() : 0.0;
        stages.time(GHOST_PUSH, [&] { outer_push(team, statistics, sideways); });
        if (stages.on) stages.sweep_push.push_back(wall_seconds() - start);
        stages.time(FLOW_EXCHANGE, [&] {
            team.run<Flow>(
                ACROSS, [&](int k, int dir, int i) { return team[k].exit_flow(dir, i); },
                [&](int k, int dir, int i, Flow flow) { team[k].receive(dir, i, flow); });
        });
    }
}

// ---- one level (mpi-opt-3's sweeps, used on a single node) ----------------------
//
// On one node MPI label rounds cost microseconds, and the two levels' extra
// discharges inside the rank cost more than they save (2 ranks x 3 threads,
// locally: 4 % to 42 % slower), so there mpi-opt-4 runs mpi-opt-3's sweeps:
// labels count every region boundary.

// Labels for the current residual graph, breadth-first across all regions and
// ranks: as in mpi-opt (one reduction per level carries all three
// conditions), with each level expanded by all threads.
bool single_relabel(MPI_Comm comm, Regions& team, Statistics& statistics, bool may_skip) {
    each(team, [](Region& region) { region.start_labels(); });
    for (std::int32_t level = 0;; ++level) {
        ++statistics.relabel_rounds;
        each(team, [level](Region& region) { region.expand(level); });
        team.run<std::int32_t>(
            [&](int k, int dir, int i) { return team[k].label[team[k].boundary(dir, i)]; },
            [&](int k, int dir, int i, std::int32_t value) { team[k].offer_ghost_label(dir, i, value, level); });
        int flags[3] = {0, 0, 0};
        for (int k = 0; k < team.size(); ++k) {
            flags[0] |= team[k].has_seeds();
            flags[1] |= team[k].any_labelled_holder();
            flags[2] |= team[k].any_unlabelled_holder();
        }
        MPI_Allreduce(MPI_IN_PLACE, flags, 3, MPI_INT, MPI_MAX, comm);
        if (may_skip && !flags[1] && !flags[2]) return false;
        if (!flags[0]) return flags[1] != 0;
        if (flags[1] && !flags[2]) {
            each(team, [](Region& region) { region.mark_pending(); });
            return true;
        }
    }
}

// Runs sweeps until no excess can reach target capacity anywhere (as in
// mpi-opt, every step spread over the threads).
void single_drain(MPI_Comm comm, Regions& team, int& sweeps, Statistics& statistics, Stages& stages,
                  bool returning) {
    each(team, [](Region& region) { region.begin_phase(); });
    for (int sweep = 0;; ++sweep) {
        double start = stages.on ? wall_seconds() : 0.0;
        stages.time(DRAIN, [&] { each(team, [](Region& region) { region.drain_local(); }); });
        if (stages.on) stages.sweep_drain.push_back(wall_seconds() - start);
        if (stages.on && std::getenv("GRID_CUT_TRACE_FLOW")) {
            // Diagnostics: target capacity and excess left, summed over ranks,
            // and how many ranks still hold excess.
            Flow mine[3] = {0, 0, 0};
            for (int k = 0; k < team.size(); ++k) {
                Region& region = team[k];
                for (int y = 0; y < region.height; ++y)
                    for (int u = region.index(0, y), end = u + region.width; u < end; ++u) {
                        mine[0] += region.target[u];
                        mine[1] += region.excess[u];
                    }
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
        }
        bool active = false;
        stages.time(RELABEL, [&] { active = single_relabel(comm, team, statistics, returning); });
        if (!active) {
            if (stages.on) stages.sweep_push.push_back(0.0);
            return;
        }
        ++sweeps;
        start = stages.on ? wall_seconds() : 0.0;
        stages.time(GHOST_PUSH, [&] { each(team, [](Region& region) { region.push_to_ghosts(); }); });
        if (stages.on) stages.sweep_push.push_back(wall_seconds() - start);
        stages.time(FLOW_EXCHANGE, [&] {
            team.run<Flow>([&](int k, int dir, int i) { return team[k].outflow(dir, i); },
                           [&](int k, int dir, int i, Flow flow) { team[k].receive(dir, i, flow); });
        });
    }
}

// Engine settings for experiments, read once.
struct Settings {
    const char* budget = std::getenv("GRID_CUT_TREE_BUDGET");
    const char* after = std::getenv("GRID_CUT_LONG_PATH_AFTER");
    const char* work = std::getenv("GRID_CUT_LONG_PATH_WORK");
    const char* after_push = std::getenv("GRID_CUT_LONG_PATH_AFTER_PUSH");
    const char* sideways = std::getenv("GRID_CUT_SIDEWAYS");
    bool debug = std::getenv("GRID_CUT_DEBUG_SWITCH") != nullptr;

    void apply(Region& region) const {
        if (budget) region.tree_budget_per_cell = std::atoll(budget);
        if (after) region.long_path_after_per_cell = std::atoll(after);
        if (work) region.long_path_work = std::atoll(work);
        if (after_push) region.long_path_after_per_cell_push = std::atoll(after_push);
        if (sideways) region.allow_sideways = std::atoi(sideways) != 0;
        region.debug_switch = debug;
    }
};

// Solves the rank's block, cut into `sub` regions, and returns result_fields
// numbers per owned cell (row by row over the rank's block).
std::vector<std::int32_t> solve_block(MPI_Comm comm, const Layout& layout, int index, const Block& block,
                                      const Layout& sub, const std::vector<std::int32_t>& input,
                                      Statistics& statistics, Stages& stages, bool two_level) {
    Regions team(comm, layout, index, block, sub);
    const Settings settings;
    // Overlapped label rounds across ranks; GRID_CUT_PIPELINE=0 turns them off.
    const char* overlap = std::getenv("GRID_CUT_PIPELINE");
    const bool pipeline = !overlap || std::atoi(overlap) != 0;
    auto sweep = [&](int& sweeps, bool returning) {
        if (two_level) drain(comm, team, sweeps, statistics, stages, returning, pipeline);
        else single_drain(comm, team, sweeps, statistics, stages, returning);
    };
    const int count = team.size();
    const std::size_t cells = static_cast<std::size_t>(block.width) * block.height;
    // Per cell of the rank's block, at (y * block.width + x).
    auto at = [&](const Part& p, int x, int y) {
        return static_cast<std::size_t>(p.block.y + y) * block.width + p.block.x + x;
    };
    auto field = [&](std::size_t c, int k) { return input[c * input_fields + k]; };
    std::vector<std::int32_t> direct(cells);
    std::vector<Flow> supply(cells), demand(cells);

    stages.time(BUILD, [&] {
        // Each region is built (and its memory first touched) by a thread of
        // this rank's socket.
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < count; ++k) {
            const Part& p = team.part(k);
            auto region = std::make_unique<Region>(p.block.width, p.block.height);
            settings.apply(*region);
            for (int y = 0; y < p.block.height; ++y)
                for (int x = 0; x < p.block.width; ++x) {
                    const int u = region->index(x, y);
                    const std::size_t c = at(p, x, y);
                    const std::int32_t right = field(c, 2), down = field(c, 3);
                    region->res[RIGHT][u] = right;
                    region->res[DOWN][u] = down;
                    if (x + 1 < p.block.width) region->res[LEFT][u + 1] = right;
                    if (y + 1 < p.block.height) region->res[UP][u + region->stride] = down;
                }
            team.regions[k] = std::move(region);
        }
        // The capacity of a boundary edge is stored with its left or upper cell.
        team.run<std::int32_t>(
            [&](int k, int dir, int i) {
                const int u = team[k].boundary(dir, i);
                return dir == RIGHT || dir == DOWN ? team[k].res[dir][u] : 0;
            },
            [&](int k, int dir, int i, std::int32_t capacity) {
                if (dir == LEFT || dir == UP) team[k].res[dir][team[k].boundary(dir, i)] = capacity;
            });

        // Flow straight from the source to the sink through one cell is settled
        // at once. Excess and target capacity beyond what the grid edges can
        // carry are dropped; the extra unit keeps such a cell on the sink side.
#pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < count; ++k) {
            const Part& p = team.part(k);
            Region& region = team[k];
            for (int y = 0; y < p.block.height; ++y)
                for (int x = 0; x < p.block.width; ++x) {
                    const int u = region.index(x, y);
                    const std::size_t c = at(p, x, y);
                    const std::int32_t a = field(c, 0), b = field(c, 1);
                    direct[c] = std::min(a, b);
                    Flow incident = 0;
                    for (const auto& arcs : region.res) incident += arcs[u];
                    supply[c] = std::min<Flow>(a - direct[c], incident);
                    demand[c] = std::min<Flow>(b - direct[c], incident + 1);
                    region.excess[u] = supply[c];
                    region.target[u] = demand[c];
                }
        }
    });

    sweep(statistics.sweeps[0], false);

    std::vector<std::int32_t> result(cells * result_fields);
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) {
        const Part& p = team.part(k);
        Region& region = team[k];
        for (int y = 0; y < p.block.height; ++y)
            for (int x = 0; x < p.block.width; ++x) {
                const int u = region.index(x, y);
                const std::size_t c = at(p, x, y);
                std::int32_t* out = &result[c * result_fields];
                out[0] = (two_level ? region.outer[u] : region.label[u]) == unreachable;
                out[2] = static_cast<std::int32_t>(direct[c] + demand[c] - region.target[u]);
                // Excess still at its own source arc was never really sent.
                const Flow unsent = std::min(region.excess[u], supply[c]);
                region.excess[u] -= unsent;
                region.target[u] = supply[c] - unsent;
            }
    }

    sweep(statistics.sweeps[1], true);

    int leftover = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(| : leftover)
    for (int k = 0; k < count; ++k) {
        const Part& p = team.part(k);
        Region& region = team[k];
        for (int y = 0; y < p.block.height; ++y)
            for (int x = 0; x < p.block.width; ++x) {
                const int u = region.index(x, y);
                const std::size_t c = at(p, x, y);
                if (region.excess[u] != 0) leftover = 1;
                std::int32_t* out = &result[c * result_fields];
                out[1] = static_cast<std::int32_t>(direct[c] + region.target[u]);
                out[3] = static_cast<std::int32_t>(static_cast<Flow>(field(c, 2)) - region.res[RIGHT][u]);
                out[4] = static_cast<std::int32_t>(static_cast<Flow>(field(c, 3)) - region.res[DOWN][u]);
            }
    }
    if (leftover) throw std::logic_error("excess left after returning flow");
    for (int k = 0; k < count; ++k) {
        const EngineStatistics& e = team[k].stats;
        statistics.tree_work += e.tree_work;
        statistics.push_work += e.push_work;
        statistics.switches += e.switches;
        statistics.global_relabels += e.global_relabels;
        statistics.gaps += e.gaps;
        statistics.augmentations += e.augmentations;
        statistics.orphans += e.orphans;
    }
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

constexpr int input_tag = 101, result_tag = 102;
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
// grid-ordered result as it arrives: the blocks of its own node first.
void collect(MPI_Comm workers, const Layout& layout, int width, int height, int index,
             const std::vector<char>& encoded, const std::vector<std::int32_t>& local, Result& result) {
    const int active = layout.columns * layout.rows;
    const Block mine = block_of(index, layout, width, height);
    const std::size_t cells = static_cast<std::size_t>(mine.width) * mine.height;
    if (index != 0) {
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
    for (int y = 0; y < mine.height; ++y)
        std::copy_n(&local[static_cast<std::size_t>(y) * mine.width * result_fields], mine.width * result_fields,
                    row_of(result.cells.data(), width, mine, result_fields, y));
    for (std::size_t j = 0; j < order.size(); ++j) {
        MPI_Wait(&requests[j], MPI_STATUS_IGNORE);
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
        // Per sweep: wall time of the slowest rank and the mean, for drain and push.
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
            std::fprintf(stderr, "critical path (sum of per-sweep max wall time) %.4f s, mean per rank %.4f s\n", path, mean);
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
    std::int64_t inner[2] = {s.inner_sweeps, s.inner_rounds}, most[2] = {0, 0};
    MPI_Reduce(inner, most, 2, MPI_INT64_T, MPI_MAX, 0, comm);
    s.inner_sweeps = most[0];
    s.inner_rounds = most[1];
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
    const placement::Pinning pinning = placement::pin(local);
    context.binding = pinning.mode;
    context.cpus = pinning.rank_cpus;
    context.threads = pinning.threads;
    context.thread_cpus = pinning.thread_cpus;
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
    constexpr int size = 1024;
    char line[size] = {};
    std::snprintf(line, size, "placement rank %d node %d %s cpus %s threads %d on %s", context.rank,
                  context.node[context.rank], context.binding.c_str(), context.cpus.c_str(), context.threads,
                  context.thread_cpus.c_str());
    std::vector<char> lines(context.rank == 0 ? static_cast<std::size_t>(size) * context.ranks : 0);
    MPI_Gather(line, size, MPI_CHAR, lines.data(), size, MPI_CHAR, 0, context.comm);
    if (context.rank == 0)
        for (int r = 0; r < context.ranks; ++r) std::fprintf(stderr, "%.*s\n", size, &lines[static_cast<std::size_t>(r) * size]);
}

void finish(const Context& context) {
    MPI_Request request;
    MPI_Ibarrier(context.comm, &request);
    for (int done = 0;;) {
        MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (done) return;
        usleep(100);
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
    std::vector<std::int32_t> input(static_cast<std::size_t>(block.width) * block.height * input_fields);
    stages.time(DISTRIBUTE, [&] { distribute(workers, layout, width, height, index, encoded, capacities, input); });

    // This rank's regions, laid out on the block like blocks on the grid: 4
    // per thread (one with a single thread), so that dynamic scheduling has
    // work to even out, but one per thread when they come out as strips (a
    // wall with openings, as on bottleneck): there, flow returning to the
    // source in phase 2 crosses one strip per sweep, and 24 strips made that
    // phase take 25 sweeps instead of none (bottleneck 512 x 512, with 6 and
    // with 12 threads), while one strip per thread was as fast as two.
    // GRID_CUT_REGIONS_PER_THREAD changes the 4, and GRID_CUT_REGIONS=CxR
    // forces the layout (experiments).
    Layout sub;
    stages.time(BUILD, [&] {
        const char* per = std::getenv("GRID_CUT_REGIONS_PER_THREAD");
        const int each = std::max(1, per ? std::atoi(per) : 4);
        const int threads = context.threads;
        sub = choose_layout(block.width, block.height, threads == 1 ? 1 : threads * each, input);
        if (threads > 1 && each > 1 && (sub.columns == 1 || sub.rows == 1)) {
            const Layout fewer = choose_layout(block.width, block.height, threads, input);
            if (fewer.columns == 1 || fewer.rows == 1) sub = fewer;
        }
        if (const char* forced = std::getenv("GRID_CUT_REGIONS")) {
            int columns = 0, rows = 0;
            if (std::sscanf(forced, "%dx%d", &columns, &rows) == 2 && columns >= 1 && rows >= 1 &&
                columns <= block.width && rows <= block.height)
                sub = {columns, rows, -1, -1};
        }
    });
    result.statistics.region_columns = sub.columns;
    result.statistics.region_rows = sub.rows;
    result.statistics.threads = context.threads;
    // Two levels on several nodes, where a label round costs a network round
    // trip; one level (mpi-opt-3's sweeps) on a single node. GRID_CUT_LEVELS=1
    // or 2 forces either (experiments).
    bool two_level = context.nodes > 1;
    if (const char* levels = std::getenv("GRID_CUT_LEVELS")) two_level = std::atoi(levels) == 2;
    result.statistics.levels = two_level ? 2 : 1;
    std::vector<std::int32_t> local =
        solve_block(workers, layout, index, block, sub, input, result.statistics, stages, two_level);

    stages.time(COLLECT, [&] {
        Flow delivered = 0;
        for (std::size_t k = 2; k < local.size(); k += result_fields) delivered += local[k];
        MPI_Reduce(&delivered, &result.value, 1, MPI_INT64_T, MPI_SUM, 0, workers);
        collect(workers, layout, width, height, index, encoded, local, result);
    });

    if (stages.on) reduce_statistics(workers, result.statistics, stages);
    MPI_Comm_free(&workers);
    return result;
}

}  // namespace gridcut
