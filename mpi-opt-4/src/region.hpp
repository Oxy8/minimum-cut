// One rank's block of the grid and the two engines that discharge it.
//
// A discharge starts with augmenting paths on search trees (Boykov and
// Kolmogorov). That is very fast while paths are short, but it degenerates when
// flow has to cross a large part of the block. When the trees have worked a
// while and every augmentation costs a long walk (or their work exceeds a
// budget), the rank continues the phase with highest-label push-relabel (global
// and gap relabelling) from the same residual graph.
//
// Cells are stored row by row inside a two-cell margin. The inner margin layer
// holds "ghosts": copies of the neighbouring rank's boundary cells, used as
// absorbing targets during a discharge. A residual capacity always belongs to
// the tail of its arc, so res[dir][u] lives on the rank that owns u.
//
// Changes from the AI version (mpi/src/region.hpp):
//   - a sweep is split into drain_local() (targets inside the block only) and
//     push_to_ghosts() (after the labels have been recomputed), so excess that
//     can still reach a target here is never shipped to a neighbour, and the
//     labels used for crossing reflect the state after every block drained;
//   - push_to_ghosts() moves excess labelled L only through cells labelled L,
//     into ghosts labelled L - 1 and then L: labels never decrease, so excess
//     no longer wanders between blocks (push-relabel's discipline, by block);
//   - labels are computed breadth-first, one level per round, so every cell is
//     labelled once per relabel instead of being lowered again and again;
//   - a block that received no flow skips its drain (nothing can have changed),
//     and a block without labelled excess skips its ghost push;
//   - excess first goes straight into neighbouring cells with target capacity
//     (push_to_neighbours), which settles much of the flow on grids with
//     terminal capacity everywhere before any tree is grown;
//   - the switch to push-relabel also happens early when augmenting paths are
//     long (work per augmentation), not only after a fixed budget;
//   - push-relabel keeps every cell in a list for its height, so a gap removes
//     exactly the cells above it instead of scanning the whole block;
//   - margin cells carry a wall label, so the label search needs no bounds
//     checks, and ghost labels live apart from the block's.
//
// Changes in mpi-opt-4 (from mpi-opt-3): a region is one of the regions of a
// rank's block, and carries two sets of labels.
//   - Outer labels (outer, outer_ghost) count the boundaries between ranks
//     only: the rank's whole block is one region of the sweep algorithm, so
//     the label search across ranks takes as many MPI rounds as there are
//     ranks along a path, not regions (outer_start() and what follows).
//   - The engine's labels (label, ghost_label) serve the discharges inside the
//     rank, among its regions: they count region boundaries inside the rank,
//     and only the cells taking part in the current discharge are open
//     (enter()); the others are walls, like the margin.
//   - A push to the next rank goes through "exits": the boundary cells whose
//     arc leaves the rank into a ghost of the wanted outer label get target
//     capacity equal to that arc's residual capacity (add_exits()), the
//     rank's regions drain into these targets together, and what each exit
//     took is sent across its arcs (settle_exits()).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace gridcut {

using Flow = std::int64_t;

// Directions come in opposite pairs, so the reverse of dir is dir ^ 1.
enum Direction { LEFT = 0, RIGHT = 1, UP = 2, DOWN = 3 };

constexpr std::int32_t unreachable = std::numeric_limits<std::int32_t>::max();
constexpr std::int32_t pending = unreachable - 1;  // finite, but not computed
constexpr std::int32_t wall = -1;                  // label of cells outside the block

struct EngineStatistics {
    std::int64_t tree_work = 0;     // search-tree steps
    std::int64_t push_work = 0;     // push-relabel relabel work
    std::int64_t global_relabels = 0;
    std::int64_t gaps = 0;
    std::int64_t switches = 0;      // phases that fell back to push-relabel
    std::int64_t augmentations = 0;
    std::int64_t orphans = 0;
};

class Region {
public:
    Region(int width, int height) : width(width), height(height), stride(width + 4) {
        const std::size_t size = static_cast<std::size_t>(stride) * (height + 4);
        for (auto& arcs : res) arcs.assign(size, 0);
        excess.assign(size, 0);
        target.assign(size, 0);
        label.assign(size, wall);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) label[index(x, y)] = 0;
        offset[LEFT] = -1;
        offset[RIGHT] = 1;
        offset[UP] = -stride;
        offset[DOWN] = stride;
        tree.assign(size, blocked);
        parent.assign(size, none);
        queued.assign(size, 0);
        stamp.assign(size, 0);
        depth.assign(size, 0);
        cell.assign(size, 0);
        limit = width * height + 2 * (width + height) + 2;
        distance.assign(size, limit);
        count.assign(limit + 1, 0);
        bucket.assign(limit + 1, -1);
        level_head.assign(limit + 1, -1);
        level_next.assign(size, -1);
        level_prev.assign(size, -1);
        next_active.assign(size, -1);
        for (int dir = 0; dir < 4; ++dir) {
            ghost_base[dir] = static_cast<int>(ghost_cells.size());
            for (int i = 0; i < side_length(dir); ++i) ghost_cells.push_back(ghost(dir, i));
        }
        ghost_label.assign(ghost_cells.size(), unreachable);
        ghost_sent.assign(ghost_cells.size(), 0);
        outer.assign(size, wall);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) outer[index(x, y)] = 0;
        outer_ghost.assign(ghost_cells.size(), unreachable);
        exit_sent.assign(ghost_cells.size(), 0);
        exit_capacity.assign(size, 0);
    }

    int index(int x, int y) const { return (y + 2) * stride + x + 2; }

    // Boundary cell number i on side dir, and the ghost facing it.
    int boundary(int dir, int i) const {
        switch (dir) {
        case LEFT: return index(0, i);
        case RIGHT: return index(width - 1, i);
        case UP: return index(i, 0);
        default: return index(i, height - 1);
        }
    }
    int ghost(int dir, int i) const { return boundary(dir, i) + offset[dir]; }
    int side_length(int dir) const { return dir == LEFT || dir == RIGHT ? height : width; }

    // Labels are computed breadth-first, one level per round across all
    // ranks: round k gives label k to every cell whose label is exactly k, so
    // each cell is labelled once. (The AI version lowered labels repeatedly as
    // better ghost labels arrived, redoing whole regions in many rounds.)
    //
    // Starts a labelling: cells with target capacity are the seeds of level 0.
    void start_labels() {
        seeds.clear();
        holders = 0;
        labelled_holders = 0;
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                if (label[u] == wall) continue;  // not taking part (mpi-opt-4)
                label[u] = unreachable;
                if (target[u] > 0) seeds.push_back(u);
                if (excess[u] > 0) ++holders;
            }
        std::fill(ghost_label.begin(), ghost_label.end(), unreachable);
    }

    // Gives label `level` to every unlabelled cell that reaches a seed inside
    // the block. Cells outside the block hold a wall value and are never entered.
    void expand(std::int32_t level) {
        for (int seed : seeds) {
            if (label[seed] != unreachable) continue;
            label[seed] = level;
            stack.push_back(seed);
            while (!stack.empty()) {
                int u = stack.back();
                stack.pop_back();
                if (excess[u] > 0) ++labelled_holders;
                for (int dir = 0; dir < 4; ++dir) {
                    int v = u + offset[dir];
                    if (label[v] == unreachable && res[dir ^ 1][v] > 0) {
                        label[v] = level;
                        stack.push_back(v);
                    }
                }
            }
        }
        seeds.clear();
    }

    // Cells holding excess, and those of them labelled so far, in this labelling.
    std::int64_t holders = 0, labelled_holders = 0;
    bool any_unlabelled_holder() const { return labelled_holders < holders; }
    bool any_labelled_holder() const { return labelled_holders > 0; }

    // The neighbour's boundary cell facing position i of side dir has label
    // `value`; it is final if it equals the current level. The boundary cell
    // here then reaches the next level, if it can send flow to it.
    void offer_ghost_label(int dir, int i, std::int32_t value, std::int32_t level) {
        if (value != level) return;
        ghost_label[ghost_base[dir] + i] = level;
        int u = boundary(dir, i);
        if (res[dir][u] > 0 && label[u] == unreachable) seeds.push_back(u);
    }

    bool has_seeds() const { return !seeds.empty(); }

    // Ends a labelling early: cells still unlabelled have some label above the
    // last level, not necessarily none, so they stay in play.
    void mark_pending() {
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (label[u] == unreachable) label[u] = pending;
    }

    // A new phase starts again with the search trees, and every cell may
    // take part until the first labels are known.
    void begin_phase() {
        use_push = false;
        received = true;
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) label[u] = outer[u] = 0;
    }

    // ---- mpi-opt-4: discharges inside the rank --------------------------------

    // Opens the cells of a discharge among the rank's regions: with band < 0,
    // every cell that may still reach target capacity somewhere (outer label
    // not unreachable); otherwise the cells of outer label `band`. The others
    // become walls until the next enter(). A drain (band < 0) keeps the
    // received flag, so a region that got no flow since its last drain skips
    // it as before; a push to exits changes the targets, so every region works.
    void enter(std::int32_t band) {
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                const bool open = band < 0 ? outer[u] != unreachable : outer[u] == band;
                label[u] = open ? 0 : wall;
            }
        if (band >= 0) received = true;
    }

    // ---- mpi-opt-4: outer labels, counting rank boundaries only ---------------
    //
    // The same breadth-first search as start_labels() and expand(), on outer
    // labels. Inside the rank a level spreads across region boundaries at the
    // same level (outer_offer() between regions of the rank, then
    // outer_expand() again, until nothing new is reached); only across a rank
    // boundary does the level go up by one.

    void outer_start() {
        outer_seeds.clear();
        outer_holders = 0;
        outer_labelled = 0;
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                outer[u] = unreachable;
                if (target[u] > 0) outer_seeds.push_back(u);
                if (excess[u] > 0) ++outer_holders;
            }
        std::fill(outer_ghost.begin(), outer_ghost.end(), unreachable);
    }

    void outer_expand(std::int32_t level) {
        for (std::size_t k = 0; k < outer_seeds.size(); ++k) {
            const int seed = outer_seeds[k];
            if (outer[seed] != unreachable) continue;
            outer[seed] = level;
            stack.push_back(seed);
            while (!stack.empty()) {
                const int u = stack.back();
                stack.pop_back();
                if (excess[u] > 0) ++outer_labelled;
                for (int dir = 0; dir < 4; ++dir) {
                    const int v = u + offset[dir];
                    if (outer[v] == unreachable && res[dir ^ 1][v] > 0) {
                        outer[v] = level;
                        stack.push_back(v);
                    }
                }
            }
        }
        outer_seeds.clear();
    }

    // The cell facing position i of side dir has outer label `value`; it is
    // final if it equals the current level. The boundary cell here then takes
    // that level (a region of the same rank: expanded at this level) or the
    // next (another rank: expanded at the next level), if it can send flow
    // across. Returns whether it became a seed.
    bool outer_offer(int dir, int i, std::int32_t value, std::int32_t level) {
        if (value != level) return false;
        outer_ghost[ghost_base[dir] + i] = level;
        const int u = boundary(dir, i);
        if (res[dir][u] <= 0 || outer[u] != unreachable) return false;
        outer_seeds.push_back(u);
        return true;
    }

    bool outer_has_seeds() const { return !outer_seeds.empty(); }
    bool any_outer_labelled_holder() const { return outer_labelled > 0; }
    bool any_outer_unlabelled_holder() const { return outer_labelled < outer_holders; }

    void outer_mark_pending() {
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (outer[u] == unreachable) outer[u] = pending;
    }

    // Outer labels of the cells holding excess (each once, unsorted).
    void outer_bands(std::vector<std::int32_t>& out) const {
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (excess[u] > 0 && outer[u] != unreachable && outer[u] != pending &&
                    std::find(out.begin(), out.end(), outer[u]) == out.end())
                    out.push_back(outer[u]);
    }

    // ---- mpi-opt-4: exits to the neighbouring ranks ----------------------------

    // Starts a push to the neighbouring ranks: nothing sent yet.
    void clear_exits() {
        std::fill(exit_sent.begin(), exit_sent.end(), 0);
        exits.clear();
    }

    // Every boundary cell on side dir (a side facing another rank) with outer
    // label `band` and residual capacity into a ghost of outer label `exit`
    // gets that capacity as target capacity. Band cells have no target
    // capacity of their own (cells with some are labelled 0, and band >= 1).
    // Returns whether there is any such exit.
    bool add_exits(int dir, std::int32_t band, std::int32_t exit) {
        bool any = false;
        for (int i = 0; i < side_length(dir); ++i) {
            const int g = ghost_base[dir] + i, u = boundary(dir, i);
            if (outer_ghost[g] != exit || outer[u] != band || res[dir][u] <= 0) continue;
            exits.push_back({u, dir, i});
            exit_capacity[u] += res[dir][u];
            target[u] += res[dir][u];
            any = true;
        }
        return any;
    }

    // After the discharge: what each exit cell took goes across its arcs (a
    // corner cell may have two, used in the order they were added), and the
    // exits' target capacity goes. The discharge never touches an arc into a
    // ghost, so the arcs still have the capacity the exits were given.
    void settle_exits() {
        for (const Exit& e : exits)
            if (exit_capacity[e.cell] > 0) {
                target[e.cell] = exit_capacity[e.cell] - target[e.cell];  // now: what it took
                exit_capacity[e.cell] = 0;
            }
        for (const Exit& e : exits) {
            const Flow flow = std::min<Flow>(target[e.cell], res[e.dir][e.cell]);
            res[e.dir][e.cell] -= static_cast<std::int32_t>(flow);
            exit_sent[ghost_base[e.dir] + e.position] += flow;
            target[e.cell] -= flow;
        }
        exits.clear();
    }

    // Flow sent across side dir at position i through the exits since clear_exits().
    Flow exit_flow(int dir, int i) const { return exit_sent[ghost_base[dir] + i]; }

    std::vector<std::int32_t> outer;  // outer labels (rank boundaries to the nearest target)

    // Moves as much excess as possible into target capacity inside the block.
    // Does nothing if the block drained before and has received no flow since:
    // sending excess out to ghosts only adds residual arcs between cells the
    // excess could already reach, so it never opens a path to a target.
    void drain_local() {
        if (!received) return;
        received = false;
        prepare(true);
        in_drain = true;
        drain_to_targets();
        in_drain = false;
    }

    // Whether flow arrived since the last drain (mpi-opt-4: a rank whose
    // regions all drained and received nothing since skips its drain).
    bool has_received() const { return received; }

    // Flow arriving from the neighbour across side dir at position i.
    void receive(int dir, int i, Flow flow) {
        if (flow == 0) return;
        int u = boundary(dir, i);
        excess[u] += flow;
        res[dir][u] += static_cast<std::int32_t>(flow);
        received = true;
    }

    // With fresh labels: moves excess that cannot reach a target here into
    // ghosts, one label at a time. Excess at label L moves only through cells
    // labelled L (every path from it to a ghost labelled L - 1 stays at label
    // L): first into ghosts labelled L - 1, then what is left into ghosts
    // labelled L. Flow never moves uphill, and the reverse arcs it leaves join
    // cells of equal label, so they never shorten another cell's distance:
    // labels only grow from sweep to sweep, and excess no longer wanders
    // between blocks for dozens of sweeps as when it could go anywhere. Flow
    // sent to a ghost is left in outflow(). Nothing to do without labelled
    // excess.
    void push_to_ghosts() {
        std::fill(ghost_sent.begin(), ghost_sent.end(), 0);
        pushed = labelled_holders > 0;
        if (!pushed) return;
        bands.clear();
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (excess[u] > 0 && label[u] >= 0 && label[u] != unreachable && label[u] != pending &&
                    std::find(bands.begin(), bands.end(), label[u]) == bands.end())
                    bands.push_back(label[u]);
        for (int sideways = 0; sideways <= (allow_sideways ? 1 : 0); ++sideways) {
            // Downhill first: band L into ghosts labelled L - 1. Then, if
            // allowed, what is left in band L into ghosts labelled L, still
            // through band L only (labels still never decrease).
            ghosts.clear();
            for (std::size_t k = 0; k < ghost_cells.size(); ++k)
                if (ghost_label[k] != unreachable &&
                    std::find(bands.begin(), bands.end(), ghost_label[k] + 1 - sideways) != bands.end())
                    ghosts.push_back({ghost_label[k], static_cast<int>(k)});
            std::sort(ghosts.begin(), ghosts.end());
            for (std::size_t first = 0; first < ghosts.size();) {
                const std::int32_t level = ghosts[first].first;
                std::size_t last = first;
                while (last < ghosts.size() && ghosts[last].first == level) ++last;
                prepare(false, level + 1 - sideways);
                if (remaining > 0) {
                    for (std::size_t k = first; k < last; ++k) {
                        int g = ghost_cells[ghosts[k].second];
                        target[g] = ghost_capacity - ghost_sent[ghosts[k].second];
                        cell[g] = 1;
                        if (!use_push) make_root(g, to_target);
                    }
                    drain_to_targets();
                    for (std::size_t k = first; k < last; ++k)
                        ghost_sent[ghosts[k].second] = ghost_capacity - target[ghost_cells[ghosts[k].second]];
                }
                first = last;
            }
        }
    }
    bool allow_sideways = true;  // GRID_CUT_SIDEWAYS=0 turns the second step off (ablation)

    // Flow sent across side dir at position i during the last push_to_ghosts.
    Flow outflow(int dir, int i) const { return pushed ? ghost_sent[ghost_base[dir] + i] : 0; }

    const int width, height, stride;
    std::vector<std::int32_t> res[4];
    std::vector<Flow> excess, target;
    std::vector<std::int32_t> label;
    EngineStatistics stats;

private:
    static constexpr std::uint8_t vacant = 0, from_excess = 1, to_target = 2, blocked = 3;
    static constexpr std::uint8_t root = 4, orphan = 5, none = 6;
    static constexpr Flow ghost_capacity = Flow{1} << 60;
public:
    // Work per cell that the search trees may spend in one discharge before
    // the rank switches to push-relabel.
    std::int64_t tree_budget_per_cell = 150;
    // Switch earlier once the trees spent this much per cell and each
    // augmentation costs more than long_path_work steps on average.
    std::int64_t long_path_after_per_cell = 8;
    std::int64_t long_path_work = 1000;
    std::int64_t long_path_after_per_cell_push = 50;  // during a ghost push

private:

    // Resets the engines for a new discharge. Cells that cannot reach any
    // target take no part, nor, given a band, cells with another label. With
    // local_targets, cells with target capacity are roots of target trees;
    // otherwise only ghosts will be.
    void prepare(bool local_targets, std::int32_t band = -1) {
        if (debug_switch && tree_work > 0)
            std::fprintf(stderr, "search %s cells %lld work %lld adopt %lld augment %lld switched %d\n",
                         in_drain_last ? "drain" : "push ", static_cast<long long>(width) * height,
                         static_cast<long long>(tree_work), static_cast<long long>(adopt_work),
                         static_cast<long long>(augmentations_here), use_push ? 1 : 0);
        stats.tree_work += tree_work;
        tree_work = 0;
        adopt_work = 0;
        in_drain_last = local_targets;
        augmentations_here = 0;
        active.clear();
        head = 0;
        clock = 0;
        remaining = 0;
        for (int g : ghost_cells) {
            res[0][g] = res[1][g] = res[2][g] = res[3][g] = 0;
            target[g] = 0;
            stamp[g] = 0;
            cell[g] = 0;
            tree[g] = blocked;
            queued[g] = 0;
        }
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                stamp[u] = 0;
                queued[u] = 0;
                if (label[u] == wall || (band < 0 ? label[u] == unreachable : label[u] != band)) {
                    cell[u] = 0;
                    tree[u] = blocked;
                    continue;
                }
                cell[u] = 1;
                parent[u] = none;
                tree[u] = vacant;
                if (excess[u] > 0 && target[u] > 0) {
                    Flow direct = std::min(excess[u], target[u]);
                    excess[u] -= direct;
                    target[u] -= direct;
                }
            }
        if (local_targets) push_to_neighbours();
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                if (!cell[u]) continue;
                remaining += excess[u];
                if (excess[u] > 0) make_root(u, from_excess);
                else if (local_targets && target[u] > 0) make_root(u, to_target);
            }
    }

    // Sends excess along single arcs into neighbours with target capacity.
    // On grids with terminal capacity everywhere (noise, segmentation) this
    // settles much of the flow at a few operations per cell, before any search
    // tree is grown; the trees then only look for the longer paths.
    void push_to_neighbours() {
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                if (excess[u] <= 0) continue;
                for (int dir = 0; dir < 4; ++dir) {
                    int v = u + offset[dir];
                    if (!cell[v] || target[v] <= 0 || res[dir][u] <= 0) continue;
                    Flow flow = std::min({excess[u], target[v], static_cast<Flow>(res[dir][u])});
                    res[dir][u] -= static_cast<std::int32_t>(flow);
                    res[dir ^ 1][v] += static_cast<std::int32_t>(flow);
                    excess[u] -= flow;
                    target[v] -= flow;
                    if (excess[u] == 0) break;
                }
            }
    }

    void activate(int u) {
        if (!queued[u]) {
            queued[u] = 1;
            active.push_back(u);
        }
    }

    void make_root(int u, std::uint8_t which) {
        tree[u] = which;
        parent[u] = root;
        stamp[u] = clock;
        depth[u] = 1;
        activate(u);
    }

    // Residual capacity of the tree arc between u and its neighbour in dir,
    // oriented the way flow would travel in the tree of u.
    std::int32_t link(std::uint8_t which, int u, int dir) const {
        return which == from_excess ? res[dir ^ 1][u + offset[dir]] : res[dir][u];
    }

    void drain_to_targets() {
        if (!use_push) search_trees();
        if (use_push) push_relabel();
    }

    // Search trees are fast while augmenting paths are short. When every
    // augmentation costs a long walk (flow crossing much of the block), they
    // degrade badly and push-relabel is far better, so the rank switches as
    // soon as the trees have done some work and paths are clearly long.
    bool trees_too_slow() const {
        const std::int64_t cells = static_cast<std::int64_t>(width) * height;
        if (tree_work > cells * tree_budget_per_cell) return true;
        const std::int64_t after = in_drain ? long_path_after_per_cell : long_path_after_per_cell_push;
        return tree_work > cells * after && tree_work > long_path_work * (augmentations_here + 1);
    }

    void search_trees() {
        while (head < active.size() && remaining > 0) {
            if ((tree_work & 1023) == 0 && trees_too_slow()) {
                use_push = true;
                ++stats.switches;
                return;
            }
            ++tree_work;
            int p = active[head];
            std::uint8_t which = tree[p];
            bool found = false;
            if (which == from_excess || which == to_target) {
                for (int dir = 0; dir < 4; ++dir) {
                    int q = p + offset[dir];
                    if (tree[q] == blocked) continue;
                    std::int32_t capacity = which == from_excess ? res[dir][p] : res[dir ^ 1][q];
                    if (capacity <= 0) continue;
                    if (tree[q] == vacant) {
                        tree[q] = which;
                        parent[q] = static_cast<std::uint8_t>(dir ^ 1);
                        stamp[q] = stamp[p];
                        depth[q] = depth[p] + 1;
                        activate(q);
                    } else if (tree[q] != which) {
                        ++clock;
                        if (which == from_excess) augment(p, dir);
                        else augment(q, dir ^ 1);
                        adopt();
                        found = true;
                        break;
                    } else if (stamp[q] <= stamp[p] && depth[q] > depth[p] + 1) {
                        parent[q] = static_cast<std::uint8_t>(dir ^ 1);
                        stamp[q] = stamp[p];
                        depth[q] = depth[p] + 1;
                    }
                }
            }
            if (!found) {
                queued[p] = 0;
                ++head;
                if (head > 4096 && head * 2 > active.size()) {
                    active.erase(active.begin(), active.begin() + static_cast<std::ptrdiff_t>(head));
                    head = 0;
                }
            }
        }
    }

    void cut_off(int u) {
        parent[u] = orphan;
        orphans.push_back(u);
    }

    // Sends flow along excess-root -> ... -> s -> (s + dir) -> ... -> target-root.
    void augment(int s, int dir) {
        int t = s + offset[dir];
        Flow amount = res[dir][s];
        int u = s;
        for (; parent[u] != root; u += offset[parent[u]]) amount = std::min<Flow>(amount, link(from_excess, u, parent[u]));
        amount = std::min(amount, excess[u]);
        const int source_root = u;
        for (u = t; parent[u] != root; u += offset[parent[u]]) amount = std::min<Flow>(amount, res[parent[u]][u]);
        amount = std::min(amount, target[u]);
        const int target_root = u;

        const std::int32_t pushed = static_cast<std::int32_t>(amount);
        res[dir][s] -= pushed;
        res[dir ^ 1][t] += pushed;
        for (u = s; parent[u] != root;) {
            int step = parent[u], v = u + offset[step];
            res[step ^ 1][v] -= pushed;
            res[step][u] += pushed;
            if (res[step ^ 1][v] == 0) cut_off(u);
            u = v;
        }
        for (u = t; parent[u] != root;) {
            int step = parent[u], v = u + offset[step];
            res[step][u] -= pushed;
            res[step ^ 1][v] += pushed;
            if (res[step][u] == 0) cut_off(u);
            u = v;
        }
        ++stats.augmentations;
        ++augmentations_here;
        excess[source_root] -= amount;
        remaining -= amount;
        if (excess[source_root] == 0) cut_off(source_root);
        target[target_root] -= amount;
        if (target[target_root] == 0) cut_off(target_root);
    }

    // Finds a new parent for every orphan, or frees it.
    void adopt() {
        for (std::size_t next = 0; next < orphans.size(); ++next) {
            const int u = orphans[next];
            ++tree_work;
            ++adopt_work;
            ++stats.orphans;
            const std::uint8_t which = tree[u];
            int best = -1;
            std::int32_t best_depth = unreachable;
            for (int dir = 0; dir < 4; ++dir) {
                int q = u + offset[dir];
                if (tree[q] != which || link(which, u, dir) <= 0) continue;
                // Walk to the origin to make sure q is still connected to a root.
                std::int32_t length = 0;
                int v = q;
                while (true) {
                    if (stamp[v] == clock) {
                        length += depth[v];
                        break;
                    }
                    ++tree_work;
                    ++adopt_work;
                    std::uint8_t step = parent[v];
                    ++length;
                    if (step == root) {
                        stamp[v] = clock;
                        depth[v] = 1;
                        break;
                    }
                    if (step == orphan || step == none) {
                        length = unreachable;
                        break;
                    }
                    v += offset[step];
                }
                if (length == unreachable) continue;
                if (length < best_depth) {
                    best_depth = length;
                    best = dir;
                }
                for (v = q; stamp[v] != clock; v += offset[parent[v]]) {
                    stamp[v] = clock;
                    depth[v] = length--;
                }
            }
            if (best >= 0) {
                parent[u] = static_cast<std::uint8_t>(best);
                stamp[u] = clock;
                depth[u] = best_depth + 1;
                continue;
            }
            for (int dir = 0; dir < 4; ++dir) {
                int q = u + offset[dir];
                if (tree[q] != which) continue;
                if (link(which, u, dir) > 0) activate(q);
                if (parent[q] == (dir ^ 1)) cut_off(q);
            }
            tree[u] = vacant;
            parent[u] = none;
        }
        orphans.clear();
    }

    // ---- push-relabel --------------------------------------------------------
    // Every cell with a finite height is in the doubly linked list of its
    // height; active cells are also on a stack per height (checked lazily).

    void push_active(int u) {
        int h = distance[u];
        next_active[u] = bucket[h];
        bucket[h] = u;
        highest = std::max(highest, h);
    }

    void level_insert(int u, int h) {
        level_prev[u] = -1;
        level_next[u] = level_head[h];
        if (level_head[h] >= 0) level_prev[level_head[h]] = u;
        level_head[h] = u;
        ++count[h];
    }

    void level_remove(int u, int h) {
        if (level_prev[u] >= 0) level_next[level_prev[u]] = level_next[u];
        else level_head[h] = level_next[u];
        if (level_next[u] >= 0) level_prev[level_next[u]] = level_prev[u];
        --count[h];
    }

    // Exact distances to the enabled targets, by breadth-first search.
    void global_relabel() {
        ++stats.global_relabels;
        for (int u : order) distance[u] = limit;
        for (std::int32_t h = 0; h <= top; ++h) {
            bucket[h] = -1;
            level_head[h] = -1;
            count[h] = 0;
        }
        order.clear();
        auto seed = [&](int u) {
            if (cell[u] && target[u] > 0) {
                distance[u] = 1;
                order.push_back(u);
            }
        };
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) seed(u);
        for (const auto& entry : ghosts) seed(ghost_cells[entry.second]);
        highest = 0;
        for (std::size_t k = 0; k < order.size(); ++k) {
            int u = order[k];
            level_insert(u, distance[u]);
            if (excess[u] > 0) push_active(u);
            for (int dir = 0; dir < 4; ++dir) {
                int v = u + offset[dir];
                if (cell[v] && distance[v] == limit && res[dir ^ 1][v] > 0) {
                    distance[v] = distance[u] + 1;
                    order.push_back(v);
                }
            }
        }
        top = order.empty() ? 0 : distance[order.back()];
        work = 0;
    }

    // Removes every cell above an empty height; none of them can reach a target.
    void gap(int empty) {
        ++stats.gaps;
        for (std::int32_t h = empty + 1; h <= top; ++h) {
            for (int u = level_head[h]; u >= 0; u = level_next[u]) distance[u] = limit;
            level_head[h] = -1;
            count[h] = 0;
            bucket[h] = -1;
        }
        top = empty - 1;
        highest = std::min(highest, top);
    }

    void push_relabel() {
        bool any = false;
        for (int y = 0; y < height && !any; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (excess[u] > 0 && cell[u]) { any = true; break; }
        if (!any) return;
        global_relabel();
        const std::int64_t budget = static_cast<std::int64_t>(width) * height * 8 + 16;
        while (highest > 0) {
            int u = bucket[highest];
            if (u < 0) {
                --highest;
                continue;
            }
            bucket[highest] = next_active[u];
            if (distance[u] != highest || excess[u] <= 0) continue;
            discharge_cell(u);
            if (work > budget) global_relabel();
        }
        remaining = 0;
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (cell[u]) remaining += excess[u];
    }

    void discharge_cell(int u) {
        while (excess[u] > 0) {
            const int h = distance[u];
            if (target[u] > 0 && h == 1) {
                Flow amount = std::min(excess[u], target[u]);
                excess[u] -= amount;
                target[u] -= amount;
                if (excess[u] == 0) return;
            }
            std::int32_t lowest = limit - 1;
            for (int dir = 0; dir < 4; ++dir) {
                std::int32_t capacity = res[dir][u];
                if (capacity <= 0) continue;
                int v = u + offset[dir];
                if (!cell[v]) continue;
                if (distance[v] == h - 1) {
                    std::int32_t pushed = static_cast<std::int32_t>(std::min<Flow>(capacity, excess[u]));
                    res[dir][u] -= pushed;
                    res[dir ^ 1][v] += pushed;
                    excess[u] -= pushed;
                    if (target[v] >= ghost_capacity / 2) {
                        target[v] -= pushed;  // a ghost: flow to send
                    } else {
                        if (excess[v] == 0) push_active(v);
                        excess[v] += pushed;
                    }
                    if (excess[u] == 0) return;
                } else {
                    lowest = std::min(lowest, distance[v]);
                }
            }
            if (excess[u] == 0) return;
            std::int32_t raised = target[u] > 0 ? 1 : lowest + 1;
            work += 12;
            stats.push_work += 12;
            if (raised <= h) raised = h + 1;
            level_remove(u, h);
            if (count[h] == 0) {
                // u was the last cell at its height: everything above is cut off.
                distance[u] = limit;
                gap(h);
                return;
            }
            if (raised >= limit) {
                distance[u] = limit;
                return;
            }
            distance[u] = raised;
            level_insert(u, raised);
            top = std::max(top, raised);
        }
    }

    int offset[4];
    int ghost_base[4];
    std::vector<int> ghost_cells;
    std::vector<std::int32_t> ghost_label;
    bool received = true, pushed = false;
    // In a ghost push every path ends on the boundary, so paths look long even
    // when the trees are the better engine: on noise such a push costs 1 000
    // to 30 000 steps per augmentation but ends within about 30 steps per
    // cell, and push-relabel would take half as long again. So the switch
    // waits for 50 steps per cell there (transit's pushes go on to 150).
    bool in_drain = false;
    bool in_drain_last = false;
    std::int64_t adopt_work = 0;
public:
    bool debug_switch = false;
private:
    std::vector<Flow> ghost_sent;      // per ghost position: flow sent in the last push
    // mpi-opt-4: outer labels of the ghosts, flow sent through exits, exits.
    struct Exit {
        int cell, dir, position;
    };
    std::vector<std::int32_t> outer_ghost;
    std::vector<Flow> exit_sent, exit_capacity;
    std::vector<Exit> exits;
    std::vector<int> outer_seeds;
    std::int64_t outer_holders = 0, outer_labelled = 0;
    std::vector<std::int32_t> bands;   // labels of the cells holding excess, for push_to_ghosts
    std::vector<std::uint8_t> cell;
    std::vector<std::int32_t> distance, count;
    std::vector<int> bucket, next_active, level_head, level_next, level_prev;
    std::vector<int> order;
    std::int32_t limit = 0, top = 0;
    int highest = 0;
    std::int64_t work = 0;

    std::int64_t tree_work = 0;  // in the current discharge
    std::int64_t augmentations_here = 0;
    bool use_push = false;
    std::vector<std::uint8_t> tree, parent, queued;
    std::vector<std::int32_t> stamp, depth;
    std::vector<int> active, orphans, stack, seeds;
    std::vector<std::pair<std::int32_t, int>> ghosts;
    std::size_t head = 0;
    std::int32_t clock = 0;
    Flow remaining = 0;
};

}  // namespace gridcut
