// One rank's block of the grid and the two engines that discharge it.
//
// A discharge starts with augmenting paths on search trees (Boykov and
// Kolmogorov). That is very fast while paths are short, but it degenerates when
// flow has to cross a large part of the block. Once its work exceeds a budget,
// the rank continues the phase with highest-label push-relabel (global and gap
// relabelling) from the same residual graph.
//
// Cells are stored row by row inside a two-cell margin. The inner margin layer
// holds "ghosts": copies of the neighbouring rank's boundary cells, used as
// absorbing targets during a discharge. A residual capacity always belongs to
// the tail of its arc, so res[dir][u] lives on the rank that owns u.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace gridcut {

using Flow = std::int64_t;

// Directions come in opposite pairs, so the reverse of dir is dir ^ 1.
enum Direction { LEFT = 0, RIGHT = 1, UP = 2, DOWN = 3 };

constexpr std::int32_t unreachable = std::numeric_limits<std::int32_t>::max();

class Region {
public:
    Region(int width, int height) : width(width), height(height), stride(width + 4) {
        const std::size_t size = static_cast<std::size_t>(stride) * (height + 4);
        for (auto& arcs : res) arcs.assign(size, 0);
        excess.assign(size, 0);
        target.assign(size, 0);
        label.assign(size, unreachable);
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
        next_active.assign(size, -1);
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

    // Recomputes every label from scratch: cells with target capacity are at 0.
    void reset_labels() {
        std::fill(label.begin(), label.end(), unreachable);
        seeds.clear();
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                int u = index(x, y);
                if (target[u] > 0) seeds.push_back({0, u});
            }
    }

    // Registers a new ghost label; the boundary cell may improve because of it.
    void offer_ghost_label(int dir, int i, std::int32_t value) {
        int g = ghost(dir, i);
        if (value >= label[g]) return;
        label[g] = value;
        int u = boundary(dir, i);
        if (res[dir][u] > 0 && value + 1 < label[u]) seeds.push_back({value + 1, u});
    }

    // Lowers labels from the pending seeds. A step inside the block costs
    // nothing and a step into another block costs one. Returns whether the
    // label of any boundary cell changed.
    bool propagate_labels() {
        std::sort(seeds.begin(), seeds.end());
        bool changed = false;
        for (const auto& [level, seed] : seeds) {
            if (label[seed] <= level) continue;
            stack.assign(1, seed);
            label[seed] = level;
            while (!stack.empty()) {
                int u = stack.back();
                stack.pop_back();
                int x = u % stride - 2, y = u / stride - 2;
                if (x == 0 || y == 0 || x == width - 1 || y == height - 1) changed = true;
                const bool inside[4] = {x > 0, x + 1 < width, y > 0, y + 1 < height};
                for (int dir = 0; dir < 4; ++dir) {
                    if (!inside[dir]) continue;
                    int v = u + offset[dir];
                    if (label[v] > level && res[dir ^ 1][v] > 0) {
                        label[v] = level;
                        stack.push_back(v);
                    }
                }
            }
        }
        seeds.clear();
        return changed;
    }

    bool has_active_excess() const {
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u)
                if (excess[u] > 0 && label[u] != unreachable) return true;
        return false;
    }

    // A new phase starts again with the search trees.
    void begin_phase() { use_push = false; }

    // Moves as much excess as possible into target capacity, then into ghosts in
    // order of increasing ghost label. Flow sent to a ghost is left in outflow().
    void discharge() {
        active.clear();
        head = 0;
        clock = 0;
        remaining = 0;
        tree_work = 0;
        std::fill(tree.begin(), tree.end(), blocked);
        std::fill(queued.begin(), queued.end(), 0);
        std::fill(cell.begin(), cell.end(), 0);
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) {
                stamp[u] = 0;
                // A cell that cannot reach any target takes no part at all.
                if (label[u] == unreachable) continue;
                cell[u] = 1;
                parent[u] = none;
                tree[u] = vacant;
                if (excess[u] > 0 && target[u] > 0) {
                    Flow direct = std::min(excess[u], target[u]);
                    excess[u] -= direct;
                    target[u] -= direct;
                }
                remaining += excess[u];
                if (excess[u] > 0) make_root(u, from_excess);
                else if (target[u] > 0) make_root(u, to_target);
            }

        ghosts.clear();
        for (int dir = 0; dir < 4; ++dir)
            for (int i = 0; i < side_length(dir); ++i) {
                int g = ghost(dir, i);
                res[dir ^ 1][g] = 0;
                target[g] = 0;
                stamp[g] = 0;
                if (label[g] != unreachable) ghosts.push_back({label[g], g});
            }
        std::sort(ghosts.begin(), ghosts.end());

        drain_to_targets();
        for (std::size_t first = 0; first < ghosts.size() && has_active_excess();) {
            std::size_t last = first;
            for (; last < ghosts.size() && ghosts[last].first == ghosts[first].first; ++last) {
                int g = ghosts[last].second;
                target[g] = ghost_capacity;
                cell[g] = 1;
                if (!use_push) make_root(g, to_target);
            }
            first = last;
            drain_to_targets();
        }
    }

    // Flow sent across side dir at position i during the last discharge.
    Flow outflow(int dir, int i) const {
        int g = ghost(dir, i);
        return cell[g] ? ghost_capacity - target[g] : 0;
    }

    const int width, height, stride;
    std::vector<std::int32_t> res[4];
    std::vector<Flow> excess, target;
    std::vector<std::int32_t> label;

private:
    static constexpr std::uint8_t vacant = 0, from_excess = 1, to_target = 2, blocked = 3;
    static constexpr std::uint8_t root = 4, orphan = 5, none = 6;
    static constexpr Flow ghost_capacity = Flow{1} << 60;
    // Work per cell that the search trees may spend in one discharge before the
    // rank switches to push-relabel.
    static constexpr std::int64_t tree_budget_per_cell = 150;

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

    void search_trees() {
        const std::int64_t budget = static_cast<std::int64_t>(width) * height * tree_budget_per_cell;
        while (head < active.size() && remaining > 0) {
            if (tree_work > budget) {
                use_push = true;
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

    void push_active(int u) {
        int h = distance[u];
        next_active[u] = bucket[h];
        bucket[h] = u;
        highest = std::max(highest, h);
    }

    // Exact distances to the enabled targets, by breadth-first search.
    void global_relabel() {
        order.clear();
        std::fill(distance.begin(), distance.end(), limit);
        auto seed = [&](int u) {
            if (cell[u] && target[u] > 0) {
                distance[u] = 1;
                order.push_back(u);
            }
        };
        for (int y = 0; y < height; ++y)
            for (int u = index(0, y), end = u + width; u < end; ++u) seed(u);
        for (const auto& [level, g] : ghosts) seed(g);
        std::fill(bucket.begin(), bucket.end(), -1);
        std::fill(count.begin(), count.end(), 0);
        highest = 0;
        for (std::size_t k = 0; k < order.size(); ++k) {
            int u = order[k];
            ++count[distance[u]];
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
        for (int u : order)
            if (distance[u] > empty && distance[u] < limit) {
                --count[distance[u]];
                distance[u] = limit;
            }
        for (int h = empty; h <= top; ++h) bucket[h] = -1;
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
            if (distance[u] != highest) continue;
            discharge_cell(u);
            if (work > budget) global_relabel();
        }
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
            if (raised <= h) raised = h + 1;
            --count[h];
            if (raised >= limit) {
                distance[u] = limit;
            } else {
                distance[u] = raised;
                ++count[raised];
                top = std::max(top, raised);
            }
            if (count[h] == 0) {
                gap(h);
                if (distance[u] != limit) --count[distance[u]];
                distance[u] = limit;
            }
            if (distance[u] == limit) return;
        }
    }

    int offset[4];
    std::vector<std::uint8_t> cell;
    std::vector<std::int32_t> distance, count;
    std::vector<int> bucket, next_active;
    std::vector<int> order;
    std::int32_t limit = 0, top = 0;
    int highest = 0;
    std::int64_t work = 0, tree_work = 0;
    bool use_push = false;
    std::vector<std::uint8_t> tree, parent, queued;
    std::vector<std::int32_t> stamp, depth;
    std::vector<int> active, orphans, stack;
    std::vector<std::pair<std::int32_t, int>> seeds, ghosts;
    std::size_t head = 0;
    std::int32_t clock = 0;
    Flow remaining = 0;
};

}
