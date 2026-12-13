#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Capacity = std::int64_t;
using Cell = std::array<Capacity, 4>;

constexpr std::int64_t max_cells = 1000000;
constexpr Capacity max_capacity = 1000000000;

struct Instance {
    int width = 0;
    int height = 0;
    std::vector<Cell> cells;
};

std::int64_t read_integer(std::istream& input, const char* field) {
    std::string token;
    if (!(input >> token)) throw std::runtime_error(std::string("missing ") + field);
    std::int64_t value = 0;
    const char* end = token.data() + token.size();
    auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error(std::string("invalid integer for ") + field);
    return value;
}

Instance read_instance(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open instance file");
    std::int64_t width = read_integer(input, "width");
    std::int64_t height = read_integer(input, "height");
    if (width < 1 || height < 1 || width > max_cells || height > max_cells / width)
        throw std::runtime_error("invalid grid dimensions");
    Instance instance;
    instance.width = static_cast<int>(width);
    instance.height = static_cast<int>(height);
    instance.cells.resize(static_cast<std::size_t>(width * height));
    const int cells = static_cast<int>(instance.cells.size());
    for (int u = 0; u < cells; ++u) {
        Cell& cell = instance.cells[u];
        for (Capacity& value : cell) {
            value = read_integer(input, "capacity");
            if (value < 0 || value > max_capacity) throw std::runtime_error("capacity out of range");
        }
        bool last_column = u % instance.width == instance.width - 1;
        bool last_row = u / instance.width == instance.height - 1;
        if ((last_column && cell[2] != 0) || (last_row && cell[3] != 0))
            throw std::runtime_error("edge leaves the grid");
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("unexpected data after the grid");
    return instance;
}

struct Arc {
    int to;
    int reverse;
    Capacity residual;
};

class Network {
public:
    explicit Network(int vertices) : arcs(vertices), level(vertices), next(vertices) {}

    int connect(int from, int to, Capacity forward, Capacity backward) {
        int index = static_cast<int>(arcs[from].size());
        int reverse = static_cast<int>(arcs[to].size());
        arcs[from].push_back({to, reverse, forward});
        arcs[to].push_back({from, index, backward});
        return index;
    }

    Capacity max_flow(int source, int sink) {
        Capacity total = 0;
        while (assign_levels(source, sink)) {
            std::fill(next.begin(), next.end(), 0);
            for (Capacity amount = augment(source, sink); amount > 0; amount = augment(source, sink))
                total += amount;
        }
        return total;
    }

    bool reached(int vertex) const { return level[vertex] >= 0; }

    Capacity residual(int vertex, int index) const { return arcs[vertex][index].residual; }

private:
    bool assign_levels(int source, int sink) {
        std::fill(level.begin(), level.end(), -1);
        std::queue<int> pending;
        level[source] = 0;
        pending.push(source);
        while (!pending.empty()) {
            int u = pending.front();
            pending.pop();
            for (const Arc& arc : arcs[u]) {
                if (arc.residual > 0 && level[arc.to] < 0) {
                    level[arc.to] = level[u] + 1;
                    pending.push(arc.to);
                }
            }
        }
        return level[sink] >= 0;
    }

    bool admissible(int u, const Arc& arc) const {
        return arc.residual > 0 && level[arc.to] == level[u] + 1;
    }

    Capacity augment(int source, int sink) {
        path.clear();
        int u = source;
        while (u != sink) {
            const std::vector<Arc>& list = arcs[u];
            int& i = next[u];
            while (i < static_cast<int>(list.size()) && !admissible(u, list[i])) ++i;
            if (i < static_cast<int>(list.size())) {
                path.push_back(u);
                u = list[i].to;
            } else if (path.empty()) {
                return 0;
            } else {
                u = path.back();
                path.pop_back();
                ++next[u];
            }
        }
        Capacity amount = std::numeric_limits<Capacity>::max();
        for (int v : path) amount = std::min(amount, arcs[v][next[v]].residual);
        for (int v : path) {
            Arc& arc = arcs[v][next[v]];
            arc.residual -= amount;
            arcs[arc.to][arc.reverse].residual += amount;
        }
        return amount;
    }

    std::vector<std::vector<Arc>> arcs;
    std::vector<int> level;
    std::vector<int> next;
    std::vector<int> path;
};

struct Solution {
    Capacity value = 0;
    std::vector<char> side;
    std::vector<Cell> flows;
};

Solution solve(const Instance& instance) {
    const int cells = static_cast<int>(instance.cells.size());
    const int source = cells;
    const int sink = cells + 1;
    Network network(cells + 2);
    std::vector<std::array<int, 4>> arc(cells);
    for (int u = 0; u < cells; ++u) {
        const Cell& c = instance.cells[u];
        arc[u][0] = network.connect(source, u, c[0], 0);
        arc[u][1] = network.connect(u, sink, c[1], 0);
        if (c[2] > 0) arc[u][2] = network.connect(u, u + 1, c[2], c[2]);
        if (c[3] > 0) arc[u][3] = network.connect(u, u + instance.width, c[3], c[3]);
    }
    Solution solution;
    solution.value = network.max_flow(source, sink);
    solution.side.resize(cells);
    solution.flows.resize(cells);
    for (int u = 0; u < cells; ++u) {
        const Cell& c = instance.cells[u];
        solution.side[u] = network.reached(u);
        solution.flows[u][0] = c[0] - network.residual(source, arc[u][0]);
        for (int k = 1; k < 4; ++k)
            if (c[k] > 0) solution.flows[u][k] = c[k] - network.residual(u, arc[u][k]);
    }
    return solution;
}

}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    try {
        if (argc != 2) throw std::runtime_error("usage: grid_cut INSTANCE");
        Instance instance = read_instance(argv[1]);
        const auto start = std::chrono::steady_clock::now();
        Solution solution = solve(instance);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "value " << solution.value << '\n';
        for (std::size_t u = 0; u < instance.cells.size(); ++u) {
            std::cout << static_cast<int>(solution.side[u]);
            for (Capacity flow : solution.flows[u]) std::cout << ' ' << flow;
            std::cout << '\n';
        }
        std::cout.flush();
        std::cerr << "solve_seconds " << std::setprecision(12) << elapsed.count() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
