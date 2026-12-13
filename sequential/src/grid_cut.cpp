#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using Capacity = std::int64_t;
using Cell = std::array<Capacity, 4>;

struct Instance {
    int width, height;
    std::vector<Cell> cells;
};

Instance read_instance(const char* path) {
    std::ifstream input(path);
    std::string token;
    auto integer = [&]() -> std::int64_t {
        if (!(input >> token)) throw std::runtime_error("missing integer");
        std::int64_t value;
        const char* end = token.data() + token.size();
        auto parsed = std::from_chars(token.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::runtime_error("invalid integer");
        return value;
    };
    std::int64_t width = integer(), height = integer();
    if (width < 1 || width > 1000000 || height < 1 || height > 1000000 / width)
        throw std::runtime_error("invalid grid dimensions");
    Instance instance{int(width), int(height), std::vector<Cell>(width * height)};
    for (int i = 0; i < width * height; ++i) {
        Cell& cell = instance.cells[i];
        for (Capacity& value : cell) {
            value = integer();
            if (value < 0 || value > 1000000000) throw std::runtime_error("invalid capacity");
        }
        if ((i % width == width - 1 && cell[2]) || (i / width == height - 1 && cell[3]))
            throw std::runtime_error("an edge leaves the grid");
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("unexpected trailing input");
    return instance;
}

struct Edge {
    int to, reverse;
    Capacity residual;
};

class Network {
public:
    explicit Network(int size) : edges(size) {}

    int connect(int from, int to, Capacity forward, Capacity backward = 0) {
        int index = edges[from].size();
        int reverse = edges[to].size();
        edges[from].push_back({to, reverse, forward});
        edges[to].push_back({from, index, backward});
        return index;
    }

    Capacity max_flow(int source, int sink) {
        std::vector<int> height(edges.size()), current(edges.size());
        std::vector<Capacity> excess(edges.size());
        std::queue<int> active;
        height[source] = edges.size();
        auto push = [&](int from, Edge& edge, Capacity amount) {
            if (edge.to != source && edge.to != sink && excess[edge.to] == 0)
                active.push(edge.to);
            edge.residual -= amount;
            edges[edge.to][edge.reverse].residual += amount;
            excess[from] -= amount;
            excess[edge.to] += amount;
        };
        for (Edge& edge : edges[source])
            if (edge.residual > 0) push(source, edge, edge.residual);
        while (!active.empty()) {
            int u = active.front();
            active.pop();
            while (excess[u] > 0) {
                if (current[u] == static_cast<int>(edges[u].size())) {
                    int lowest = 2 * static_cast<int>(edges.size());
                    for (const Edge& edge : edges[u])
                        if (edge.residual > 0) lowest = std::min(lowest, height[edge.to]);
                    height[u] = lowest + 1;
                    current[u] = 0;
                    continue;
                }
                Edge& edge = edges[u][current[u]];
                if (edge.residual > 0 && height[u] == height[edge.to] + 1)
                    push(u, edge, std::min(excess[u], edge.residual));
                else
                    ++current[u];
            }
        }
        return excess[sink];
    }

    std::vector<bool> reachable(int source) const {
        std::vector<bool> seen(edges.size());
        std::queue<int> pending;
        seen[source] = true;
        pending.push(source);
        while (!pending.empty()) {
            int u = pending.front();
            pending.pop();
            for (const Edge& edge : edges[u]) {
                if (edge.residual > 0 && !seen[edge.to]) {
                    seen[edge.to] = true;
                    pending.push(edge.to);
                }
            }
        }
        return seen;
    }

    Capacity residual(int vertex, int index) const { return edges[vertex][index].residual; }

private:
    std::vector<std::vector<Edge>> edges;
};

struct Solution {
    Capacity value;
    std::vector<bool> source_side;
    std::vector<Cell> flows;
};

Solution solve(const Instance& in) {
    int n = in.cells.size(), source = n, sink = n + 1;
    Network net(n + 2);
    std::vector<std::array<int, 4>> index(n);
    for (int u = 0; u < n; ++u) {
        const Cell& c = in.cells[u];
        index[u][0] = net.connect(source, u, c[0]);
        index[u][1] = net.connect(u, sink, c[1]);
        if (c[2]) index[u][2] = net.connect(u, u + 1, c[2], c[2]);
        if (c[3]) index[u][3] = net.connect(u, u + in.width, c[3], c[3]);
    }
    Capacity value = net.max_flow(source, sink);
    Solution solution{value, net.reachable(source), std::vector<Cell>(n)};
    for (int u = 0; u < n; ++u) {
        for (int k = 0; k < 4; ++k) {
            if (k < 2 || in.cells[u][k])
                solution.flows[u][k] = in.cells[u][k] - net.residual(k == 0 ? source : u, index[u][k]);
        }
    }
    return solution;
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: grid_cut INSTANCE");
        Instance in = read_instance(argv[1]);
        auto start = std::chrono::steady_clock::now();
        Solution result = solve(in);
        std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "value " << result.value << "\n";
        for (size_t u = 0; u < in.cells.size(); ++u) {
            std::cout << int(result.source_side[u]);
            for (Capacity f : result.flows[u]) std::cout << ' ' << f;
            std::cout << '\n';
        }
        std::cerr << "solve_seconds " << std::setprecision(12) << elapsed.count() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
