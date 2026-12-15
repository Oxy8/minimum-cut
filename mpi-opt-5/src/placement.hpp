// Pinning ranks to cores (mpi-opt-2, kept in mpi-opt-5).
//
// On Hype, Slurm has no task/affinity plugin (TaskPlugin = task/cgroup), so
// `srun --cpu-bind` pins nothing: every rank may run on all 40 hardware threads
// of its node, and Linux moves ranks between cores and sockets as it likes. A
// rank that moves to the other socket after allocating its block reaches that
// memory through the link between the sockets, and two ranks can end up on
// the two hardware threads of one core while other cores idle.
//
// So every rank pins itself at startup, before it allocates anything: the
// ranks of a node split the CPUs they may use (the same set for all of them,
// as on Hype) by physical core, as read from /sys. With no more ranks than
// cores, rank k of n gets core k * cores / n with all its hardware threads:
// ranks spread evenly over the sockets, one per core, neighbouring ranks
// (which get neighbouring blocks) on neighbouring cores. With more ranks than
// cores, two ranks share a core, one hardware thread each.
//
// Not pinned: with GRID_CUT_BIND=0 (for comparison), when the launcher has
// already given the ranks of a node different CPU sets (its binding is kept),
// or when the topology cannot be read.
#pragma once

#include <mpi.h>
#include <sched.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace gridcut::placement {

inline int topology_value(int cpu, const char* name) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + name);
    int value = -1;
    return file >> value ? value : -1;
}

struct Core {
    int package = 0, id = 0;
    std::vector<int> cpus;  // its hardware threads in the set, lowest first
};

// The physical cores among the CPUs of `set`, in package then core order.
// Empty if the topology cannot be read.
inline std::vector<Core> cores_of(const cpu_set_t& set) {
    std::vector<Core> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        const int package = topology_value(cpu, "physical_package_id"), id = topology_value(cpu, "core_id");
        if (package < 0 || id < 0) return {};
        auto core = std::find_if(cores.begin(), cores.end(),
                                 [&](const Core& c) { return c.package == package && c.id == id; });
        if (core == cores.end()) cores.push_back({package, id, {cpu}});
        else core->cpus.push_back(cpu);
    }
    std::sort(cores.begin(), cores.end(),
              [](const Core& a, const Core& b) { return std::tie(a.package, a.id) < std::tie(b.package, b.id); });
    return cores;
}

// The CPUs for item k of n (a rank of a node, or a thread of a rank) on
// `cores`: with n <= cores, core k * cores / n with all its hardware threads;
// with more, items fill the cores in order and take one hardware thread each
// (all of them if more items share a core than it has hardware threads).
inline cpu_set_t spread(const std::vector<Core>& cores, int k, int n) {
    cpu_set_t set;
    CPU_ZERO(&set);
    const std::int64_t count = static_cast<std::int64_t>(cores.size());
    const Core& core = cores[static_cast<std::size_t>(k * count / n)];
    if (n <= count) {
        for (int cpu : core.cpus) CPU_SET(cpu, &set);
        return set;
    }
    const std::int64_t index = k * count / n;
    const std::int64_t first = (index * n + count - 1) / count;  // first item on this core
    const std::size_t position = static_cast<std::size_t>(k - first);
    if (position < core.cpus.size()) CPU_SET(core.cpus[position], &set);
    else
        for (int cpu : core.cpus) CPU_SET(cpu, &set);
    return set;
}

// "0-3,20-23": the CPUs of a set.
inline std::string describe(const cpu_set_t& set) {
    std::string text;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        int last = cpu;
        while (last + 1 < CPU_SETSIZE && CPU_ISSET(last + 1, &set)) ++last;
        if (!text.empty()) text += ',';
        text += std::to_string(cpu);
        if (last > cpu) text += '-' + std::to_string(last);
        cpu = last;
    }
    return text;
}

// Pins this rank; collective over `local`, the ranks of its node. Returns
// "pinned", "off" (GRID_CUT_BIND=0), "launcher" (the launcher's binding is
// kept) or "not pinned" (topology unknown or the call failed).
inline std::string pin_rank(MPI_Comm local) {
    int k = 0, n = 1;
    MPI_Comm_rank(local, &k);
    MPI_Comm_size(local, &n);
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool known = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
    // Do all ranks of the node have the same CPU set? (Collective, so every
    // rank takes part before any decision.)
    constexpr int words = CPU_SETSIZE / 64;
    std::uint64_t mine[words] = {}, every[words], some[words];
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (known && CPU_ISSET(cpu, &allowed)) mine[cpu / 64] |= std::uint64_t{1} << (cpu % 64);
    MPI_Allreduce(mine, every, words, MPI_UINT64_T, MPI_BAND, local);
    MPI_Allreduce(mine, some, words, MPI_UINT64_T, MPI_BOR, local);
    if (const char* bind = std::getenv("GRID_CUT_BIND"); bind && std::atoi(bind) == 0) return "off";
    if (!std::equal(every, every + words, some)) return "launcher";
    const std::vector<Core> cores = known ? cores_of(allowed) : std::vector<Core>{};
    if (cores.empty()) return "not pinned";
    const cpu_set_t set = spread(cores, k, n);
    return sched_setaffinity(0, sizeof set, &set) == 0 ? "pinned" : "not pinned";
}

// The CPUs this thread may run on.
inline std::string current_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return "?";
    return describe(set);
}

}  // namespace gridcut::placement
