// Pinning ranks and their threads to cores (mpi-opt-3).
//
// On Hype, Slurm has no task/affinity plugin (TaskPlugin = task/cgroup), so
// `srun --cpu-bind` pins nothing (see mpi-opt-2/src/placement.hpp). Here a
// rank runs several OpenMP threads, so it pins itself to a contiguous share of
// its node's cores (rank k of n gets cores k * cores / n up to the next
// rank's first: with one rank per socket, the whole socket), and then pins
// each of its threads inside that share the way mpi-opt-2 pins ranks: one
// thread per core, or one per hardware thread when there are more threads
// than cores. Memory is then allocated by threads of the socket that uses it.
//
// The number of threads is OMP_NUM_THREADS if set, otherwise one per core of
// the rank's share, and never more than the hardware threads of the share. Nothing is pinned with GRID_CUT_BIND=0; threads are not
// pinned either when OMP_PROC_BIND or OMP_PLACES is set (the OpenMP runtime
// then places them), and the launcher's binding of ranks is kept if it gave
// the ranks of a node different CPU sets.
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

#include <omp.h>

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

// Cores [k * cores / n, (k + 1) * cores / n): the contiguous share of item k
// of n. With more items than cores, what spread() gives: one hardware thread
// of a core shared with the next item.
inline std::vector<Core> share(const std::vector<Core>& cores, int k, int n) {
    const std::int64_t count = static_cast<std::int64_t>(cores.size());
    if (n <= count) return {cores.begin() + k * count / n, cores.begin() + (k + 1) * count / n};
    const cpu_set_t set = spread(cores, k, n);
    Core core = cores[static_cast<std::size_t>(k * count / n)];
    core.cpus.erase(std::remove_if(core.cpus.begin(), core.cpus.end(), [&](int cpu) { return !CPU_ISSET(cpu, &set); }),
                    core.cpus.end());
    return {core};
}

// The CPUs this thread may run on.
inline std::string current_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return "?";
    return describe(set);
}

struct Pinning {
    std::string mode;          // "pinned", "off", "launcher" or "not pinned"
    std::vector<Core> cores;   // the cores this rank's threads may use
    std::string rank_cpus;     // the CPUs of this rank (all its threads)
    int threads = 1;
    std::string thread_cpus;   // "0,20|1,21|...": where each thread runs
};

// Pins this rank and its threads, and sets the number of threads. Collective
// over `local`, the ranks of the node.
inline Pinning pin(MPI_Comm local) {
    int k = 0, n = 1;
    MPI_Comm_rank(local, &k);
    MPI_Comm_size(local, &n);
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool known = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
    constexpr int words = CPU_SETSIZE / 64;
    std::uint64_t mine[words] = {}, every[words], some[words];
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (known && CPU_ISSET(cpu, &allowed)) mine[cpu / 64] |= std::uint64_t{1} << (cpu % 64);
    MPI_Allreduce(mine, every, words, MPI_UINT64_T, MPI_BAND, local);
    MPI_Allreduce(mine, some, words, MPI_UINT64_T, MPI_BOR, local);

    Pinning result;
    const std::vector<Core> cores = known ? cores_of(allowed) : std::vector<Core>{};
    const char* bind = std::getenv("GRID_CUT_BIND");
    const bool shared = std::equal(every, every + words, some);  // the same CPUs for all ranks of the node
    if (bind && std::atoi(bind) == 0) result.mode = "off";
    else if (!shared) result.mode = "launcher";
    else if (cores.empty()) result.mode = "not pinned";
    else {
        result.cores = share(cores, k, n);
        cpu_set_t set;
        CPU_ZERO(&set);
        for (const Core& core : result.cores)
            for (int cpu : core.cpus) CPU_SET(cpu, &set);
        result.mode = sched_setaffinity(0, sizeof set, &set) == 0 ? "pinned" : "not pinned";
    }
    if (result.mode != "pinned") result.cores = cores;
    result.rank_cpus = current_cpus();

    // Threads: OMP_NUM_THREADS, or one per core of this rank (its share of the
    // node's cores when the ranks are not pinned, since they share them), but
    // never more than the hardware threads the rank may use: idle OpenMP
    // threads spin while they wait, so threads sharing a hardware thread take
    // its time from the one doing the work (6 ranks of 3 threads, each rank
    // pinned to one core of 2 hardware threads: every thread busy 55 to 90 %
    // even on tiny grids, and solves 100 times slower).
    const bool own = result.mode == "pinned" || result.mode == "launcher";
    cpu_set_t mine_now;
    CPU_ZERO(&mine_now);
    const int hardware = own && sched_getaffinity(0, sizeof mine_now, &mine_now) == 0
                             ? CPU_COUNT(&mine_now)
                             : std::max(1, CPU_COUNT(&allowed) / n);
    int wanted = omp_get_max_threads();
    if (!std::getenv("OMP_NUM_THREADS")) {
        const int usable = result.cores.empty() ? CPU_COUNT(&allowed) : static_cast<int>(result.cores.size());
        wanted = own ? usable : usable / n;
    }
    result.threads = std::clamp(wanted, 1, std::max(1, hardware));
    omp_set_num_threads(result.threads);
    const bool runtime_places = std::getenv("OMP_PROC_BIND") || std::getenv("OMP_PLACES");
    const bool pin_threads = (result.mode == "pinned" || result.mode == "launcher") && !runtime_places &&
                             !result.cores.empty();
    std::vector<std::string> where(static_cast<std::size_t>(result.threads));
#pragma omp parallel num_threads(result.threads)
    {
        const int t = omp_get_thread_num();
        if (pin_threads) {
            const cpu_set_t set = spread(result.cores, t, omp_get_num_threads());
            sched_setaffinity(0, sizeof set, &set);
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof set, &set) == 0) where[static_cast<std::size_t>(t)] = describe(set);
    }
    for (const std::string& cpus : where) result.thread_cpus += (result.thread_cpus.empty() ? "" : "|") + cpus;
    return result;
}


}  // namespace gridcut::placement
