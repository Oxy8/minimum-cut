// Cost of one OpenMP parallel loop as mpi-opt-3 and mpi-opt-4 run them.
//
// Their ranks spread every step of a sweep over the threads with
// `#pragma omp parallel for schedule(dynamic, 1)` over the rank's regions, and
// a label round takes two or three such loops around the MPI exchange, during
// which only the master thread works. This program times one such loop with
// an empty body (so only the fork, the scheduling and the join count), after
// the master has worked alone for GAP microseconds, as it does while it waits
// for messages. If the other threads go to sleep during the gap, the next loop
// pays for waking them: compare OMP_WAIT_POLICY=active, passive and unset
// (libgomp spins a while, then sleeps).
//
// Usage: omp_loop [LOOPS [REGIONS_PER_THREAD]]   (defaults 2000, 1)
// Threads: OMP_NUM_THREADS. Pin them with OMP_PROC_BIND and OMP_PLACES.
// Output, one CSV line per gap:
//   threads,regions,gap_microseconds,median_microseconds,p90_microseconds
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double microseconds(Clock::duration d) { return std::chrono::duration<double, std::micro>(d).count(); }

// The master alone, busy for `gap` microseconds (as in MPI_Waitall, which
// polls).
void work_alone(double gap) {
    const auto end = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::micro>(gap));
    while (Clock::now() < end) {
    }
}

}  // namespace

int main(int argc, char** argv) {
    const int loops = argc > 1 ? std::atoi(argv[1]) : 2000;
    const int per_thread = argc > 2 ? std::atoi(argv[2]) : 1;
    if (loops < 10 || per_thread < 1) {
        std::fprintf(stderr, "usage: omp_loop [LOOPS [REGIONS_PER_THREAD]]\n");
        return 1;
    }
    const int threads = omp_get_max_threads();
    const int regions = threads * per_thread;
    std::vector<int> touched(static_cast<std::size_t>(regions) * 16, 0);  // one cache line per region
    std::vector<double> samples(loops);
    for (double gap : {0.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0}) {
        for (int k = -loops / 10; k < loops; ++k) {  // the first tenth warms up
            work_alone(gap);
            const auto start = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
            for (int r = 0; r < regions; ++r) touched[static_cast<std::size_t>(r) * 16] += 1;
            if (k >= 0) samples[k] = microseconds(Clock::now() - start);
        }
        std::sort(samples.begin(), samples.end());
        std::printf("%d,%d,%g,%.2f,%.2f\n", threads, regions, gap, samples[loops / 2], samples[loops * 9 / 10]);
        std::fflush(stdout);
    }
    return touched[0] == 0;  // keeps the loop body
}
