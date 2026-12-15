// Where is every rank of a run that hangs? (see experiments/README.md)
//
// Preload it into an unmodified MPI program (benchmark.py --diagnose does):
//   srun ... env LD_PRELOAD=experiments/hang/build/libwhere.so PROGRAM ARGS
// Through the MPI profiling interface it records, for every rank, the MPI call
// it is in (or last left), when that began, and how many calls of each kind it
// made. On SIGUSR1 every rank prints one line to standard error, e.g.
//   where rank 12 hype2 pid 4711: in MPI_Waitall (4 requests) for 297.3 s; call 8642, allreduce 1210, wait 2420, test 0
//   where rank 3 hype1 pid 4702: computing for 297.4 s since MPI_Allreduce (3 values) returned; call 8640, ...
// A rank computing for minutes is stuck in the program's own code; ranks that
// disagree on how many collectives they made are stuck in a mismatch; all of
// them inside MPI with the same counts points to the MPI library or the
// network. srun forwards SIGUSR1 to every task (mpiexec too); benchmark.py
// sends it to a run that times out, before killing the run.
//
// With WHERE_TIMES=1 every rank also prints, when it enters MPI_Finalize, how
// long it spent in each kind of MPI call since MPI_Init returned:
//   where_times rank 5 hype1 seconds 1.4021 outside 0.3012 | MPI_Allreduce 2015 0.8123 0.0021 | ...
// (calls, total seconds and the longest single call). "outside" is the time
// in none of them: computing, or sleeping between the MPI_Test calls of a
// polling loop; "MPI_Test loop" is the time from the first unfinished test of
// such a loop to the test that finished it.
//
// The cost is a few relaxed atomic stores and two clock reads per MPI call.
// Build with the MPI of the programs:
//   mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp
#include <mpi.h>

#include <signal.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {

constexpr auto relaxed = std::memory_order_relaxed;

enum Kind {
    INIT, INIT_THREAD, FINALIZE, SEND, RECV, ISEND, IRECV, SENDRECV, WAIT, WAITALL, TEST, BARRIER, IBARRIER, BCAST, ALLREDUCE,
    IALLREDUCE, REDUCE, GATHER, GATHERV, SCATTERV, ALLGATHER, COMM_SPLIT, COMM_SPLIT_TYPE, COMM_FREE,
    TEST_LOOP,  // not a call: a polling loop of MPI_Test, first unfinished test to the finishing one
    KINDS
};
const char* const kind_names[KINDS] = {
    "MPI_Init", "MPI_Init_thread", "MPI_Finalize", "MPI_Send", "MPI_Recv", "MPI_Isend", "MPI_Irecv", "MPI_Sendrecv", "MPI_Wait",
    "MPI_Waitall", "MPI_Test", "MPI_Barrier", "MPI_Ibarrier", "MPI_Bcast", "MPI_Allreduce", "MPI_Iallreduce",
    "MPI_Reduce", "MPI_Gather", "MPI_Gatherv", "MPI_Scatterv", "MPI_Allgather", "MPI_Comm_split",
    "MPI_Comm_split_type", "MPI_Comm_free", "MPI_Test loop"};
std::atomic<std::int64_t> kind_calls[KINDS], kind_ns[KINDS], kind_longest[KINDS];
std::atomic<std::int64_t> started_at{0};  // when MPI_Init returned
std::atomic<std::int64_t> poll_began{0};  // first unfinished MPI_Test of the current loop

std::atomic<const char*> name{"start"};    // the current or last MPI call
std::atomic<const char*> detail{nullptr};  // what `value` counts, e.g. "peer"
std::atomic<long> value{0};
std::atomic<int> inside{0};
std::atomic<int> polling{0};               // the last call was an unfinished MPI_Test
std::atomic<std::int64_t> since{0};        // when the call began, or the last one returned
std::atomic<long> calls{0}, allreduces{0}, waits{0}, tests{0};
std::atomic<int> rank{-1};
char host[64] = "?";

std::int64_t now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

// One line on standard error, built without allocating (async-signal-safe).
void report(int) {
    const int saved = errno;
    char line[512];
    std::size_t n = 0;
    auto put = [&](const char* s) {
        while (*s && n < sizeof line - 1) line[n++] = *s++;
    };
    auto number = [&](long long v) {
        char digits[24];
        int k = 0;
        const bool negative = v < 0;
        unsigned long long u = negative ? 0ULL - static_cast<unsigned long long>(v) : static_cast<unsigned long long>(v);
        do digits[k++] = static_cast<char>('0' + u % 10); while (u /= 10);
        if (negative && n < sizeof line - 1) line[n++] = '-';
        while (k > 0 && n < sizeof line - 1) line[n++] = digits[--k];
    };
    auto seconds = [&](std::int64_t ns) {
        const long long tenths = ns / 100000000;
        number(tenths / 10);
        put(".");
        number(tenths % 10);
        put(" s");
    };
    auto what = [&] {
        put(name.load(relaxed));
        if (const char* d = detail.load(relaxed)) {
            put(" (");
            number(value.load(relaxed));
            put(" ");
            put(d);
            put(")");
        }
    };
    const std::int64_t elapsed = now() - since.load(relaxed);
    put("where rank ");
    number(rank.load(relaxed));
    put(" ");
    put(host);
    put(" pid ");
    number(getpid());
    if (calls.load(relaxed) == 0) {
        put(": no MPI call yet, for ");
        seconds(elapsed);
    } else if (inside.load(relaxed)) {
        put(": in ");
        what();
        put(" for ");
        seconds(elapsed);
    } else if (polling.load(relaxed)) {
        put(": polling MPI_Test for ");
        seconds(elapsed);
    } else {
        put(": computing for ");
        seconds(elapsed);
        put(" since ");
        what();
        put(" returned");
    }
    put("; call ");
    number(calls.load(relaxed));
    put(", allreduce ");
    number(allreduces.load(relaxed));
    put(", wait ");
    number(waits.load(relaxed));
    put(", test ");
    number(tests.load(relaxed));
    line[n++] = '\n';
    ssize_t ignored = write(STDERR_FILENO, line, n);
    (void)ignored;
    errno = saved;
}

void listen() {
    struct sigaction action = {};
    action.sa_handler = report;
    action.sa_flags = SA_RESTART;
    sigemptyset(&action.sa_mask);
    sigaction(SIGUSR1, &action, nullptr);
}

__attribute__((constructor)) void begin() {
    since.store(now(), relaxed);
    for (const char* variable : {"SLURM_PROCID", "PMI_RANK", "OMPI_COMM_WORLD_RANK"})
        if (const char* text = std::getenv(variable)) {
            rank.store(std::atoi(text), relaxed);
            break;
        }
    gethostname(host, sizeof host - 1);
    listen();
}

void account(Kind kind, std::int64_t ns) {
    kind_calls[kind].fetch_add(1, relaxed);
    kind_ns[kind].fetch_add(ns, relaxed);
    if (ns > kind_longest[kind].load(relaxed)) kind_longest[kind].store(ns, relaxed);
}

// Marks one MPI call from its start to its end.
struct Call {
    Call(Kind which, const char* what = nullptr, long how_many = 0) : kind(which), begin(now()) {
        name.store(kind_names[which], relaxed);
        detail.store(what, relaxed);
        value.store(how_many, relaxed);
        polling.store(0, relaxed);
        since.store(begin, relaxed);
        inside.store(1, relaxed);
        calls.fetch_add(1, relaxed);
    }
    ~Call() {
        const std::int64_t end = now();
        inside.store(0, relaxed);
        since.store(end, relaxed);
        account(kind, end - begin);
    }
    const Kind kind;
    const std::int64_t begin;
};

// WHERE_TIMES: one line per rank with the time spent in each kind of call.
void report_times() {
    if (!std::getenv("WHERE_TIMES")) return;
    const std::int64_t total = now() - started_at.load(relaxed);
    std::int64_t inside_ns = 0;
    for (int k = 0; k < KINDS; ++k)
        if (k != INIT && k != INIT_THREAD && k != FINALIZE && k != TEST_LOOP) inside_ns += kind_ns[k].load(relaxed);
    char line[4096];
    int n = std::snprintf(line, sizeof line, "where_times rank %d %s seconds %.6f outside %.6f", rank.load(relaxed),
                          host, total * 1e-9, (total - inside_ns) * 1e-9);
    for (int k = 0; k < KINDS; ++k) {
        if (k == INIT || k == INIT_THREAD || k == FINALIZE || kind_calls[k].load(relaxed) == 0) continue;
        if (n < 0 || n >= static_cast<int>(sizeof line) - 100) break;
        n += std::snprintf(line + n, sizeof line - n, " | %s %lld %.6f %.6f", kind_names[k],
                           static_cast<long long>(kind_calls[k].load(relaxed)), kind_ns[k].load(relaxed) * 1e-9,
                           kind_longest[k].load(relaxed) * 1e-9);
    }
    if (n < 0) return;
    if (n >= static_cast<int>(sizeof line) - 1) n = sizeof line - 2;
    line[n++] = '\n';
    ssize_t ignored = write(STDERR_FILENO, line, n);
    (void)ignored;
}

void started() {
    int world = -1;
    PMPI_Comm_rank(MPI_COMM_WORLD, &world);
    rank.store(world, relaxed);
    listen();  // in case the MPI library installed its own handler
    started_at.store(now(), relaxed);
}

}  // namespace

extern "C" {

int MPI_Init(int* argc, char*** argv) {
    int rc;
    {
        Call call(INIT);
        rc = PMPI_Init(argc, argv);
    }
    started();
    return rc;
}

int MPI_Init_thread(int* argc, char*** argv, int required, int* provided) {
    int rc;
    {
        Call call(INIT_THREAD);
        rc = PMPI_Init_thread(argc, argv, required, provided);
    }
    started();
    return rc;
}

int MPI_Finalize(void) {
    report_times();
    Call call(FINALIZE);
    return PMPI_Finalize();
}

int MPI_Send(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm) {
    Call call(SEND, "peer", dest);
    return PMPI_Send(buf, count, type, dest, tag, comm);
}

int MPI_Recv(void* buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Status* status) {
    Call call(RECV, "peer", source);
    return PMPI_Recv(buf, count, type, source, tag, comm, status);
}

int MPI_Isend(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm, MPI_Request* request) {
    Call call(ISEND, "peer", dest);
    return PMPI_Isend(buf, count, type, dest, tag, comm, request);
}

int MPI_Irecv(void* buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Request* request) {
    Call call(IRECV, "peer", source);
    return PMPI_Irecv(buf, count, type, source, tag, comm, request);
}

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag, void* recvbuf,
                 int recvcount, MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm, MPI_Status* status) {
    Call call(SENDRECV, "peer", dest);
    return PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag, recvbuf, recvcount, recvtype, source, recvtag,
                         comm, status);
}

int MPI_Wait(MPI_Request* request, MPI_Status* status) {
    Call call(WAIT);
    waits.fetch_add(1, relaxed);
    return PMPI_Wait(request, status);
}

int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
    Call call(WAITALL, "requests", count);
    waits.fetch_add(1, relaxed);
    return PMPI_Waitall(count, requests, statuses);
}

// A loop of MPI_Test on one request (say, an MPI_Ibarrier) counts as one wait:
// `since` keeps the time of the first unfinished test.
int MPI_Test(MPI_Request* request, int* flag, MPI_Status* status) {
    const bool again = polling.load(relaxed) != 0;
    const std::int64_t first = since.load(relaxed);
    const std::int64_t begin = now();
    int rc;
    {
        Call call(TEST);
        tests.fetch_add(1, relaxed);
        rc = PMPI_Test(request, flag, status);
    }
    if (!*flag) {
        if (again) since.store(first, relaxed);
        else poll_began.store(begin, relaxed);
        polling.store(1, relaxed);
    } else if (again) {
        account(TEST_LOOP, now() - poll_began.load(relaxed));
    }
    return rc;
}

int MPI_Iallreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm,
                   MPI_Request* request) {
    Call call(IALLREDUCE, "values", count);
    return PMPI_Iallreduce(sendbuf, recvbuf, count, type, op, comm, request);
}

int MPI_Barrier(MPI_Comm comm) {
    Call call(BARRIER);
    return PMPI_Barrier(comm);
}

int MPI_Ibarrier(MPI_Comm comm, MPI_Request* request) {
    Call call(IBARRIER);
    return PMPI_Ibarrier(comm, request);
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root, MPI_Comm comm) {
    Call call(BCAST, "root", root);
    return PMPI_Bcast(buffer, count, type, root, comm);
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
    Call call(ALLREDUCE, "values", count);
    allreduces.fetch_add(1, relaxed);
    return PMPI_Allreduce(sendbuf, recvbuf, count, type, op, comm);
}

int MPI_Reduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, int root, MPI_Comm comm) {
    Call call(REDUCE, "root", root);
    return PMPI_Reduce(sendbuf, recvbuf, count, type, op, root, comm);
}

int MPI_Gather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
               MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call(GATHER, "root", root);
    return PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm);
}

int MPI_Gatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, const int recvcounts[],
                const int displs[], MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call(GATHERV, "root", root);
    return PMPI_Gatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs, recvtype, root, comm);
}

int MPI_Scatterv(const void* sendbuf, const int sendcounts[], const int displs[], MPI_Datatype sendtype,
                 void* recvbuf, int recvcount, MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call(SCATTERV, "root", root);
    return PMPI_Scatterv(sendbuf, sendcounts, displs, sendtype, recvbuf, recvcount, recvtype, root, comm);
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
                  MPI_Datatype recvtype, MPI_Comm comm) {
    Call call(ALLGATHER);
    return PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm* newcomm) {
    Call call(COMM_SPLIT);
    return PMPI_Comm_split(comm, color, key, newcomm);
}

int MPI_Comm_split_type(MPI_Comm comm, int split_type, int key, MPI_Info info, MPI_Comm* newcomm) {
    Call call(COMM_SPLIT_TYPE);
    return PMPI_Comm_split_type(comm, split_type, key, info, newcomm);
}

int MPI_Comm_free(MPI_Comm* comm) {
    Call call(COMM_FREE);
    return PMPI_Comm_free(comm);
}

}  // extern "C"
