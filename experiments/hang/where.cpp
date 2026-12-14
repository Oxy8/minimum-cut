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
#include <cstdlib>
#include <initializer_list>

namespace {

constexpr auto relaxed = std::memory_order_relaxed;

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

// Marks one MPI call from its start to its end.
struct Call {
    Call(const char* call, const char* what = nullptr, long how_many = 0) {
        name.store(call, relaxed);
        detail.store(what, relaxed);
        value.store(how_many, relaxed);
        polling.store(0, relaxed);
        since.store(now(), relaxed);
        inside.store(1, relaxed);
        calls.fetch_add(1, relaxed);
    }
    ~Call() {
        inside.store(0, relaxed);
        since.store(now(), relaxed);
    }
};

void started() {
    int world = -1;
    PMPI_Comm_rank(MPI_COMM_WORLD, &world);
    rank.store(world, relaxed);
    listen();  // in case the MPI library installed its own handler
}

}  // namespace

extern "C" {

int MPI_Init(int* argc, char*** argv) {
    int rc;
    {
        Call call("MPI_Init");
        rc = PMPI_Init(argc, argv);
    }
    started();
    return rc;
}

int MPI_Init_thread(int* argc, char*** argv, int required, int* provided) {
    int rc;
    {
        Call call("MPI_Init_thread");
        rc = PMPI_Init_thread(argc, argv, required, provided);
    }
    started();
    return rc;
}

int MPI_Finalize(void) {
    Call call("MPI_Finalize");
    return PMPI_Finalize();
}

int MPI_Send(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm) {
    Call call("MPI_Send", "peer", dest);
    return PMPI_Send(buf, count, type, dest, tag, comm);
}

int MPI_Recv(void* buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Status* status) {
    Call call("MPI_Recv", "peer", source);
    return PMPI_Recv(buf, count, type, source, tag, comm, status);
}

int MPI_Isend(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm, MPI_Request* request) {
    Call call("MPI_Isend", "peer", dest);
    return PMPI_Isend(buf, count, type, dest, tag, comm, request);
}

int MPI_Irecv(void* buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Request* request) {
    Call call("MPI_Irecv", "peer", source);
    return PMPI_Irecv(buf, count, type, source, tag, comm, request);
}

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag, void* recvbuf,
                 int recvcount, MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm, MPI_Status* status) {
    Call call("MPI_Sendrecv", "peer", dest);
    return PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag, recvbuf, recvcount, recvtype, source, recvtag,
                         comm, status);
}

int MPI_Wait(MPI_Request* request, MPI_Status* status) {
    Call call("MPI_Wait");
    waits.fetch_add(1, relaxed);
    return PMPI_Wait(request, status);
}

int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
    Call call("MPI_Waitall", "requests", count);
    waits.fetch_add(1, relaxed);
    return PMPI_Waitall(count, requests, statuses);
}

// A loop of MPI_Test on one request (say, an MPI_Ibarrier) counts as one wait:
// `since` keeps the time of the first unfinished test.
int MPI_Test(MPI_Request* request, int* flag, MPI_Status* status) {
    const bool again = polling.load(relaxed) != 0;
    const std::int64_t first = since.load(relaxed);
    int rc;
    {
        Call call("MPI_Test");
        tests.fetch_add(1, relaxed);
        rc = PMPI_Test(request, flag, status);
    }
    if (!*flag) {
        if (again) since.store(first, relaxed);
        polling.store(1, relaxed);
    }
    return rc;
}

int MPI_Barrier(MPI_Comm comm) {
    Call call("MPI_Barrier");
    return PMPI_Barrier(comm);
}

int MPI_Ibarrier(MPI_Comm comm, MPI_Request* request) {
    Call call("MPI_Ibarrier");
    return PMPI_Ibarrier(comm, request);
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root, MPI_Comm comm) {
    Call call("MPI_Bcast", "root", root);
    return PMPI_Bcast(buffer, count, type, root, comm);
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
    Call call("MPI_Allreduce", "values", count);
    allreduces.fetch_add(1, relaxed);
    return PMPI_Allreduce(sendbuf, recvbuf, count, type, op, comm);
}

int MPI_Reduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, int root, MPI_Comm comm) {
    Call call("MPI_Reduce", "root", root);
    return PMPI_Reduce(sendbuf, recvbuf, count, type, op, root, comm);
}

int MPI_Gather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
               MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call("MPI_Gather", "root", root);
    return PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm);
}

int MPI_Gatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, const int recvcounts[],
                const int displs[], MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call("MPI_Gatherv", "root", root);
    return PMPI_Gatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs, recvtype, root, comm);
}

int MPI_Scatterv(const void* sendbuf, const int sendcounts[], const int displs[], MPI_Datatype sendtype,
                 void* recvbuf, int recvcount, MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call("MPI_Scatterv", "root", root);
    return PMPI_Scatterv(sendbuf, sendcounts, displs, sendtype, recvbuf, recvcount, recvtype, root, comm);
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
                  MPI_Datatype recvtype, MPI_Comm comm) {
    Call call("MPI_Allgather");
    return PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm* newcomm) {
    Call call("MPI_Comm_split");
    return PMPI_Comm_split(comm, color, key, newcomm);
}

int MPI_Comm_split_type(MPI_Comm comm, int split_type, int key, MPI_Info info, MPI_Comm* newcomm) {
    Call call("MPI_Comm_split_type");
    return PMPI_Comm_split_type(comm, split_type, key, info, newcomm);
}

int MPI_Comm_free(MPI_Comm* comm) {
    Call call("MPI_Comm_free");
    return PMPI_Comm_free(comm);
}

}  // extern "C"
