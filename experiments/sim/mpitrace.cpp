// MPI tracer for the trace-driven cluster simulation (see hypesim.py).
//
// Preload it into an unmodified MPI program:
//   MPITRACE_DIR=traces/run1 LD_PRELOAD=experiments/sim/build/libmpitrace.so mpiexec -n 8 PROGRAM ARGS
//
// Every rank writes MPITRACE_DIR/rank-N.trace: one line per MPI call, starting
// with the thread CPU time the rank spent computing since its previous MPI
// call, then the peers (as MPI_COMM_WORLD ranks), tags and bytes. CPU time,
// not wall time, is recorded, so the trace stays meaningful when many more
// ranks than cores run on this machine.
//
// While waiting, the tracer polls and then sleeps instead of spinning (set
// MPITRACE_POLITE=0 to disable). That only changes wall time, which the trace
// does not use, and makes runs with 80 ranks on a few cores finish quickly.
#include <mpi.h>

#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace {

struct Tracer {
    bool on = false;
    bool polite = true;
    int world = -1;
    double last_cpu = 0;
    std::string text;
    long next_request = 0;
    // MPICH hands out one shared handle for sends that complete at once, so a
    // handle can stand for several requests; they are matched in order.
    std::map<MPI_Request, std::deque<long>> requests;
    std::map<MPI_Comm, int> comm_ids;
    std::map<MPI_Comm, std::vector<int>> members;
    std::map<std::string, int> occurrences;
    int next_comm = 0;
};

Tracer T;

double cpu_now() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

// Opens a trace line: kind and compute time since the previous MPI call.
// The destructor marks the end of the call.
struct Call {
    explicit Call(const char* kind) {
        if (!T.on) return;
        double now = cpu_now();
        char head[64];
        std::snprintf(head, sizeof head, "%s %.9f", kind, now - T.last_cpu);
        T.text += head;
    }
    void add(long long value) {
        if (!T.on) return;
        T.text += ' ';
        T.text += std::to_string(value);
    }
    ~Call() {
        if (!T.on) return;
        T.text += '\n';
        T.last_cpu = cpu_now();
    }
};

long long bytes(int count, MPI_Datatype type) {
    int size = 0;
    PMPI_Type_size(type, &size);
    return static_cast<long long>(count) * size;
}

void register_comm(MPI_Comm comm) {
    if (!T.on || comm == MPI_COMM_NULL) return;
    int size = 0;
    PMPI_Comm_size(comm, &size);
    MPI_Group group, world_group;
    PMPI_Comm_group(comm, &group);
    PMPI_Comm_group(MPI_COMM_WORLD, &world_group);
    std::vector<int> local(size), world(size);
    for (int i = 0; i < size; ++i) local[i] = i;
    PMPI_Group_translate_ranks(group, size, local.data(), world_group, world.data());
    PMPI_Group_free(&group);
    PMPI_Group_free(&world_group);
    std::string key;
    for (int r : world) key += std::to_string(r) + ",";
    int occurrence = T.occurrences[key]++;
    int id = T.next_comm++;
    T.comm_ids[comm] = id;
    T.members[comm] = world;
    T.text += "comm " + std::to_string(id) + " " + std::to_string(occurrence) + " " + std::to_string(size);
    for (int r : world) T.text += " " + std::to_string(r);
    T.text += '\n';
}

int comm_id(MPI_Comm comm) {
    auto it = T.comm_ids.find(comm);
    return it == T.comm_ids.end() ? -1 : it->second;
}

int world_of(MPI_Comm comm, int rank) {
    if (rank == MPI_PROC_NULL) return -1;
    auto it = T.members.find(comm);
    if (it == T.members.end() || rank < 0 || rank >= static_cast<int>(it->second.size())) return -2;
    return it->second[rank];
}

long track(MPI_Request request) {
    long id = T.next_request++;
    if (T.on) T.requests[request].push_back(id);
    return id;
}

int polite_waitall(int count, MPI_Request* requests, MPI_Status* statuses) {
    if (!T.polite) return PMPI_Waitall(count, requests, statuses);
    for (int spins = 0;; ++spins) {
        int flag = 0;
        int rc = PMPI_Testall(count, requests, &flag, statuses);
        if (rc != MPI_SUCCESS || flag) return rc;
        if (spins < 32) sched_yield();
        else usleep(spins < 1000 ? 20 : 200);
    }
}

int polite_wait(MPI_Request* request, MPI_Status* status) {
    return polite_waitall(1, request, status == MPI_STATUS_IGNORE ? MPI_STATUSES_IGNORE : status);
}

// Takes the trace ids of requests that have just completed; requests holds
// their handles as they were before the MPI call reset them.
std::vector<long> completed_ids(int count, const MPI_Request* requests) {
    std::vector<long> ids;
    if (!T.on) return ids;
    for (int i = 0; i < count; ++i) {
        if (requests[i] == MPI_REQUEST_NULL) continue;
        auto it = T.requests.find(requests[i]);
        if (it == T.requests.end() || it->second.empty()) continue;
        ids.push_back(it->second.front());
        it->second.pop_front();
        if (it->second.empty()) T.requests.erase(it);
    }
    return ids;
}

void start(int* argc, char*** argv) {
    (void)argc;
    (void)argv;
    const char* dir = std::getenv("MPITRACE_DIR");
    const char* polite = std::getenv("MPITRACE_POLITE");
    T.polite = !(polite && polite[0] == '0');
    PMPI_Comm_rank(MPI_COMM_WORLD, &T.world);
    T.on = dir && *dir;
    T.last_cpu = cpu_now();
    register_comm(MPI_COMM_WORLD);
}

}  // namespace

extern "C" {

int MPI_Init(int* argc, char*** argv) {
    int rc = PMPI_Init(argc, argv);
    start(argc, argv);
    return rc;
}

int MPI_Init_thread(int* argc, char*** argv, int required, int* provided) {
    int rc = PMPI_Init_thread(argc, argv, required, provided);
    start(argc, argv);
    return rc;
}

int MPI_Finalize(void) {
    if (T.on) {
        { Call call("F"); }
        std::string path = std::string(std::getenv("MPITRACE_DIR")) + "/rank-" + std::to_string(T.world) + ".trace";
        if (FILE* file = std::fopen(path.c_str(), "w")) {
            std::fwrite(T.text.data(), 1, T.text.size(), file);
            std::fclose(file);
        }
        T.on = false;
    }
    return PMPI_Finalize();
}

double MPI_Wtime(void) {
    Call call("W");
    return PMPI_Wtime();
}

int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm* newcomm) {
    int rc;
    {
        Call call("Y");
        call.add(comm_id(comm));
        rc = PMPI_Comm_split(comm, color, key, newcomm);
    }
    register_comm(*newcomm);
    return rc;
}

int MPI_Comm_split_type(MPI_Comm comm, int split_type, int key, MPI_Info info, MPI_Comm* newcomm) {
    int rc;
    {
        Call call("Y");
        call.add(comm_id(comm));
        rc = PMPI_Comm_split_type(comm, split_type, key, info, newcomm);
    }
    register_comm(*newcomm);
    return rc;
}

int MPI_Comm_dup(MPI_Comm comm, MPI_Comm* newcomm) {
    int rc;
    {
        Call call("Y");
        call.add(comm_id(comm));
        rc = PMPI_Comm_dup(comm, newcomm);
    }
    register_comm(*newcomm);
    return rc;
}

int MPI_Cart_create(MPI_Comm comm, int ndims, const int dims[], const int periods[], int reorder, MPI_Comm* newcomm) {
    int rc;
    {
        Call call("Y");
        call.add(comm_id(comm));
        rc = PMPI_Cart_create(comm, ndims, dims, periods, reorder, newcomm);
    }
    register_comm(*newcomm);
    return rc;
}

int MPI_Win_allocate_shared(MPI_Aint size, int disp_unit, MPI_Info info, MPI_Comm comm, void* baseptr, MPI_Win* win) {
    Call call("Y");
    call.add(comm_id(comm));
    return PMPI_Win_allocate_shared(size, disp_unit, info, comm, baseptr, win);
}

int MPI_Isend(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm, MPI_Request* request) {
    Call call("I");
    int rc = PMPI_Isend(buf, count, type, dest, tag, comm, request);
    call.add(track(*request));
    call.add(world_of(comm, dest));
    call.add(tag);
    call.add(comm_id(comm));
    call.add(bytes(count, type));
    return rc;
}

int MPI_Irecv(void* buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Request* request) {
    Call call("R");
    int rc = PMPI_Irecv(buf, count, type, source, tag, comm, request);
    call.add(track(*request));
    call.add(world_of(comm, source));
    call.add(tag);
    call.add(comm_id(comm));
    call.add(bytes(count, type));
    return rc;
}

int MPI_Send(const void* buf, int count, MPI_Datatype type, int dest, int tag, MPI_Comm comm) {
    MPI_Request request;
    MPI_Isend(buf, count, type, dest, tag, comm, &request);
    return MPI_Wait(&request, MPI_STATUS_IGNORE);
}

int MPI_Recv(void* buf, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Status* status) {
    MPI_Request request;
    MPI_Irecv(buf, count, type, source, tag, comm, &request);
    return MPI_Wait(&request, status);
}

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag, void* recvbuf,
                 int recvcount, MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm, MPI_Status* status) {
    MPI_Request requests[2];
    MPI_Irecv(recvbuf, recvcount, recvtype, source, recvtag, comm, &requests[0]);
    MPI_Isend(sendbuf, sendcount, sendtype, dest, sendtag, comm, &requests[1]);
    MPI_Status statuses[2];
    int rc = MPI_Waitall(2, requests, statuses);
    if (status != MPI_STATUS_IGNORE) *status = statuses[0];
    return rc;
}

int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[]) {
    Call call("X");
    std::vector<MPI_Request> before(requests, requests + count);
    int rc = polite_waitall(count, requests, statuses);
    std::vector<long> ids = completed_ids(count, before.data());
    call.add(static_cast<long long>(ids.size()));
    for (long id : ids) call.add(id);
    return rc;
}

int MPI_Wait(MPI_Request* request, MPI_Status* status) {
    Call call("X");
    MPI_Request before = *request;
    int rc = polite_wait(request, status);
    std::vector<long> ids = completed_ids(1, &before);
    call.add(static_cast<long long>(ids.size()));
    for (long id : ids) call.add(id);
    return rc;
}

int MPI_Testall(int count, MPI_Request requests[], int* flag, MPI_Status statuses[]) {
    std::vector<MPI_Request> before(requests, requests + count);
    int rc = PMPI_Testall(count, requests, flag, statuses);
    if (*flag && T.on) {
        Call call("X");
        std::vector<long> ids = completed_ids(count, before.data());
        call.add(static_cast<long long>(ids.size()));
        for (long id : ids) call.add(id);
    }
    return rc;
}

int MPI_Test(MPI_Request* request, int* flag, MPI_Status* status) {
    MPI_Request before = *request;
    int rc = PMPI_Test(request, flag, status);
    if (*flag && T.on) {
        Call call("X");
        std::vector<long> ids = completed_ids(1, &before);
        call.add(static_cast<long long>(ids.size()));
        for (long id : ids) call.add(id);
    }
    return rc;
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
    Call call("A");
    call.add(comm_id(comm));
    call.add(bytes(count, type));
    MPI_Request request;
    int rc = PMPI_Iallreduce(sendbuf, recvbuf, count, type, op, comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

int MPI_Iallreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm,
                   MPI_Request* request) {
    Call call("IA");
    int rc = PMPI_Iallreduce(sendbuf, recvbuf, count, type, op, comm, request);
    call.add(track(*request));
    call.add(comm_id(comm));
    call.add(bytes(count, type));
    return rc;
}

int MPI_Reduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, int root, MPI_Comm comm) {
    Call call("D");
    call.add(comm_id(comm));
    call.add(world_of(comm, root));
    call.add(bytes(count, type));
    MPI_Request request;
    int rc = PMPI_Ireduce(sendbuf, recvbuf, count, type, op, root, comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype type, int root, MPI_Comm comm) {
    Call call("B");
    call.add(comm_id(comm));
    call.add(world_of(comm, root));
    call.add(bytes(count, type));
    MPI_Request request;
    int rc = PMPI_Ibcast(buffer, count, type, root, comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

int MPI_Barrier(MPI_Comm comm) {
    Call call("A");
    call.add(comm_id(comm));
    call.add(0);
    MPI_Request request;
    int rc = PMPI_Ibarrier(comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
                  MPI_Datatype recvtype, MPI_Comm comm) {
    Call call("AG");
    call.add(comm_id(comm));
    call.add(bytes(recvcount, recvtype));
    MPI_Request request;
    int rc = PMPI_Iallgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

// Rooted vector collectives. The root lists the bytes of every member; the
// other ranks give their own.
int MPI_Scatterv(const void* sendbuf, const int sendcounts[], const int displs[], MPI_Datatype sendtype, void* recvbuf,
                 int recvcount, MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call("SV");
    call.add(comm_id(comm));
    call.add(world_of(comm, root));
    int rank = 0, size = 0;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &size);
    if (rank == root)
        for (int i = 0; i < size; ++i) call.add(bytes(sendcounts[i], sendtype));
    else
        call.add(bytes(recvcount, recvtype));
    MPI_Request request;
    int rc = PMPI_Iscatterv(sendbuf, sendcounts, displs, sendtype, recvbuf, recvcount, recvtype, root, comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

int MPI_Gatherv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, const int recvcounts[],
                const int displs[], MPI_Datatype recvtype, int root, MPI_Comm comm) {
    Call call("GV");
    call.add(comm_id(comm));
    call.add(world_of(comm, root));
    int rank = 0, size = 0;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &size);
    if (rank == root)
        for (int i = 0; i < size; ++i) call.add(bytes(recvcounts[i], recvtype));
    else
        call.add(bytes(sendcount, sendtype));
    MPI_Request request;
    int rc = PMPI_Igatherv(sendbuf, sendcount, sendtype, recvbuf, recvcounts, displs, recvtype, root, comm, &request);
    if (rc == MPI_SUCCESS) rc = polite_wait(&request, MPI_STATUS_IGNORE);
    return rc;
}

}  // extern "C"
