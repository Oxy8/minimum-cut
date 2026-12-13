#!/usr/bin/env python3
"""Trace-driven prediction of MPI run times on a modelled cluster such as Hype.

  trace    runs a program locally with the mpitrace preload; any number of
           ranks, even far more than this machine has cores
  replay   replays such a trace on a modelled cluster and prints the predicted
           solve time with a breakdown of where it goes
  predict  trace once, then replay on every requested platform

The trace holds, for every rank, the CPU time of each computation burst and
every MPI call. Replaying it gives each rank its own simulated clock: bursts are
scaled by the speed of the target cores (and by hyperthread sharing), messages
take latency plus size over bandwidth of the link between the two ranks
(same socket, other socket, other node; network cards serialise inter-node
traffic), and collectives use hierarchical cost models. The solve time is the
time on rank 0 between its first and last MPI_Wtime call, which is the interval
both MPI programs report.

What it does not model: memory bandwidth and cache sharing between ranks of a
socket, NUMA effects beyond message latency, operating system noise, and MPI
protocol details. Calibrate --cpu-factor with a sequential run on the target
(time on the target divided by time here).
"""
import argparse
import heapq
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "build" / "libmpitrace.so"

# Inter-node networks: one-way latency (s) and bandwidth (bytes/s) per link.
NETWORKS = {
    "gbe": (50e-6, 117e6),       # Gigabit Ethernet, TCP
    "10gbe": (15e-6, 1.15e9),    # 10 Gigabit Ethernet, TCP
    "ib": (1.8e-6, 6.0e9),       # InfiniBand FDR
}


@dataclass
class Platform:
    name: str = "hype"
    nodes: int = 1
    sockets: int = 2
    cores: int = 10               # per socket
    threads: int = 2              # per core
    distribution: str = "block:block"
    cpu_factor: float = 1.5       # target seconds per traced second (measured on Hype)
    ht_factor: float = 1.6        # extra slowdown when both hyperthreads of a core are busy
    socket_latency: float = 0.4e-6
    socket_bandwidth: float = 6e9
    node_latency: float = 0.8e-6  # between the two sockets of a node
    node_bandwidth: float = 4e9
    net: str = "gbe"
    net_latency: float = 50e-6
    net_bandwidth: float = 117e6
    overhead: float = 0.3e-6      # CPU cost of posting or completing one message

    def describe(self):
        return (f"{self.name}: {self.nodes} node(s) x {self.sockets} socket(s) x {self.cores} cores x "
                f"{self.threads} threads, {self.distribution}, cpu x{self.cpu_factor:g}, net {self.net}")


def hype(nodes, net="gbe", **changes):
    latency, bandwidth = NETWORKS[net]
    return Platform(nodes=nodes, net=net, net_latency=latency, net_bandwidth=bandwidth, **changes)


def local_platform():
    """This machine, for validating the replay against real runs."""
    return Platform(name="local", nodes=1, sockets=1, cores=os.cpu_count() // 2 or 1, threads=2,
                    cpu_factor=1.0, ht_factor=1.3, socket_latency=0.3e-6, socket_bandwidth=10e9,
                    node_latency=0.3e-6, node_bandwidth=10e9, net="none")


@dataclass
class Place:
    node: int
    socket: int
    core: int      # global core id within the node
    shared: bool   # another rank runs on the other hyperthread of this core


def placement(platform, ranks):
    """Slurm-like placement: tasks spread over nodes in blocks, then over
    sockets in blocks (block:block) or round-robin (block:cyclic)."""
    nodes = min(platform.nodes, ranks)
    base, extra = divmod(ranks, nodes)
    per_node = [base + (1 if n < extra else 0) for n in range(nodes)]
    cores = platform.sockets * platform.cores
    places = []
    for node, count in enumerate(per_node):
        if count > cores * platform.threads:
            raise ValueError(f"{count} ranks do not fit on a node of {cores * platform.threads} threads")
        cyclic = platform.distribution.split(":")[-1] == "cyclic"
        for i in range(count):
            slot = i // platform.threads if count > cores else i
            if cyclic:
                socket = slot % platform.sockets
                core = socket * platform.cores + slot // platform.sockets
            else:
                socket = slot // platform.cores
                core = slot
            places.append(Place(node, socket, core, count > cores and (i ^ 1) < count))
    return places


def read_traces(folder):
    folder = Path(folder)
    files = sorted(folder.glob("rank-*.trace"), key=lambda p: int(p.stem.split("-")[1]))
    if not files:
        raise ValueError(f"no rank-N.trace files in {folder}")
    events, comms = [], []
    for rank, path in enumerate(files):
        if path.stem != f"rank-{rank}":
            raise ValueError(f"missing trace for rank {rank}")
        local, items = {}, []
        for line in path.read_text().splitlines():
            parts = line.split()
            if parts[0] == "comm":
                local_id, occurrence, size = map(int, parts[1:4])
                members = tuple(map(int, parts[4:4 + size]))
                local[local_id] = (members, occurrence)
                continue
            kind, cpu = parts[0], float(parts[1])
            items.append((kind, cpu, [int(x) for x in parts[2:]]))
        events.append(items)
        comms.append(local)
    return events, comms


class Replay:
    def __init__(self, platform, events, comms):
        self.p = platform
        self.events, self.comms = events, comms
        self.n = len(events)
        self.place = placement(platform, self.n)
        self.clock = [0.0] * self.n
        self.position = [0] * self.n
        self.charged = [False] * self.n
        self.requests = [dict() for _ in range(self.n)]
        self.sends = {}                    # (channel, index) -> arrival time
        self.send_count = defaultdict(int)
        self.recv_count = defaultdict(int)
        self.collectives = {}              # (comm, sequence) -> state
        self.collective_count = defaultdict(int)
        self.waiting = defaultdict(set)    # blocking key -> ranks
        self.nic_out = [0.0] * platform.nodes
        self.nic_in = [0.0] * platform.nodes
        self.marks = [[] for _ in range(self.n)]
        self.intervals = [[] for _ in range(self.n)]  # (kind, start, end)
        self.counts = defaultdict(int)
        self.volume = defaultdict(int)

    # ---- costs -------------------------------------------------------------

    def speed(self, rank):
        return self.p.cpu_factor * (self.p.ht_factor if self.place[rank].shared else 1.0)

    def link(self, a, b):
        pa, pb = self.place[a], self.place[b]
        if pa.node != pb.node:
            return "net", self.p.net_latency, self.p.net_bandwidth
        if pa.socket != pb.socket:
            return "node", self.p.node_latency, self.p.node_bandwidth
        return "socket", self.p.socket_latency, self.p.socket_bandwidth

    def message(self, src, dst, size, start):
        """Returns (arrival at dst, time the sender is done)."""
        level, latency, bandwidth = self.link(src, dst)
        start += self.p.overhead
        if level != "net":
            return start + latency + size / bandwidth, start + size / bandwidth
        ns, nd = self.place[src].node, self.place[dst].node
        begin = max(start, self.nic_out[ns])
        self.nic_out[ns] = begin + size / bandwidth
        arrival = max(begin + latency + size / bandwidth, self.nic_in[nd] + size / bandwidth)
        self.nic_in[nd] = arrival
        return arrival, self.nic_out[ns]

    def intra(self, members, size):
        """One binomial-tree pass inside the nodes (all nodes in parallel)."""
        per_node = defaultdict(int)
        sockets = set()
        for m in members:
            per_node[self.place[m].node] += 1
            sockets.add((self.place[m].node, self.place[m].socket))
        inside = max(per_node.values())
        if inside < 2:
            return 0.0
        one_socket = len(sockets) == len(per_node)
        latency = self.p.socket_latency if one_socket else self.p.node_latency
        bandwidth = self.p.socket_bandwidth if one_socket else self.p.node_bandwidth
        return math.ceil(math.log2(inside)) * (latency + size / bandwidth)

    def inter(self, members, size):
        """One recursive-doubling pass between node leaders."""
        nodes = len({self.place[m].node for m in members})
        if nodes < 2:
            return 0.0
        return math.ceil(math.log2(nodes)) * (self.p.net_latency + size / self.p.net_bandwidth)

    def tree(self, members, size):
        return self.intra(members, size) + self.inter(members, size)

    def finish_collective(self, kind, members, arrived):
        """Exit time of every member, given their entry times and arguments."""
        entry = {m: arrived[m][0] for m in members}
        args = {m: arrived[m][1] for m in members}
        o = self.p.overhead
        if kind in ("A", "IA", "Y", "AG"):
            size = args[members[0]][-1] if kind != "Y" else 8
            if kind == "AG":
                size *= len(members)
            # reduce inside nodes, combine between nodes, broadcast inside nodes
            cost = 2 * self.intra(members, size) + self.inter(members, size)
            end = max(entry.values()) + cost + o
            return {m: end for m in members}
        if kind == "B":
            root = args[members[0]][0]
            size = args[members[0]][1]
            exits = {m: max(entry[m], entry[root] + self.tree(members, size)) + o for m in members}
            exits[root] = entry[root] + o
            return exits
        if kind == "D":
            root = args[members[0]][0]
            size = args[members[0]][1]
            exits = {m: entry[m] + o for m in members}
            exits[root] = max(entry.values()) + self.tree(members, size) + o
            return exits
        if kind == "SV":
            root = args[members[0]][0]
            sizes = dict(zip(members, args[root][1:]))
            exits = {}
            free = entry[root]
            for m in sorted((m for m in members if m != root), key=lambda m: max(entry[m], entry[root])):
                arrival, sent = self.message(root, m, sizes[m], max(free, entry[m]))
                free = sent
                exits[m] = max(entry[m], arrival) + o
            exits[root] = free + sizes[root] / self.p.socket_bandwidth + o
            return exits
        if kind == "GV":
            root = args[members[0]][0]
            sizes = dict(zip(members, args[root][1:]))
            exits = {}
            free = entry[root]
            for m in sorted((m for m in members if m != root), key=lambda m: max(entry[m], entry[root])):
                level, latency, bandwidth = self.link(m, root)
                if level == "net":
                    arrival, sent = self.message(m, root, sizes[m], max(entry[m], entry[root], free))
                else:
                    start = max(entry[m], entry[root], free)
                    arrival = start + latency + sizes[m] / bandwidth
                    sent = arrival
                free = arrival
                exits[m] = sent + o
            exits[root] = free + sizes[root] / self.p.socket_bandwidth + o
            return exits
        raise ValueError(f"unknown collective {kind}")

    # ---- event processing --------------------------------------------------

    def comm(self, rank, local_id):
        return self.comms[rank][local_id]

    def record(self, rank, kind, start, end):
        if end > start:
            self.intervals[rank].append((kind, start, end))

    def resolve(self, rank, request):
        """Completion time of a request, or a key to wait on."""
        entry = self.requests[rank][request]
        if entry[0] == "done":
            return entry[1], None
        if entry[0] == "recv":
            _, channel, index, posted = entry
            arrival = self.sends.get((channel, index))
            if arrival is None:
                return None, ("chan", channel)
            return max(arrival, posted), None
        _, key = entry
        state = self.collectives[key]
        if state["exit"] is None:
            return None, ("coll", key)
        return state["exit"][rank], None

    def arrive(self, rank, kind, comm_id, args):
        members, occurrence = self.comm(rank, comm_id)
        sequence = self.collective_count[(rank, members, occurrence)]
        self.collective_count[(rank, members, occurrence)] += 1
        key = (members, occurrence, sequence)
        state = self.collectives.setdefault(key, {"arrived": {}, "exit": None, "kind": kind})
        state["arrived"][rank] = (self.clock[rank], args)
        if len(state["arrived"]) == len(members):
            state["exit"] = self.finish_collective(kind, list(members), state["arrived"])
            self.wake(("coll", key))
        return key

    def wake(self, key):
        for rank in self.waiting.pop(key, ()):
            heapq.heappush(self.heap, (self.clock[rank], rank))

    def step(self, rank):
        """Processes the next event of rank. Returns a key if it must wait."""
        kind, cpu, args = self.events[rank][self.position[rank]]
        if not self.charged[rank]:
            start = self.clock[rank]
            self.clock[rank] += cpu * self.speed(rank)
            self.record(rank, "compute", start, self.clock[rank])
            self.charged[rank] = True
            if kind in ("A", "B", "D", "SV", "GV", "AG", "Y"):
                self.requests[rank]["__blocking__"] = ("coll", self.arrive(rank, kind, args[0], args[1:]))
                self.counts[kind] += 1
                if kind in ("SV", "GV") and len(args) > 3:
                    self.volume[kind] += sum(args[2:])
        now = self.clock[rank]
        if kind == "W":
            self.marks[rank].append(now)
        elif kind == "F":
            pass
        elif kind == "I":
            request, dst, tag, comm_id, size = args
            channel = (rank, dst, self.comm(rank, comm_id), tag)
            index = self.send_count[channel]
            self.send_count[channel] += 1
            arrival, sent = self.message(rank, dst, size, now)
            self.sends[(channel, index)] = arrival
            self.requests[rank][request] = ("done", sent)
            self.clock[rank] = now + self.p.overhead
            self.counts["p2p"] += 1
            self.volume["p2p"] += size
            self.wake(("chan", channel))
        elif kind == "R":
            request, src, tag, comm_id, size = args
            channel = (src, rank, self.comm(rank, comm_id), tag)
            index = self.recv_count[channel]
            self.recv_count[channel] += 1
            self.requests[rank][request] = ("recv", channel, index, now)
            self.clock[rank] = now + self.p.overhead
        elif kind == "IA":
            request, comm_id, size = args
            self.requests[rank][request] = ("coll", self.arrive(rank, kind, comm_id, [size]))
            self.counts["IA"] += 1
            self.clock[rank] = now + self.p.overhead
        elif kind == "X":
            count, ids = args[0], args[1:]
            end = now
            for request in ids:
                done, key = self.resolve(rank, request)
                if key is not None:
                    return key
                end = max(end, done)
            for request in ids:
                del self.requests[rank][request]
            self.record(rank, "wait", now, end)
            self.clock[rank] = end + self.p.overhead * count
        else:
            done, key = self.resolve(rank, "__blocking__")
            if key is not None:
                return key
            del self.requests[rank]["__blocking__"]
            self.record(rank, kind, now, done)
            self.clock[rank] = max(now, done)
        self.position[rank] += 1
        self.charged[rank] = False
        return None

    def run(self):
        self.heap = [(0.0, r) for r in range(self.n)]
        heapq.heapify(self.heap)
        while self.heap:
            _, rank = heapq.heappop(self.heap)
            while self.position[rank] < len(self.events[rank]):
                key = self.step(rank)
                if key is not None:
                    self.waiting[key].add(rank)
                    break
                if self.heap and self.clock[rank] > self.heap[0][0]:
                    heapq.heappush(self.heap, (self.clock[rank], rank))
                    break
        stuck = [r for r in range(self.n) if self.position[r] < len(self.events[r])]
        if stuck:
            raise RuntimeError(f"replay deadlocked; ranks {stuck[:8]} cannot proceed")

    def summary(self):
        marks = self.marks[0]
        if len(marks) < 2:
            raise ValueError("rank 0 has fewer than two MPI_Wtime calls")
        start, end = marks[0], marks[-1]
        span = end - start
        time = defaultdict(float)
        compute = []
        for rank in range(self.n):
            busy = 0.0
            for kind, a, b in self.intervals[rank]:
                overlap = min(b, end) - max(a, start)
                if overlap > 0:
                    time[kind] += overlap
                    if kind == "compute":
                        busy += overlap
            compute.append(busy)
        names = {"compute": "compute", "wait": "point-to-point wait", "A": "allreduce/barrier",
                 "B": "broadcast", "D": "reduce", "SV": "scatterv", "GV": "gatherv", "AG": "allgather",
                 "Y": "communicator setup"}
        total = span * self.n
        breakdown = {names.get(k, k): v / total for k, v in sorted(time.items(), key=lambda kv: -kv[1])}
        idle = 1 - sum(time.values()) / total if total else 0
        breakdown["idle (finished or before first call)"] = idle
        mean = sum(compute) / self.n
        return {
            "platform": self.p.describe(),
            "ranks": self.n,
            "solve_seconds": span,
            "share_of_rank_time": breakdown,
            "compute_balance_max_over_mean": max(compute) / mean if mean else 1.0,
            "counts": dict(self.counts),
            "bytes": dict(self.volume),
        }


def replay(folder, platform):
    events, comms = read_traces(folder)
    simulation = Replay(platform, events, comms)
    simulation.run()
    return simulation.summary()


def build_library():
    source = HERE / "mpitrace.cpp"
    if LIBRARY.exists() and LIBRARY.stat().st_mtime >= source.stat().st_mtime:
        return
    LIBRARY.parent.mkdir(exist_ok=True)
    subprocess.run([os.environ.get("MPICXX", "mpicxx"), "-O2", "-std=c++17", "-shared", "-fPIC",
                    "-o", str(LIBRARY), str(source)], check=True)


def trace(binary, ranks, arguments, folder, launcher="mpiexec -n {ranks}", timeout=3600):
    build_library()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("rank-*.trace"):
        old.unlink()
    environment = dict(os.environ, MPITRACE_DIR=str(folder), LD_PRELOAD=str(LIBRARY))
    command = [*shlex.split(launcher.format(ranks=ranks)), str(binary), *map(str, arguments)]
    result = subprocess.run(command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"traced run failed: {result.stderr.strip()[-400:]}")
    return result.stderr


def platform_from(args, nodes, net):
    if args.preset == "local":
        return local_platform()
    return hype(nodes, net, sockets=args.sockets, cores=args.cores, threads=args.threads,
                distribution=args.distribution, cpu_factor=args.cpu_factor, ht_factor=args.ht_factor)


def print_summary(result, verbose):
    print(f"{result['platform']}, {result['ranks']} ranks: predicted solve {result['solve_seconds']:.6f} s")
    if verbose:
        for name, share in result["share_of_rank_time"].items():
            if share >= 0.0005:
                print(f"    {name:38s} {100 * share:6.1f} %")
        print(f"    compute balance (max/mean)             {result['compute_balance_max_over_mean']:.2f}")
        print(f"    calls {result['counts']}  bytes {result['bytes']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("trace", "predict"):
        sub = commands.add_parser(name)
        sub.add_argument("--binary", type=Path, required=True)
        sub.add_argument("--ranks", type=int, required=True)
        sub.add_argument("--launcher", default="mpiexec -n {ranks}")
        sub.add_argument("--folder", type=Path, help="where to keep the trace (default: temporary)")
        sub.add_argument("arguments", nargs="*")
    replay_command = commands.add_parser("replay")
    replay_command.add_argument("folder", type=Path)
    for sub in (commands.choices["predict"], replay_command):
        sub.add_argument("--preset", choices=["hype", "local"], default="hype")
        sub.add_argument("--nodes", type=int, nargs="+", default=[1])
        sub.add_argument("--net", choices=sorted(NETWORKS), nargs="+", default=["gbe"])
        sub.add_argument("--sockets", type=int, default=2)
        sub.add_argument("--cores", type=int, default=10, help="per socket")
        sub.add_argument("--threads", type=int, default=2, help="per core")
        sub.add_argument("--distribution", default="block:block")
        sub.add_argument("--cpu-factor", type=float, default=1.5)
        sub.add_argument("--ht-factor", type=float, default=1.6)
        sub.add_argument("--json", action="store_true")
        sub.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.command in ("trace", "predict"):
        folder = args.folder or Path(tempfile.mkdtemp(prefix="hypesim-"))
        stderr = trace(args.binary, args.ranks, args.arguments, folder, args.launcher)
        if args.command == "trace":
            print(stderr.strip())
            print(f"trace in {folder}")
            return
    else:
        folder = args.folder
    results = []
    for nodes in args.nodes:
        for net in (args.net if nodes > 1 else args.net[:1]):
            result = replay(folder, platform_from(args, nodes, net))
            results.append(result)
            if not args.json:
                print_summary(result, args.verbose)
    if args.json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
