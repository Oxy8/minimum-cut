// Command line, input validation, output and timing of the MPI program. The
// behaviour matches sequential/src/grid_cut.cpp.
//
// Changes from the AI version (mpi/src/main.cpp): the ranks learn where they
// run (node, socket, core) during startup, before the input is read; after the
// timed part all ranks meet without spinning (ranks left without a block wait
// there, see gridcut::finish); GRID_CUT_STATS reports a breakdown per stage
// and, since mpi-opt-2, where every rank runs (each rank pins itself to cores).
//
// Change in mpi-opt-5: before MPI_Init the program asks Open MPI for shared
// memory between the ranks of a node (choose_transport below).
#include "solver.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::int64_t max_cells = 1000000;
constexpr std::int64_t max_capacity = 1000000000;

struct Instance {
    int width = 0;
    int height = 0;
    std::vector<std::int32_t> capacities;
};

class Tokens {
public:
    explicit Tokens(std::string_view text) : text(text) {}

    std::string_view next() {
        constexpr std::string_view space = " \t\n\v\f\r";
        std::size_t begin = text.find_first_not_of(space);
        if (begin == std::string_view::npos) return text = {};
        text.remove_prefix(begin);
        std::size_t end = std::min(text.find_first_of(space), text.size());
        std::string_view token = text.substr(0, end);
        text.remove_prefix(end);
        return token;
    }

    std::int64_t integer(const char* field) {
        std::string_view token = next();
        if (token.empty()) throw std::runtime_error(std::string("missing ") + field);
        std::int64_t value = 0;
        const char* end = token.data() + token.size();
        auto parsed = std::from_chars(token.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::runtime_error(std::string("invalid integer for ") + field);
        return value;
    }

private:
    std::string_view text;
};

Instance read_instance(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open instance file");
    std::string text;
    std::vector<char> chunk(1 << 20);
    while (file.read(chunk.data(), static_cast<std::streamsize>(chunk.size())) || file.gcount() > 0)
        text.append(chunk.data(), static_cast<std::size_t>(file.gcount()));
    Tokens tokens(text);
    std::int64_t width = tokens.integer("width");
    std::int64_t height = tokens.integer("height");
    if (width < 1 || height < 1 || width > max_cells || height > max_cells / width)
        throw std::runtime_error("invalid grid dimensions");
    Instance instance;
    instance.width = static_cast<int>(width);
    instance.height = static_cast<int>(height);
    const int cells = static_cast<int>(width * height);
    instance.capacities.resize(static_cast<std::size_t>(cells) * gridcut::input_fields);
    for (int u = 0; u < cells; ++u) {
        std::int32_t* cell = &instance.capacities[static_cast<std::size_t>(u) * gridcut::input_fields];
        for (int k = 0; k < gridcut::input_fields; ++k) {
            std::int64_t value = tokens.integer("capacity");
            if (value < 0 || value > max_capacity) throw std::runtime_error("capacity out of range");
            cell[k] = static_cast<std::int32_t>(value);
        }
        bool last_column = u % instance.width == instance.width - 1;
        bool last_row = u / instance.width == instance.height - 1;
        if ((last_column && cell[2] != 0) || (last_row && cell[3] != 0))
            throw std::runtime_error("edge leaves the grid");
    }
    if (!tokens.next().empty()) throw std::runtime_error("unexpected data after the grid");
    return instance;
}

void print(const gridcut::Result& result) {
    std::string out = "value " + std::to_string(result.value) + "\n";
    out.reserve(out.size() + result.cells.size() * 6);
    char number[16];
    for (std::size_t i = 0; i < result.cells.size(); ++i) {
        auto written = std::to_chars(number, number + sizeof number, result.cells[i]);
        out.append(number, written.ptr);
        out.push_back(i % gridcut::result_fields == gridcut::result_fields - 1 ? '\n' : ' ');
    }
    std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    std::cout.flush();
}

// Open MPI on Hype picks the cm PML (libfabric's provider on the Ethernet
// card, priority 25) over ob1 (priority 20). With cm no BTL is used, so even
// two ranks of one node talk through TCP: 22 us per label round with 2 ranks
// on a node, 1.4 us with ob1 and its shared-memory BTL (vader); 103-140 us
// against 6-8 us with 20 ranks (experiments/hype-explain.slurm). So, unless
// the environment already chose, ask for ob1 with shared memory inside a node
// and TCP between nodes. Open MPI reads these variables in MPI_Init; other MPI
// libraries ignore them. GRID_CUT_TRANSPORT=default leaves the choice to Open
// MPI, for comparison.
void choose_transport() {
    const char* transport = std::getenv("GRID_CUT_TRANSPORT");
    if (transport && std::string_view(transport) == "default") return;
    setenv("OMPI_MCA_pml", "ob1", 0);
    setenv("OMPI_MCA_btl", "self,vader,tcp", 0);
}

}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    choose_transport();
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        // Process startup: where every rank runs does not depend on the input.
        const gridcut::Context context = gridcut::make_context(MPI_COMM_WORLD);
        Instance instance;
        int valid = 1;
        if (rank == 0) {
            try {
                if (argc != 2) throw std::runtime_error("usage: grid_cut_mpi_opt5 INSTANCE");
                instance = read_instance(argv[1]);
            } catch (const std::exception& error) {
                std::cerr << "error: " << error.what() << std::endl;
                valid = 0;
            }
        }
        const double start = MPI_Wtime();
        MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (!valid) {
            MPI_Finalize();
            return 1;
        }
        gridcut::Result result = gridcut::solve(context, instance.width, instance.height, instance.capacities);
        const double elapsed = MPI_Wtime() - start;
        if (rank == 0) {
            print(result);
            std::cerr << "solve_seconds " << std::setprecision(12) << elapsed << '\n';
            if (std::getenv("GRID_CUT_STATS")) {
                const gridcut::Statistics& s = result.statistics;
                std::cerr << "layout " << s.columns << 'x' << s.rows << " crossing " << s.balance << " alignment " << s.alignment << " sweeps "
                          << s.sweeps[0] << '+' << s.sweeps[1] << " relabel_rounds " << s.relabel_rounds
                          << " nodes " << context.nodes << '\n';
                std::cerr << "work tree " << s.tree_work << " push " << s.push_work << " switches " << s.switches
                          << " global_relabels " << s.global_relabels << " gaps " << s.gaps << " augmentations "
                          << s.augmentations << " orphans " << s.orphans << '\n';
                const char* pml = std::getenv("OMPI_MCA_pml");
                std::cerr << "transport pml " << (pml ? pml : "default") << ' ' << gridcut::pacing_settings() << '\n';
                std::cerr << "stage max/mean seconds:";
                for (int k = 0; k < gridcut::stage_count; ++k)
                    std::cerr << ' ' << gridcut::stage_names[k] << '=' << s.stage_max[k] << '/'
                              << s.stage_sum[k] / (s.columns * s.rows);
                std::cerr << '\n';
            }
        }
        if (std::getenv("GRID_CUT_STATS")) gridcut::report_placement(context);
        gridcut::finish(context);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
