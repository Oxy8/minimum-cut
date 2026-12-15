MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
OPENMP ?= -fopenmp
MPIEXEC ?= mpiexec
PYTHON ?= python3
BUILD_DIR ?= build
SOURCES = src/main.cpp src/solver.cpp
HEADERS = src/solver.hpp src/region.hpp src/placement.hpp

.PHONY: all test clean
all: $(BUILD_DIR)/grid_cut_mpi_opt4

$(BUILD_DIR)/grid_cut_mpi_opt4: $(SOURCES) $(HEADERS) Makefile
	mkdir -p "$(BUILD_DIR)"
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP) $(LDFLAGS) -o "$@" $(SOURCES) $(LDLIBS)
	printf '%s\n' '$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $(OPENMP) $(LDFLAGS) -o $@ $(SOURCES) $(LDLIBS)' > "$(BUILD_DIR)/compiler.txt"
	$(MPICXX) --version >> "$(BUILD_DIR)/compiler.txt"

test: $(BUILD_DIR)/grid_cut_mpi_opt4
	$(PYTHON) scripts/test_mpi_opt4.py --binary "$(BUILD_DIR)/grid_cut_mpi_opt4" --mpiexec "$(MPIEXEC)"

clean:
	rm -f "$(BUILD_DIR)/grid_cut_mpi_opt4" "$(BUILD_DIR)/compiler.txt"
