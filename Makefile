CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic
PYTHON ?= python3
BIN = build/grid_cut
RESULTS ?= results

.PHONY: all test benchmark instances
all: $(BIN)

$(BIN): sequential/src/grid_cut.cpp Makefile
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

test: $(BIN)
	$(PYTHON) -m unittest discover -s tests

benchmark: $(BIN)
	$(PYTHON) -m scripts.benchmark --binary $(BIN) --output "$(RESULTS)"

instances:
	$(PYTHON) -m scripts.generate
