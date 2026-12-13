CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
PYTHON ?= python3
BUILD_DIR ?= build
RESULTS ?= results/sequential-$(shell date -u +%Y%m%dT%H%M%SZ)

.PHONY: all test benchmark instances clean
all: $(BUILD_DIR)/grid_cut

$(BUILD_DIR)/grid_cut: src/grid_cut.cpp Makefile
	mkdir -p "$(BUILD_DIR)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o "$@" "$<" $(LDLIBS)
	printf '%s\n' '$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)' > "$(BUILD_DIR)/compiler.txt"
	$(CXX) --version >> "$(BUILD_DIR)/compiler.txt"

test: $(BUILD_DIR)/grid_cut
	$(PYTHON) scripts/harness.py test --binary "$(BUILD_DIR)/grid_cut"

benchmark: $(BUILD_DIR)/grid_cut
	$(PYTHON) scripts/harness.py benchmark --binary "$(BUILD_DIR)/grid_cut" --build-info "$(BUILD_DIR)/compiler.txt" --output "$(RESULTS)"

instances:
	$(PYTHON) scripts/harness.py instances

clean:
	rm -f "$(BUILD_DIR)/grid_cut" "$(BUILD_DIR)/compiler.txt"
