CXX := g++
COMMON_FLAGS := -std=c++17 -O2 -pthread -Iinclude

SOURCES := \
	tests/papers/run_experiment.cpp \
	src/graph.cpp \
	src/summary.cpp \
	src/builder/vertex_grouping.cpp \
	src/builder/closure_sampling.cpp \
	src/builder/path_statistics.cpp \
	src/builder/budget_selection.cpp \
	src/builder/build_summary.cpp \
	src/estimator/estimator.cpp \
	src/estimator/elimination_order.cpp \
	src/estimator/count_transition.cpp \
	src/estimator/bayesian_transition.cpp \
	src/estimator/weighted_execution.cpp

.PHONY: single openmp test clean

single: bin/wav_reproduce_single

openmp: bin/wav_reproduce_openmp

test: bin/vertex_grouping_test
	./bin/vertex_grouping_test

bin/vertex_grouping_test: tests/vertex_grouping_test.cpp src/builder/vertex_grouping.cpp src/graph.cpp src/builder/builder_internal.hpp $(wildcard include/wavsc/*.hpp) | bin
	$(CXX) $(COMMON_FLAGS) tests/vertex_grouping_test.cpp src/graph.cpp -o $@

bin/wav_reproduce_single: $(SOURCES) | bin
	$(CXX) $(COMMON_FLAGS) $(SOURCES) -o $@

bin/wav_reproduce_openmp: $(SOURCES) | bin
	$(CXX) $(COMMON_FLAGS) -fopenmp $(SOURCES) -o $@ -fopenmp

bin:
	mkdir -p $@

clean:
	rm -f bin/wav_reproduce_single bin/wav_reproduce_openmp bin/vertex_grouping_test
