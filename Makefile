CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread
.PHONY: test benchmark
test: build/test
	./build/test
benchmark: build/benchmark
	./build/benchmark
build/test: tests/test.cpp $(wildcard include/fluxserve/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@
build/benchmark: benchmarks/benchmark.cpp $(wildcard include/fluxserve/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@

worker: build/worker
build/worker: src/worker.cpp $(wildcard include/fluxserve/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@
