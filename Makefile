CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread
.PHONY: test benchmark
test: build/test
	./build/test
benchmark: build/benchmark
	./build/benchmark
build/test: tests/test.cpp include/fluxserve/batcher.hpp include/fluxserve/mlp.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@
build/benchmark: benchmarks/benchmark.cpp include/fluxserve/batcher.hpp include/fluxserve/mlp.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@
