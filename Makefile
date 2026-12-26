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

# Set ORT_ROOT to the extracted ONNX Runtime Linux C++ SDK directory.
onnx-test: build/onnx-test
	python scripts/export_model.py
	./build/onnx-test build/double.onnx
build/onnx-test: tests/onnx.cpp $(wildcard include/fluxserve/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -I$(ORT_ROOT)/include $< -L$(ORT_ROOT)/lib -Wl,-rpath,$(ORT_ROOT)/lib -lonnxruntime -o $@

build/trained-test: tests/trained.cpp $(wildcard include/fluxserve/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude $< -o $@
trained-test: build/trained-test
	./build/trained-test models/digits-32.weights models/digits-32.golden
	./build/trained-test models/digits-256.weights models/digits-256.golden

# Optional real-input parity, kept separate from lightweight CI smoke checks.
PYTHON ?= python
.PHONY: onnx-digits
onnx-digits: build/onnx-digits-test
	$(PYTHON) tests/onnx_digits.py
	./build/onnx-digits-test build/onnx-digits/digits32.onnx build/onnx-digits/golden.txt
build/onnx-digits-test: tests/onnx_digits.cpp $(wildcard include/fluxserve/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -I$(ORT_ROOT)/include $< -L$(ORT_ROOT)/lib -Wl,-rpath,$(ORT_ROOT)/lib -lonnxruntime -o $@
