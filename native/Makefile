MLX_ROOT ?= /opt/homebrew
CFLAGS = -O3 -Wall -fmodules-cache-path=$(CURDIR)/build/cache
.PHONY: run
run: build/bench build/kernels.metallib
	./build/bench
build:
	mkdir -p build
build/kernels.metallib: kernels.metal ../pair.metal ../direct.metal | build
	xcrun metal -O3 -fmodules-cache-path=$(CURDIR)/build/cache -c $< -o build/kernels.air
	xcrun metallib build/kernels.air -o $@
build/baseline.o: baseline.cpp | build
	clang++ -std=c++20 -O3 -I$(MLX_ROOT)/include -c $< -o $@
build/bench.o: bench.m | build
	clang $(CFLAGS) -fobjc-arc -c $< -o $@
build/bench: build/bench.o build/baseline.o
	clang++ $^ -framework Foundation -framework Metal -L$(MLX_ROOT)/lib -Wl,-rpath,$(MLX_ROOT)/lib -lmlx -o $@
