CXX ?= clang++
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_M),aarch64)
  ARCH_FLAGS := -mcpu=cortex-a53
  EXTRA_LDFLAGS :=
else ifneq (,$(findstring arm,$(UNAME_M)))
  ARCH_FLAGS := -march=armv8-a -mfpu=neon-vfpv4
  EXTRA_LDFLAGS := -latomic
else
  CXX := g++
  ARCH_FLAGS := -march=native
  EXTRA_LDFLAGS :=
endif

CXXFLAGS := -std=c++17 -O3 $(ARCH_FLAGS) -Wall -Wextra -Icrates/frostbite-serve/include -Icrates/frostbite-serve/src
LDFLAGS := -pthread -ldl -lcrypto $(EXTRA_LDFLAGS)

all: build/frostbite-serve build/test_serve

build:
	mkdir -p build

build/frostbite-serve: build crates/frostbite-serve/src/main.cpp crates/frostbite-serve/src/server.hpp crates/frostbite-serve/include/*.hpp
	$(CXX) $(CXXFLAGS) crates/frostbite-serve/src/main.cpp -o $@ $(LDFLAGS)

build/test_serve: build crates/frostbite-serve/tests/test_serve.cpp crates/frostbite-serve/src/server.hpp crates/frostbite-serve/include/*.hpp
	$(CXX) $(CXXFLAGS) crates/frostbite-serve/tests/test_serve.cpp -o $@ $(LDFLAGS)

clean:
	rm -rf build
