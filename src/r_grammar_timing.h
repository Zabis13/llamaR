#pragma once

#include <chrono>

// Read deltas only around synchronous calls on the current R thread.
namespace llamar_timing {
inline thread_local double build_s = 0;
inline thread_local double compile_s = 0;

struct timer {
    using clock = std::chrono::steady_clock;
    double & total;
    clock::time_point start = clock::now();

    ~timer() {
        total += std::chrono::duration<double>(clock::now() - start).count();
    }
};
}
