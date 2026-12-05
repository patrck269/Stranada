// rope_trained_context_test: kernels/rope_scaling.hpp `rope_trained_context` - which of a model file's keys names the context it
// was trained over (the "past the trained context" warning and YaRN's correction window both read it):
//   original_context_length wins when the file names one (a model that ships its own extension: its context_length is the extended one);
//   else context_length (Qwen4-35B-A3B: 1048576, Flash-Next: 262144);
//   else 0, and RopeScaling's 262144 default stays.
#include "strata/kernels/rope_scaling.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

using strata::kernels::rope_trained_context;

int main() {
    int bad = 0;
    auto check = [&](const char* what, double got, double want) {
        if (got != want) { ++bad; std::printf("FAIL %s: %.0f, expected %.0f\n", what, got, want); }
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check("qwen4: context_length 1M, no original", rope_trained_context(0, 1048576), 1048576);
    check("flash-next: context_length 262144", rope_trained_context(0, 262144), 262144);
    check("an extension in the file: original 32768 over context_length 131072", rope_trained_context(32768, 131072), 32768);
    check("neither key", rope_trained_context(0, 0), 0);
    check("a NaN original falls back to context_length", rope_trained_context(nan, 262144), 262144);
    check("a NaN context_length is no value", rope_trained_context(0, nan), 0);
    check("the struct default", strata::kernels::RopeScaling{}.orig_ctx, 262144);
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
