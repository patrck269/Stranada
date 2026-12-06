// session_rope_share_test - sessions on one device share ONE RoPE table (session.cpp, rope_owner): the second
// session's carve leaves the table out and rotates by the first's, and once the owner is released a later
// session builds its own instead of borrowing the freed one.  Needs a CUDA device (77 = skipped).
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using namespace strata::core;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaSetDevice(0);
    const ModelGeometry& g = kCompiledGeometry;
    if (g.n_qsa_layers() == 0) {
        std::printf("the compiled geometry has no QSA layer: skipped\n");
        return 77;
    }
    const int64_t cells = 16384, K = g.n_expert_used;
    const uint64_t rope = (uint64_t) cells * (g.n_rot / 2) * 4 * 2;

    struct Carved {
        SessionState s;
        void* buf = nullptr;
        uint64_t bytes = 0;
    };
    std::vector<Carved> v(3);
    auto carve = [&](Carved& c) -> bool {
        c.bytes = session_bytes(g, cells, K);
        if (cudaMalloc(&c.buf, c.bytes) != cudaSuccess) return false;
        const uint64_t used = session_init(g, cells, K, c.buf, c.s);
        return used != 0 && used <= c.bytes;
    };
    auto table = [](const Carved& c) { return c.s.qsa_states[c.s.qsa_primary()].cos_tab; };
    auto owns = [](const Carved& c) { return c.s.qsa_states[c.s.qsa_primary()].owns_rope; };

    if (!carve(v[0])) { std::printf("FAIL  the first session's carve\n"); return 1; }
    check(owns(v[0]), "the first session on the device owns the table");
    const float* t0 = table(v[0]);
    check(t0 >= (const float*) v[0].buf && t0 < (const float*) ((const char*) v[0].buf + v[0].bytes),
          "the owner's table lies in its own arena");

    if (!carve(v[1])) { std::printf("FAIL  the second session's carve\n"); return 1; }
    check(!owns(v[1]) && table(v[1]) == t0, "the second session rotates by the first one's table");
    check(v[0].bytes - v[1].bytes >= rope && v[0].bytes - v[1].bytes < rope + 4096,
          "the second session's carve is smaller by the table");

    // the owner goes (its borrower first, as the engine must): a later session must not borrow its freed table
    session_release(v[1].s);
    cudaFree(v[1].buf);
    session_release(v[0].s);
    cudaFree(v[0].buf);
    if (!carve(v[2])) { std::printf("FAIL  the session after the release\n"); return 1; }
    check(owns(v[2]), "after the owner's release the next session owns a table again");
    check(table(v[2]) >= (const float*) v[2].buf &&
              table(v[2]) < (const float*) ((const char*) v[2].buf + v[2].bytes),
          "and that table lies in its own arena");
    check(v[2].bytes == v[0].bytes, "and its carve has the table's bytes again");
    session_release(v[2].s);
    cudaFree(v[2].buf);
    for (Carved& c : v) delete[] c.s.qsa_states;

    std::printf(failures == 0 ? "PASS\n" : "FAILED (%d)\n", failures);
    return failures == 0 ? 0 : 1;
}
