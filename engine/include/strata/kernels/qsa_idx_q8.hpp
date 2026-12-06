// include/strata/kernels/qsa_idx_q8.hpp - STRATA_IDX_Q8=1: the QSA indexer's pooled keys as int8 rows.
//
// WHY.  A QSA layer keeps one pooled indexer key per 4-cell block for the WHOLE --max-context, in VRAM, for every
// session (the solo one and each --batch slot): `(max_cells/4 + 2) x 128` fp32 = 128 MiB per layer at 1M cells, 1.25 GiB
// per session on Qwen4-35B-A3B's 10 QSA layers.  KV streaming (--kv-resident) moves the K/V to pinned RAM, but the
// indexer has to score every block at every token, so its keys stay on the card.  On an 8 GB card two 1M slots plus the
// solo session took 3.75 GiB of keys alone, and no expert-cache slot was left.
//
// WHAT.  With the switch on, a pooled row is 128 int8 codes followed by one fp32 scale (132 bytes instead of 512):
//     scale = max|k| / 127,   q[d] = round_half_even(k[d] * (127 / max|k|)) clamped to [-127, 127],   k'[d] = q[d] * scale
// Every scorer reads k' (the dequantized key) where it read k, and does its own arithmetic unchanged.  The SPARE key
// (`dead`, the block being filled) stays fp32: every scorer reads `dead` itself at block n_bid, never the pooled copy of
// it, so the spare's pooled row is not written in this mode.  The indexer only RANKS blocks for the top-k; the attention
// over the selected cells reads the K/V cache, which this does not touch.  The DeepSeek-V3.2 lightning indexer, which
// this indexer follows, keeps its keys in FP8.
//
// The switch is process-wide and set once at start, before any session is carved (generate.cpp); it needs the native
// indexer append and the fast block select (the reference kernels in qsa.cu read fp32 rows).  It is off by default.
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

/// The process-wide switch.  A function-local static in an inline function: one object in the whole program.
inline std::atomic<bool>& qsa_idx_q8_flag() {
    static std::atomic<bool> on{false};
    return on;
}
inline bool qsa_idx_q8() { return qsa_idx_q8_flag().load(std::memory_order_relaxed); }
inline void qsa_idx_q8_set(bool on) { qsa_idx_q8_flag().store(on, std::memory_order_relaxed); }

/// Bytes of one pooled row of `idx_dim` keys in the format `q8` names (the current one by default).
inline uint64_t qsa_idx_row_bytes_for(int64_t idx_dim, bool q8) {
    return q8 ? (uint64_t) idx_dim + sizeof(float) : (uint64_t) idx_dim * sizeof(float);
}
inline uint64_t qsa_idx_row_bytes(int64_t idx_dim) { return qsa_idx_row_bytes_for(idx_dim, qsa_idx_q8()); }

/// The host reference of the device quantizer (native_qsa_indexer.cu `q8_store`): the same operations in the same
/// order, each a single IEEE fp32 operation, so the bytes agree with the device's.  `row` receives `n` codes and the
/// scale after them (unaligned: memcpy).
inline void qsa_idx_q8_quantize_row(const float* x, int n, uint8_t* row) {
    float amax = 0.0f;
    for (int d = 0; d < n; ++d) amax = std::fmax(amax, std::fabs(x[d]));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int d = 0; d < n; ++d) {
        float r = std::nearbyint(x[d] * inv);   // round half to even (the default rounding mode), as __float2int_rn
        r = r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r;
        row[d] = (uint8_t) (int8_t) r;
    }
    const float scale = amax / 127.0f;
    std::memcpy(row + n, &scale, sizeof scale);
}
inline float qsa_idx_q8_value(const uint8_t* row, int n, int d) {
    float scale;
    std::memcpy(&scale, row + n, sizeof scale);
    return (float) (int8_t) row[d] * scale;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
/// Four consecutive keys of pooled row `row` from column `col` (a multiple of 4), in either format.  `pooled` is the
/// state's `idx_pooled` as the scorers already take it (`const float*`); in the int8 format it addresses bytes.
template <bool Q8, int DIM>
__device__ __forceinline__ float4 qsa_idx_key4(const float* __restrict__ pooled, int64_t row, int col) {
    if constexpr (!Q8) {
        return *reinterpret_cast<const float4*>(pooled + row * DIM + col);
    } else {
        const char* r = reinterpret_cast<const char*>(pooled) + row * (int64_t) (DIM + 4);
        const char4 q = *reinterpret_cast<const char4*>(r + col);
        const float s = *reinterpret_cast<const float*>(r + DIM);
        return make_float4((float) q.x * s, (float) q.y * s, (float) q.z * s, (float) q.w * s);
    }
}
#endif

}  // namespace strata::kernels
