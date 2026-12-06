// src/kernels/qsa_idx_q8_parity.cpp - STRATA_IDX_Q8 (strata/kernels/qsa_idx_q8.hpp): the QSA indexer's pooled keys as int8
// rows.  Synthetic keys, no model.  Checks:
//   1. the native append (first cell, completed blocks, tail; two prompt batches and single-cell steps) writes the same
//      `dead`, tail and block position in both formats, and every completed block's int8 row is byte for byte the host
//      reference quantization (qsa_idx_q8_quantize_row) of the fp32 row the fp32 format writes;
//   2. every scorer the int8 format runs (decode multi, QSAROWS rows, slots, slot groups, the prompt path's warp kernel and
//      the tensor-core scorer) gives, from the int8 rows, the same score bits as the fp32 scorer from the dequantized rows:
//      the format changes the keys and nothing after them;
//   3. how many selected cells the int8 keys share with the fp32 keys (printed; a floor catches a broken quantizer).
// Exit 0 pass, 1 fail, 77 skip (no CUDA device).
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_idx_q8.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

constexpr int64_t kMaxCells = 32768;
int g_fail = 0;
void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_fail;
}

struct Index {   // one layer's indexer state in one format
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    k::QsaIndexerBuffers buffers() const { return {tail, dead, pooled, block_pos}; }
};
Index make_index(const k::QsaShapes& s, int64_t rows, bool q8) {
    Index x;
    const size_t pooled_bytes = (size_t) rows * k::qsa_idx_row_bytes_for(s.idx_dim, q8);
    ck(cudaMalloc(&x.tail, (size_t) (s.idx_block - 1) * s.idx_dim * 4));
    ck(cudaMalloc(&x.dead, (size_t) s.idx_dim * 4));
    ck(cudaMalloc((void**) &x.pooled, pooled_bytes));
    ck(cudaMalloc(&x.block_pos, 4));
    ck(cudaMemset(x.tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4));
    ck(cudaMemset(x.dead, 0, (size_t) s.idx_dim * 4));
    ck(cudaMemset(x.pooled, 0, pooled_bytes));
    ck(cudaMemset(x.block_pos, 0, 4));
    return x;
}
void free_index(Index& x) { ck(cudaFree(x.tail)); ck(cudaFree(x.dead)); ck(cudaFree(x.pooled)); ck(cudaFree(x.block_pos)); }

// `n` cells of raw keys through the native append in the current format: two prompt batches, then single-cell steps
void append_all(const Index& x, const float* d_raw, int64_t n, const float* d_gamma, const k::QsaShapes& s, cudaStream_t st) {
    const int64_t a = n / 2 + 1, b = n - 9;   // [0, a) and [a, b) as prompts, then the decode steps [b, n)
    k::native_qsa_indexer_append_batch(d_raw, a, 0, 0, d_gamma, 1e-6f, x.buffers(), s, kMaxCells, k::rope_scaling(), st);
    k::native_qsa_indexer_append_batch(d_raw + a * s.idx_dim, b - a, a, 0, d_gamma, 1e-6f, x.buffers(), s, kMaxCells,
                                       k::rope_scaling(), st);
    int32_t* d_pos = nullptr;
    ck(cudaMalloc(&d_pos, 4));
    for (int64_t p = b; p < n; ++p) {
        const int32_t pos = (int32_t) p;
        ck(cudaMemcpyAsync(d_pos, &pos, 4, cudaMemcpyHostToDevice, st));
        k::native_qsa_indexer_append(d_raw + p * s.idx_dim, d_pos, 0, d_gamma, 1e-6f, x.buffers(), s, kMaxCells,
                                     k::rope_scaling(), st);
        ck(cudaStreamSynchronize(st));
    }
    ck(cudaFree(d_pos));
}

bool same(const std::vector<float>& a, const std::vector<float>& b, size_t at, size_t n) {
    return std::memcmp(a.data() + at, b.data() + at, n * 4) == 0;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, max_blocks = kMaxCells / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t QI = s.idx_n_head * D;
    const int64_t n = 30001;   // cells written: 7,500 completed blocks
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st));
    std::mt19937 r(20261205);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> raw((size_t) (n * D)), gamma((size_t) D);
    for (auto& v : raw) v = nd(r);
    for (auto& v : gamma) v = 0.5f + std::fabs(nd(r));
    const float* d_raw = up(raw);
    const float* d_gamma = up(gamma);

    // ---- 1. the writers
    Index f = make_index(s, max_blocks, false), q = make_index(s, max_blocks, true);
    k::qsa_idx_q8_set(false);
    append_all(f, d_raw, n, d_gamma, s, st);
    k::qsa_idx_q8_set(true);
    append_all(q, d_raw, n, d_gamma, s, st);
    k::qsa_idx_q8_set(false);
    ck(cudaStreamSynchronize(st));
    const int64_t n_bid = n / s.idx_block;   // completed blocks
    const size_t QR = (size_t) k::qsa_idx_row_bytes_for(D, true);
    const auto f_pooled = down(f.pooled, (size_t) (max_blocks * D));
    const auto q_rows = down((const uint8_t*) q.pooled, (size_t) max_blocks * QR);
    if (down(f.dead, (size_t) D) != down(q.dead, (size_t) D)) fail("dead differs between the formats");
    if (down(f.tail, (size_t) ((s.idx_block - 1) * D)) != down(q.tail, (size_t) ((s.idx_block - 1) * D)))
        fail("tail differs between the formats");
    if (down(f.block_pos, 1) != down(q.block_pos, 1)) fail("block position differs between the formats");
    std::vector<uint8_t> ref(QR);
    std::vector<float> deq((size_t) (max_blocks * D), 0.f);
    double err2 = 0, mag2 = 0;
    int64_t bad_rows = 0;
    for (int64_t b = 0; b < n_bid; ++b) {
        k::qsa_idx_q8_quantize_row(f_pooled.data() + b * D, (int) D, ref.data());
        if (std::memcmp(ref.data(), q_rows.data() + b * QR, QR) != 0) ++bad_rows;
        for (int64_t d = 0; d < D; ++d) {
            const float v = k::qsa_idx_q8_value(q_rows.data() + b * QR, (int) D, (int) d), x = f_pooled[(size_t) (b * D + d)];
            deq[(size_t) (b * D + d)] = v;
            err2 += (double) (v - x) * (v - x);
            mag2 += (double) x * x;
        }
    }
    if (bad_rows) {
        std::fprintf(stderr, "%lld of %lld int8 rows differ from the host quantization\n", (long long) bad_rows, (long long) n_bid);
        fail("int8 rows");
    }
    const double rel = std::sqrt(err2 / mag2);
    std::printf("writers: %lld rows, relative RMS error of the int8 keys %.3e\n", (long long) n_bid, rel);
    if (!(rel > 0 && rel < 1e-2)) fail("int8 key error out of range");

    // ---- 2. the scorers: int8 rows (format on) against the dequantized rows (format off), bitwise
    const float* d_deq = up(deq);
    const int nq_prompt = 48;
    std::vector<float> qidx((size_t) (nq_prompt * QI));
    for (auto& v : qidx) v = nd(r);
    const float* d_q = up(qidx);
    std::vector<int32_t> steps((size_t) (nq_prompt * k::kStepCount));
    for (int i = 0; i < nq_prompt; ++i)   // ascending positions ending at the last written cell
        k::qsa_step_fill(steps.data() + i * k::kStepCount, n - nq_prompt + i, s);
    const int32_t* d_steps = up(steps);
    float *sc_q = nullptr, *sc_f = nullptr;
    ck(cudaMalloc(&sc_q, (size_t) (nq_prompt * max_blocks) * 4));
    ck(cudaMalloc(&sc_f, (size_t) (nq_prompt * max_blocks) * 4));
    const int64_t active = n / s.idx_block + 1;
    auto compare = [&](const char* name, int nq, auto&& run) {
        ck(cudaMemset(sc_q, 0, (size_t) (nq * max_blocks) * 4));
        ck(cudaMemset(sc_f, 0, (size_t) (nq * max_blocks) * 4));
        k::qsa_idx_q8_set(true);
        const bool ran_q = run(q.pooled, sc_q);
        k::qsa_idx_q8_set(false);
        const bool ran_f = run(d_deq, sc_f);
        ck(cudaDeviceSynchronize());
        if (!ran_q || !ran_f) {
            std::printf("%-22s declined (%s)\n", name, ran_q ? "fp32" : "int8");
            if (ran_q != ran_f) fail("a scorer ran in one format only");
            return;
        }
        const auto a = down(sc_q, (size_t) (nq * max_blocks)), b = down(sc_f, (size_t) (nq * max_blocks));
        for (int i = 0; i < nq; ++i) {
            const int64_t nb = steps[(size_t) (i * k::kStepCount + k::kStepNBid)] + 1;
            if (!same(a, b, (size_t) (i * max_blocks), (size_t) nb)) {
                std::fprintf(stderr, "%s: query %d scores differ\n", name, i);
                fail(name);
                return;
            }
        }
        std::printf("%-22s %d queries: the same score bits\n", name, nq);
    };
    for (int nq : {1, 4, 8})
        compare(nq == 1 ? "decode multi (1)" : nq == 4 ? "decode multi (4)" : "decode multi (8)", nq,
                [&](const float* p, float* out) {
                    k::qsa_block_scores(p, f.dead, d_q, d_steps + (nq_prompt - nq) * k::kStepCount, nq, max_blocks, s, out,
                                        st);
                    return true;
                });
    compare("rows (QSAROWS)", 4, [&](const float* p, float* out) {
        return k::qsa_block_scores_rows(p, f.dead, d_q, d_steps + (nq_prompt - 4) * k::kStepCount, 4, max_blocks, s, out, st);
    });
    compare("slots", 3, [&](const float* p, float* out) {
        const float* pooled[3] = {p, p, p};
        const float* dead[3] = {f.dead, f.dead, f.dead};
        return k::qsa_block_scores_slots(pooled, dead, d_q, d_steps, 3, max_blocks, s, out, st);
    });
    compare("slot groups", 6, [&](const float* p, float* out) {
        k::QsaScoreGroups g;
        g.ng = 2;
        for (int i = 0; i < 2; ++i) { g.pooled[i] = p; g.dead[i] = f.dead; g.first[i] = 3 * i; g.ntok[i] = 3; }
        return k::qsa_block_scores_slot_groups(g, d_q, d_steps, max_blocks, s, out, st);
    });
    compare("prompt warp", nq_prompt, [&](const float* p, float* out) {
        k::qsa_block_scores(p, f.dead, d_q, d_steps, nq_prompt, max_blocks, s, out, st, active);
        return true;
    });
    compare("prompt tensor-core", nq_prompt, [&](const float* p, float* out) {
        return k::qsa_block_scores_tc(p, f.dead, d_q, d_steps, nq_prompt, max_blocks, s, out, st, active);
    });

    // ---- 3. the selection against the fp32 keys (decode multi, 8 queries)
    int32_t *ids_q = nullptr, *ids_f = nullptr;
    ck(cudaMalloc(&ids_q, (size_t) (8 * cap) * 4));
    ck(cudaMalloc(&ids_f, (size_t) (8 * cap) * 4));
    const int32_t* st8 = d_steps + (nq_prompt - 8) * k::kStepCount;
    k::qsa_idx_q8_set(true);
    k::qsa_block_scores(q.pooled, q.dead, d_q, st8, 8, max_blocks, s, sc_q, st);
    k::qsa_block_topk(sc_q, st8, 8, max_blocks, cap, s, ids_q, st);
    k::qsa_idx_q8_set(false);
    k::qsa_block_scores(f.pooled, f.dead, d_q, st8, 8, max_blocks, s, sc_f, st);
    k::qsa_block_topk(sc_f, st8, 8, max_blocks, cap, s, ids_f, st);
    ck(cudaDeviceSynchronize());
    const auto iq = down(ids_q, (size_t) (8 * cap)), iff = down(ids_f, (size_t) (8 * cap));
    double shared = 0, total = 0;
    for (int i = 0; i < 8; ++i) {
        const int64_t w = steps[(size_t) ((nq_prompt - 8 + i) * k::kStepCount + k::kStepWidth)];
        std::vector<int32_t> a(iq.begin() + i * cap, iq.begin() + i * cap + w), b(iff.begin() + i * cap, iff.begin() + i * cap + w);
        std::vector<int32_t> c;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(c));
        shared += (double) c.size();
        total += (double) w;
    }
    std::printf("selection: the int8 keys select %.2f%% of the fp32 keys' cells (8 queries at %lld cells; random keys)\n",
                100.0 * shared / total, (long long) n);
    if (!(shared / total > 0.9)) fail("the int8 selection shares too few cells");

    free_index(f);
    free_index(q);
    std::puts(g_fail ? "FAILED" : "PASS");
    return g_fail ? 1 : 0;
}
