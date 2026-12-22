#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace ncx {

constexpr int sample_cap = 512;

struct SamplingParams {
    float temp, top_p, min_p;
    int top_k;

    int count(int vocab) const {
        return std::min(vocab, top_k > 0 ? std::min(top_k, sample_cap) : sample_cap);
    }
};

// Keep the historical comparator and partial-sort width even when top_k < sample_cap.
// The library's ordering of equal values (including a tie across the cap) is not token-id order.
inline void sample_candidates_cpu(const float* row, int vocab, std::vector<int>& ids) {
    ids.resize(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + std::min(vocab, sample_cap), ids.end(),
                      [&](int a, int b) { return row[a] > row[b]; });
}

// An equal pair within or at the edge of the requested prefix may have different IDs or
// order on the GPU. Fall back to the historical selection for that row, before drawing.
inline bool sample_candidates_unambiguous(const float* sorted, int n, int vocab, float last) {
    if (!std::isfinite(sorted[0]) || std::isnan(last)) return false;
    for (int i = 1; i < std::min(n + 1, vocab); ++i)
        if (!(sorted[i - 1] > sorted[i])) return false;
    return true;
}

struct SampleWeights {
    double p[sample_cap];
    int keep;
    double total;
};

template<class Logit>
inline void sample_weights(Logit value, int n, const SamplingParams& s, SampleWeights& w) {
    const double mx = value(0);
    double sum = 0;
    for (int i = 0; i < n; ++i) { w.p[i] = std::exp((value(i) - mx) / s.temp); sum += w.p[i]; }
    for (int i = 0; i < n; ++i) w.p[i] /= sum;
    w.keep = n;
    if (s.min_p > 0) {
        for (int i = 0; i < n; ++i) if (w.p[i] < s.min_p * w.p[0]) { w.keep = i; break; }
    }
    if (s.top_p < 1.0f) {
        double c = 0;
        for (int i = 0; i < w.keep; ++i) { c += w.p[i]; if (c >= s.top_p) { w.keep = i + 1; break; } }
    }
    w.total = 0;
    for (int i = 0; i < w.keep; ++i) w.total += w.p[i];
}

inline int sample_draw(const int* ids, const SampleWeights& w, std::mt19937_64& rng) {
    const double r = std::uniform_real_distribution<double>(0.0, w.total)(rng);
    double c = 0;
    for (int i = 0; i < w.keep; ++i) { c += w.p[i]; if (r <= c) return ids[i]; }
    return ids[0];
}

// A deterministic draft is only a guess: sample each target row as usual, stopping
// at the first mismatch (or EOS). The last returned token has not been fed back.
// Cancellation abandons the whole unpublished window, leaving only the already
// emitted input token committed. No caller may publish an accepted prefix early.
struct SampleMatch { int accepted; int next; bool cancelled; };

template<class Pick, class Cancel>
inline SampleMatch sample_and_match(const int* draft, int count, int eos, Pick pick, Cancel cancel) {
    for (int row = 0; ; ++row) {
        if (cancel()) return {0, -1, true};
        const int tok = pick(row);
        if (cancel()) return {0, -1, true};
        if (row == count || tok != draft[row] || tok == eos) return {row, tok, false};
    }
}

}  // namespace ncx
