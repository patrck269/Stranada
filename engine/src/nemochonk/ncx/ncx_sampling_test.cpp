#include "ncx_sampling.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "%s\n", what); std::exit(1); }
}

// Pre-change CPU selection and probability pipeline, including its tie handling.
static int legacy(const std::vector<float>& logits, const ncx::SamplingParams& s,
                  std::mt19937_64& rng, std::vector<int>& ids, std::vector<double>& p) {
    ids.resize(logits.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int)i;
    std::partial_sort(ids.begin(), ids.begin() + 512, ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    const int n = s.top_k > 0 ? std::min(s.top_k, 512) : 512;
    p.resize(n);
    const double mx = logits[ids[0]];
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[i] = std::exp((logits[ids[i]] - mx) / s.temp); sum += p[i]; }
    for (double& v : p) v /= sum;
    int keep = n;
    if (s.min_p > 0) for (int i = 0; i < n; ++i) if (p[i] < s.min_p * p[0]) { keep = i; break; }
    if (s.top_p < 1.0f) {
        double c = 0;
        for (int i = 0; i < keep; ++i) { c += p[i]; if (c >= s.top_p) { keep = i + 1; break; } }
    }
    p.resize(keep);
    const double tot = std::accumulate(p.begin(), p.end(), 0.0);
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[i]; if (r <= c) return ids[i]; }
    return ids[0];
}

static void sampling_parity() {
    std::vector<float> row(1024);
    for (int i = 0; i < (int)row.size(); ++i) row[i] = float((17 * i) % 1024) / 59;
    std::vector<int> ids, old_ids;
    std::vector<double> old_p;
    const ncx::SamplingParams cases[] = {{1, 1, 0, 0}, {1, 1, 0, 1024}, {1, 0, 0, 1}, {0.01f, 1, 0, 3},
        {2, 0.9f, 0.01f, 128}, {0.75f, 0.08f, 0.25f, 512}, {0.6f, 1, 1, 0}, {1, 1, 1.01f, 0}};
    for (int fixture = 0; fixture < 3; ++fixture) {
        if (fixture == 1) std::fill(row.begin(), row.end(), 13.f);  // cap and in-prefix ties
        if (fixture == 2) {
            std::fill(row.begin(), row.end(), -std::numeric_limits<float>::max());
            row[667] = std::numeric_limits<float>::max();
        }
        ncx::sample_candidates_cpu(row.data(), (int)row.size(), ids);
        for (const auto& s : cases) {
            ncx::SampleWeights w;
            const int n = s.count((int)row.size());
            ncx::sample_weights([&](int i) { return row[ids[i]]; }, n, s, w);
            for (uint64_t seed : {0ull, 1ull, 42ull, 19383ull, ~0ull}) {
                std::mt19937_64 rng(seed), old_rng(seed);
                const int want = legacy(row, s, old_rng, old_ids, old_p);
                check(std::equal(ids.begin(), ids.begin() + n, old_ids.begin()), "legacy candidate ID order");
                check(w.keep == (int)old_p.size() && std::equal(old_p.begin(), old_p.end(), w.p), "legacy filtered weights");
                check(ncx::sample_draw(ids.data(), w, rng) == want && rng == old_rng, "legacy seeded draw and RNG advance");
            }
        }
    }
}

// Host model of the GPU selector: a stable descending radix sort over the float bit keys
// (CUB's order: +NaN > +inf > ... > +0 > -0 > ... > -inf > -NaN), keeping the first n + 1
// values. `reverse_ties` models the opposite order of equal keys, so the proof below does not
// depend on which of the tied tokens CUB puts first.
static void gpu_reference(const std::vector<float>& row, int n, bool reverse_ties,
                          std::vector<int>& ids, std::vector<float>& vals, float& last) {
    const auto key = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    std::vector<int> order(row.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const uint32_t ka = key(row[a]), kb = key(row[b]);
        return ka != kb ? ka > kb : (reverse_ties && a > b);
    });
    ids.assign(order.begin(), order.begin() + n);
    vals.assign(ncx::sample_cap + 1, 0.f);
    for (int i = 0; i <= n && i < (int)row.size(); ++i) vals[i] = row[order[i]];
    last = row[order.back()];
}

// Whenever the unambiguity check accepts a GPU-ordered prefix, its IDs, filtered weights and
// seeded draws equal the legacy host path; rows with a visible tie or a non-finite head must
// be refused (they take the legacy host path in serve).
static void gpu_selection_parity() {
    const float big = std::numeric_limits<float>::max(), inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN(), tiny = std::numeric_limits<float>::denorm_min();
    const ncx::SamplingParams cases[] = {{1, 1, 0, 0}, {1, 0, 0, 1}, {0.7f, 1, 0, 2}, {1.3f, 0.95f, 0.005f, 64},
        {0.01f, 1, 0, 511}, {1, 1, 0, 512}, {1, 1, 0, 513}, {2, 0.5f, 0.2f, -3}, {1, 1, 1.01f, 0}};
    std::mt19937_64 gen(7);
    int accepted = 0, refused = 0;
    for (int fixture = 0; fixture < 14; ++fixture) {
        // distinct logits in a random token order
        std::vector<float> row(2048);
        std::vector<int> perm(row.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), gen);
        for (size_t i = 0; i < row.size(); ++i) row[i] = (float)(perm[i] - 1500) / 37.f;
        bool must_refuse_all = false;   // a tie or non-finite value at the head of the order
        int tie_rank = -1;              // the sorted ranks tie_rank and tie_rank + 1 are equal
        std::vector<int> sorted(row.size());
        std::iota(sorted.begin(), sorted.end(), 0);
        std::sort(sorted.begin(), sorted.end(), [&](int a, int b) { return row[a] > row[b]; });
        const auto tie_at = [&](int rank) { row[sorted[rank + 1]] = row[sorted[rank]]; tie_rank = rank; };
        switch (fixture) {
            case 0: break;                                                // distinct logits
            case 1: tie_at(0); break;                                     // top-1 tie
            case 2: tie_at(1); break;                                     // tie right at top_k=2's cutoff
            case 3: tie_at(63); break;                                    // tie across top_k=64
            case 4: tie_at(510); break;                                   // tie across top_k=511
            case 5: tie_at(511); break;                                   // tie across the 512 cap
            case 6: tie_at(700); break;                                   // tie far below the cap: never visible
            case 7: std::fill(row.begin(), row.end(), 3.f); must_refuse_all = true; break;  // all equal
            case 8: row[sorted[0]] = big; row[sorted.back()] = -big; break;  // extreme finite logits
            case 9: row[sorted[0]] = inf; must_refuse_all = true; break;     // +inf head
            case 10: row[sorted[5]] = nan; must_refuse_all = true; break;    // +NaN sorts first
            case 11: row[sorted[5]] = -nan; must_refuse_all = true; break;   // -NaN sorts last
            case 12:                                                      // signed zeros compare equal
                row[sorted[0]] = 0.f;
                row[sorted[1]] = -0.f;
                tie_rank = 0;
                for (size_t i = 2; i < sorted.size(); ++i) row[sorted[i]] = -1.f - (float)i;
                break;
            case 13:                                                      // denormal logits
                for (size_t i = 0; i < sorted.size(); ++i) row[sorted[i]] = (float)(sorted.size() - i) * tiny;
                break;
        }
        const bool has_nan = fixture == 10 || fixture == 11;
        std::vector<int> legacy_ids;
        if (!has_nan) ncx::sample_candidates_cpu(row.data(), (int)row.size(), legacy_ids);
        for (const auto& s : cases) {
            const int n = s.count((int)row.size());
            for (bool reverse_ties : {false, true}) {
                std::vector<int> ids;
                std::vector<float> vals;
                float last = 0;
                gpu_reference(row, n, reverse_ties, ids, vals, last);
                const bool ok = ncx::sample_candidates_unambiguous(vals.data(), n, (int)row.size(), last);
                const bool must_refuse = must_refuse_all || (tie_rank >= 0 && tie_rank < n);
                check(ok != must_refuse, "GPU prefix acceptance: tie/non-finite accepted or unique prefix refused");
                if (!ok) { ++refused; continue; }
                ++accepted;
                check(std::equal(ids.begin(), ids.end(), legacy_ids.begin()), "GPU-ordered candidate IDs differ from host");
                ncx::SampleWeights a, b;
                ncx::sample_weights([&](int i) { return row[legacy_ids[i]]; }, n, s, a);
                ncx::sample_weights([&](int i) { return vals[i]; }, n, s, b);
                check(a.keep == b.keep && a.total == b.total && std::equal(a.p, a.p + n, b.p), "GPU-ordered weights differ");
                for (uint64_t seed : {0ull, 3ull, 4104ull, 20261219ull, ~0ull}) {
                    std::mt19937_64 x(seed), y(seed), z(seed);
                    std::vector<int> scratch;
                    std::vector<double> scratch_p;
                    const int want = legacy(row, s, z, scratch, scratch_p);
                    check(ncx::sample_draw(legacy_ids.data(), a, x) == want && ncx::sample_draw(ids.data(), b, y) == want
                          && x == z && y == z, "GPU-ordered seeded draw differs");
                }
            }
        }
    }
    check(accepted > 0 && refused > 0, "fixtures exercise both GPU draws and host fallbacks");
}

static void verify_boundaries() {
    const std::array<int, 5> draft{11, 12, 13, 14, 15};
    const auto run = [&](int count, int reject, int eos, int stop_after) {
        int draws = 0;
        const auto got = ncx::sample_and_match(draft.data(), count, eos, [&](int i) {
            ++draws;
            return i == reject || i == count ? 99 : draft[i];
        }, [&] { return draws == stop_after; });
        const int boundary = std::min(count, reject < 0 ? count : reject);
        if (stop_after >= 0) {
            check(got.cancelled && got.accepted == 0 && got.next == -1 && draws == stop_after, "cancelled window commits no drafts");
        } else if (eos == 13) {
            check(!got.cancelled && got.accepted == 2 && got.next == eos && draws == 3, "EOS is emitted, never fed");
        } else {
            check(!got.cancelled && got.accepted == boundary && got.next == 99 && draws == boundary + 1, "reject/full/no-draft boundary");
        }
    };
    for (int k = 0; k <= (int)draft.size(); ++k) run((int)draft.size(), k, 2, -1);
    run(0, -1, 2, -1);  // only the bonus fits the token/context budget
    run(5, -1, 13, -1);
    for (int draws = 0; draws <= 6; ++draws) run(5, -1, 2, draws);
}

static void matched_probability() {
    const ncx::SamplingParams s{0.9f, 0.9f, 0.015f, 4};
    constexpr int chain[] = {11, 12, 13, 14, 15};
    ncx::SampleWeights weights[6];
    int ids[6][4];
    for (int i = 0; i < 6; ++i) {
        const float logits[] = {3.f, 2.8f, 1.4f + i / 10.f, -2.f};
        ncx::sample_weights([&](int j) { return logits[j]; }, 4, s, weights[i]);
        for (int j = 0; j < 4; ++j) ids[i][j] = 11 + i + 100 * j;
    }
    unsigned seen = 0;
    for (uint64_t seed = 0; seed < 2048; ++seed) {
        std::mt19937_64 serial(seed), spec(seed);
        const auto match = ncx::sample_and_match(chain, 5, 2,
            [&](int i) { return ncx::sample_draw(ids[i], weights[i], spec); }, [] { return false; });
        for (int i = 0; i <= match.accepted; ++i) {
            const int want = i < match.accepted ? chain[i] : match.next;
            check(ncx::sample_draw(ids[i], weights[i], serial) == want, "speculative draw differs from serial filtered target");
        }
        check(serial == spec, "speculation consumed RNG beyond the committed output");
        seen |= 1u << match.accepted;
    }
    check(seen == 0x3f, "seed fixture did not exercise all acceptance lengths");
}

int main() {
    sampling_parity();
    gpu_selection_parity();
    verify_boundaries();
    matched_probability();
    std::puts("ncx CPU sampler and sampled verification: PASS");
}
