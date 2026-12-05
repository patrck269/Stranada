// include/strata/core/device_pcie_plan.hpp - STRATA_VERIFY_DEVICE_PCIE: a verify window's whole expert plan (the VRAM
// hits, the PCIe share of the misses and STRATA_ADAPT_FETCH's slot admissions) built on the device, and its host replay.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Without it, every layer of a partial-residency verify window waits twice for the host pool: once for the plan of its
// VRAM hits (flag A) and once for the PCIe share (flag B), and the share's copy into staging starts only after the VRAM
// hits.  With it, one kernel after the router plans the layer with the pool's own rule (`expert_pool_dispatch_multi`):
//   - distinct experts in routing order; resident ones are VRAM groups (their entries ascending);
//   - STRATA_ROUTE_TAIL_SKIP's skip of a miss every row routes at rank >= R;
//   - m = (misses * pcie_num) >> 8 of the misses go over PCIe (STRATA_PCIE_MIN1: at least one of >= 2), either the LAST m
//     in routing order or, with STRATA_ADAPT_FETCH, the m most-routed pinned misses (a stable sort on the usage counts);
//   - STRATA_ADAPT_FETCH's admission: the fetched experts routed >= fetch_min (not in flight), most-routed first, each
//     against the next least-routed resident expert the window does not route (not pinned against eviction), copied into
//     that expert's slot when routed >= fetch_margin more.
// The kernel writes the plan in the pool's layout (counts | start | dst | tok | pad | ptr | ptr2 | start2 | pad | dst2),
// adds the window's counts to the usage row and applies the admissions to the residency row itself, and publishes to
// mapped host memory what the pool needs: each entry's tier, the admissions, the counters.  The pool then only
// computes its CPU rows and mirrors the admissions into its own table.
//
// `build_device_pcie_plan` below is the host replay of that contract, transcribed from `expert_pool_dispatch_multi`
// (src/core/expert_source.cpp, the `d.plan` branch); the GPU kernel (`kernels::device_pcie_plan`) must match it word for
// word (device_pcie_plan_parity), and STRATA_VERIFY_DEVICE_PCIE_CHECK=1 replays it in the engine on every layer.
// One difference to the pool by construction: an expert counts as pinned when it has a device alias (the pool's
// `pinned()` without an alias would hand the copy kernel a null source; pcie_mode 2 never runs such a pack).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

inline bool device_pcie_env_on(const char* env) { return env != nullptr && std::atoi(env) != 0; }

namespace dpcie {
constexpr int kHdr = 8;         ///< ext words: [0] ring, [1] PCIe groups, [2] admissions, [3] tail-skipped experts,
                                ///< [4] fetch_on (the admission rule ran), [5] misses, [6], [7] 0
constexpr int kMaxAdm = 64;     ///< admissions a layer-group publishes at most (fetches <= 64 as in the pool)
constexpr int kMaxExpert = 512; ///< the kernel's shared tables
constexpr int kMaxEntries = 256;
/// ext words one token group takes (16-word aligned): header, one tier per entry, (expert, victim, slot) per admission
inline int64_t ext_words(int64_t capx) { return (kHdr + capx + 3 * kMaxAdm + 15) & ~15ll; }
inline const int32_t* ext_kind(const int32_t* ext) { return ext + kHdr; }
inline const int32_t* ext_adm(const int32_t* ext, int64_t capx) { return ext + kHdr + capx; }
}  // namespace dpcie

/// One layer-group's inputs.  Row pointers are this layer's (n_expert entries each).
struct DevicePcieArgs {
    const int32_t* ids = nullptr;              ///< n routed experts (n_tok * k, row-major)
    int n = 0, k = 0, n_expert = 0;
    int32_t* res = nullptr;                    ///< residency row: slot or -1; the admissions write it
    float* use = nullptr;                      ///< usage row (null: the adaptive tier is off); the window's counts are added
    const unsigned long long* alias = nullptr; ///< device alias of each pinned host blob (0: not pinned / no PCIe)
    const uint8_t* in_flight = nullptr;        ///< the adaptive tier's swaps in flight (null: none)
    const uint8_t* fetch_pin = nullptr;        ///< experts pinned against eviction (null: none)
    uintptr_t cache_base = 0;
    const unsigned long long* slot_off = nullptr;   ///< per-slot offsets (null: slot * blob)
    long long blob = 0;
    int pcie_num = 0;           ///< the share, of 256
    int pcie_layer = 0;         ///< ExpertSource::pcie_layer(l)
    int tail_rank = 0;          ///< STRATA_ROUTE_TAIL_SKIP (0: off)
    int min1 = 0;               ///< STRATA_PCIE_MIN1
    int admit = 0;              ///< STRATA_ADAPT_FETCH (ExpertDispatch::fetch_can's static half)
    float fetch_min = 1.0f, fetch_margin = 0.5f;
    int staging_cap = 0;        ///< the group's staging slots
    long long capx = 0;         ///< the plan's entry capacity (max_t * k)
    long long dst2_off = 0;     ///< the plan's dst2 word offset
};

inline uint64_t dpcie_slot_addr(const DevicePcieArgs& a, int32_t slot) {
    return (uint64_t) a.cache_base + (a.slot_off != nullptr ? a.slot_off[slot] : (uint64_t) slot * (uint64_t) a.blob);
}

/// Host replay of `kernels::device_pcie_plan`.  `plan`: the pool's layout for `capx` entries plus dst2 at `dst2_off`;
/// `ext`: dpcie::ext_words(capx) words.  Returns false when the inputs exceed the kernel's tables.
inline bool build_device_pcie_plan(const DevicePcieArgs& a, int32_t* plan, int32_t* ext, uint32_t ring) {
    const int n = a.n, k = a.k;
    if (n < 1 || n > dpcie::kMaxEntries || n > a.capx || k < 1 || a.n_expert > dpcie::kMaxExpert) return false;
    const long long capx = a.capx;
    int32_t* counts = plan;
    int32_t* start = plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(plan + ptr_off);
    unsigned long long* ptr2 = ptr + capx;
    int32_t* start2 = plan + ptr_off + 4 * capx;
    unsigned long long* dst2 = reinterpret_cast<unsigned long long*>(plan + a.dst2_off);
    const int32_t* ids = a.ids;
    auto valid = [&](int32_t e) { return e >= 0 && e < a.n_expert; };

    if (a.use != nullptr)
        for (int i = 0; i < n; ++i)
            if (valid(ids[i])) a.use[ids[i]] += 1.0f;
    int distinct[dpcie::kMaxEntries], first_of[dpcie::kMaxEntries];
    int nd = 0, nmiss = 0;
    for (int i = 0; i < n; ++i) {
        first_of[i] = i;
        for (int j = 0; j < i; ++j)
            if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
        if (first_of[i] == i) {
            distinct[nd++] = i;
            if (valid(ids[i]) && a.res[ids[i]] < 0) ++nmiss;
        }
    }
    bool skip_d[dpcie::kMaxEntries];
    for (int q = 0; q < nd; ++q) skip_d[q] = false;
    int ntail = 0;
    if (a.tail_rank > 0) {
        int minr[dpcie::kMaxEntries];
        for (int q = 0; q < nd; ++q) minr[q] = 99;
        for (int i = 0; i < n; ++i) {
            int q = 0;
            while (q < nd && distinct[q] != first_of[i]) ++q;
            if (q < nd) minr[q] = std::min(minr[q], i % k);
        }
        for (int q = 0; q < nd; ++q) {
            const int32_t e = ids[distinct[q]];
            if (!valid(e) || minr[q] < a.tail_rank || a.res[e] >= 0) continue;
            skip_d[q] = true;
            --nmiss;
            ++ntail;
        }
    }
    const bool pcie_ok = a.pcie_num > 0 && a.pcie_layer != 0;
    int m = pcie_ok ? (nmiss * a.pcie_num) >> 8 : 0;
    if (a.min1 && pcie_ok && m < 1 && nmiss >= 2) m = 1;
    const bool fetch_on = m > 0 && a.admit != 0 && a.use != nullptr;
    const float* use = a.use;
    bool pick[dpcie::kMaxEntries];
    if (fetch_on) {
        int mq[dpcie::kMaxEntries], nm = 0;
        for (int q = 0; q < nd; ++q) {
            pick[q] = false;
            const int32_t e = ids[distinct[q]];
            if (!skip_d[q] && valid(e) && a.res[e] < 0 && a.alias[e] != 0) mq[nm++] = q;
        }
        std::stable_sort(mq, mq + nm, [&](int x, int y) { return use[ids[distinct[x]]] > use[ids[distinct[y]]]; });
        for (int j = 0; j < m && j < nm; ++j) pick[mq[j]] = true;
    }
    int32_t* kind = ext + dpcie::kHdr;
    int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
    int pcie_i0[64];
    for (int q = 0; q < nd; ++q) {
        const int i0 = distinct[q];
        const int32_t e = ids[i0];
        int kd = -1;
        if (skip_d[q]) {
            for (int i = i0; i < n; ++i)
                if (first_of[i] == i0) kind[i] = -2;
            continue;
        }
        unsigned long long p = 0;
        if (valid(e)) {
            const int32_t slot = a.res[e];
            if (slot >= 0) {
                kd = 0;
                p = dpcie_slot_addr(a, slot);
            } else {
                if ((fetch_on ? pick[q] : miss_rank >= nmiss - m) && fetches < a.staging_cap && fetches < 64 &&
                    a.alias[e] != 0) {
                    kd = 1;
                    pcie_i0[fetches++] = i0;
                }
                ++miss_rank;
            }
        }
        for (int i = i0; i < n; ++i)
            if (first_of[i] == i0) kind[i] = kd;
        if (kd != 0) continue;
        ptr[groups] = p;
        start[groups] = entries;
        for (int i = i0; i < n; ++i)
            if (first_of[i] == i0) {
                dst[entries] = i;
                tok[entries] = i / k;
                ++entries;
            }
        ++groups;
    }
    start[groups] = entries;
    for (int q = 0; q < fetches; ++q) {
        const int i0 = pcie_i0[q];
        ptr2[q] = a.alias[ids[i0]];
        start2[q] = entries;
        for (int i = i0; i < n; ++i)
            if (first_of[i] == i0) {
                dst[entries] = i;
                tok[entries] = i / k;
                ++entries;
            }
        dst2[q] = 0;
    }
    start2[fetches] = entries;
    int32_t* adm = ext + dpcie::kHdr + capx;
    int nadm = 0;
    if (fetch_on && fetches > 0) {
        bool mark[dpcie::kMaxExpert] = {};
        for (int i = 0; i < n; ++i)
            if (valid(ids[i])) mark[ids[i]] = true;
        int cq[64], nc = 0;
        for (int q = 0; q < fetches; ++q) {
            const int32_t e = ids[pcie_i0[q]];
            if (use[e] >= a.fetch_min && (a.in_flight == nullptr || a.in_flight[e] == 0)) cq[nc++] = q;
        }
        std::stable_sort(cq, cq + nc, [&](int x, int y) { return use[ids[pcie_i0[x]]] > use[ids[pcie_i0[y]]]; });
        int32_t vic[64];
        int nv = 0;
        for (int32_t e = 0; e < a.n_expert && nc > 0; ++e) {
            if (a.res[e] < 0 || mark[e] || (a.fetch_pin != nullptr && a.fetch_pin[e] != 0)) continue;
            if (nv < nc) vic[nv++] = e;
            else if (use[e] < use[vic[nv - 1]]) vic[nv - 1] = e;
            else continue;
            for (int j = nv - 1; j > 0 && use[vic[j]] < use[vic[j - 1]]; --j) std::swap(vic[j], vic[j - 1]);
        }
        for (int j = 0; j < nc && j < nv; ++j) {
            const int q = cq[j];
            const int32_t e = ids[pcie_i0[q]], v = vic[j];
            if (use[e] < use[v] + a.fetch_margin) break;
            const int32_t slot = a.res[v];
            dst2[q] = dpcie_slot_addr(a, slot);
            a.res[v] = -1;
            a.res[e] = slot;
            adm[3 * nadm] = e;
            adm[3 * nadm + 1] = v;
            adm[3 * nadm + 2] = slot;
            ++nadm;
        }
    }
    counts[0] = groups;
    counts[1] = entries;
    counts[2] = fetches;
    ext[1] = fetches;
    ext[2] = nadm;
    ext[3] = ntail;
    ext[4] = fetch_on ? 1 : 0;
    ext[5] = nmiss;
    ext[6] = 0;
    ext[7] = 0;
    ext[0] = (int32_t) ring;
    return true;
}

}  // namespace strata::core
