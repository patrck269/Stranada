// src/kernels/device_pcie_plan_parity.cpp - STRATA_VERIFY_DEVICE_PCIE's plan kernel (kernels::device_pcie_plan) against
// its host replay (strata::core::build_device_pcie_plan, transcribed from expert_pool_dispatch_multi's rule), word for word:
// the plan in the pool's layout (counts, start, dst, tok, ptr, ptr2, start2, dst2), the pool's view (each entry's tier,
// the admissions, the counters), and the usage and residency rows the kernel updates.
//
// Swept: 1..capx entries drawn from pools of 3..n_expert experts (ties and repeats), 0-100% residency, tail skip on/off,
// STRATA_PCIE_MIN1, shares 0..256 (read through the live word or the argument), STRATA_ADAPT_FETCH's admission on/off
// with usage ties, swaps in flight and pinned slots, unpinned blobs, a layer without a PCIe share, staging caps, slot
// offsets, 256 and 512 experts.  GPU, synthetic, no model.
#include "strata/core/device_pcie_plan.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace dp = strata::core::dpcie;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("device_pcie_plan_parity: no GPU, skipped\n");
        return 77;
    }
    const int K = 10;
    const long long capx = std::min<long long>((long long) k::kVerifyMaxT * K, dp::kMaxEntries);
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const long long dst2_off = (ptr_off + 4 * capx + (capx + 1) + 1 + 1) & ~1ll;
    const size_t plan_words = (size_t) (dst2_off + 2 * 64 + 16);
    const size_t ext_words = (size_t) dp::ext_words(capx);
    const long long blob = 4096;
    const uintptr_t cache_base = 0x50000000u;   // never dereferenced
    std::mt19937 rng(20261205u);

    int32_t *d_ids, *d_res, *d_plan, *d_ext, *d_live;
    float* d_use;
    unsigned long long *d_alias, *d_off;
    uint8_t *d_infl, *d_pin;
    ck(cudaMalloc(&d_ids, 256 * 4), "ids");
    ck(cudaMalloc(&d_res, dp::kMaxExpert * 4), "res");
    ck(cudaMalloc(&d_use, dp::kMaxExpert * 4), "use");
    ck(cudaMalloc(&d_alias, dp::kMaxExpert * 8), "alias");
    ck(cudaMalloc(&d_infl, dp::kMaxExpert), "infl");
    ck(cudaMalloc(&d_pin, dp::kMaxExpert), "pin");
    ck(cudaMalloc(&d_off, 2048 * 8), "off");
    ck(cudaMalloc(&d_plan, plan_words * 4), "plan");
    ck(cudaMalloc(&d_ext, ext_words * 4), "ext");
    ck(cudaMalloc(&d_live, 4), "live");
    std::vector<unsigned long long> off(2048);
    for (size_t s = 0; s < off.size(); ++s) off[s] = (unsigned long long) s * 8192u + (s % 5u) * 64u;
    ck(cudaMemcpy(d_off, off.data(), off.size() * 8, cudaMemcpyHostToDevice), "off");

    int cases = 0, bad = 0, admitted = 0, fetched = 0, skipped = 0;
    for (int NE : {256, 512}) {
        for (int it = 0; it < 1500; ++it) {
            const int ns[] = {1, 2, 10, 23, 30, 37, 50, 80, (int) capx};
            const int n = std::min<int>(ns[rng() % 9], (int) capx);
            const int pool = 3 + (int) (rng() % (unsigned) (NE - 3));
            const int pct = (int) (rng() % 101);
            std::vector<int32_t> ids(n), res(NE, -1);
            std::vector<float> use(NE);
            std::vector<unsigned long long> alias(NE, 0ull);
            std::vector<uint8_t> infl(NE, 0), pin(NE, 0);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % (unsigned) pool);
            int slot = 0;
            for (int e = 0; e < NE; ++e) {
                if ((int) (rng() % 100) < pct) res[e] = (slot += 1 + (int) (rng() % 3));
                const int u = (int) (rng() % 8);
                use[e] = (rng() % 4 == 0) ? (float) u * 0.875f + 0.03125f : (float) u;   // integer ties and decayed values
                alias[e] = (rng() % 10 < 8) ? 0x7000000000ull + (unsigned long long) e * 1769488ull : 0ull;
                infl[e] = rng() % 12 == 0;
                pin[e] = rng() % 10 == 0;
            }
            strata::core::DevicePcieArgs a;
            a.n = n;
            a.k = K;
            a.n_expert = NE;
            a.cache_base = cache_base;
            const bool use_off = rng() & 1;
            a.blob = blob;
            a.pcie_layer = rng() % 8 != 0;
            a.tail_rank = rng() % 3 == 0 ? 7 : 0;
            static const int kShares[5] = {0, 64, 141, 179, 256};
            a.pcie_num = kShares[rng() % 5];
            a.min1 = rng() % 4 == 0;
            a.admit = rng() % 4 != 0;
            a.fetch_min = 1.0f;
            a.fetch_margin = rng() % 2 ? 0.5f : 0.0f;
            a.staging_cap = rng() % 2 ? 16 : 8;
            a.capx = capx;
            a.dst2_off = dst2_off;
            const bool with_use = rng() % 8 != 0;
            const bool with_infl = rng() & 1, with_pin = rng() & 1;
            const bool live = rng() & 1;

            // host replay
            std::vector<int32_t> h_res = res, h_plan(plan_words, 0), h_ext(ext_words, 0);
            std::vector<float> h_use = use;
            strata::core::DevicePcieArgs ha = a;
            ha.ids = ids.data();
            ha.res = h_res.data();
            ha.use = with_use ? h_use.data() : nullptr;
            ha.alias = alias.data();
            ha.in_flight = with_infl ? infl.data() : nullptr;
            ha.fetch_pin = with_pin ? pin.data() : nullptr;
            ha.slot_off = use_off ? off.data() : nullptr;
            if (!strata::core::build_device_pcie_plan(ha, h_plan.data(), h_ext.data(), 77u)) {
                std::printf("    *** host replay refused n=%d NE=%d ***\n", n, NE);
                ++bad;
                continue;
            }

            // device
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
            ck(cudaMemcpy(d_use, use.data(), NE * 4, cudaMemcpyHostToDevice), "use");
            ck(cudaMemcpy(d_alias, alias.data(), NE * 8, cudaMemcpyHostToDevice), "alias");
            ck(cudaMemcpy(d_infl, infl.data(), NE, cudaMemcpyHostToDevice), "infl");
            ck(cudaMemcpy(d_pin, pin.data(), NE, cudaMemcpyHostToDevice), "pin");
            ck(cudaMemset(d_plan, 0, plan_words * 4), "plan0");
            ck(cudaMemset(d_ext, 0xAB, ext_words * 4), "ext0");
            const int32_t live_num = a.pcie_num;
            ck(cudaMemcpy(d_live, &live_num, 4, cudaMemcpyHostToDevice), "live");
            strata::core::DevicePcieArgs da = a;
            if (live) da.pcie_num = 999;   // must be ignored: the live word rules
            da.ids = d_ids;
            da.res = d_res;
            da.use = with_use ? d_use : nullptr;
            da.alias = d_alias;
            da.in_flight = with_infl ? d_infl : nullptr;
            da.fetch_pin = with_pin ? d_pin : nullptr;
            da.slot_off = use_off ? d_off : nullptr;
            k::device_pcie_plan(da, live ? d_live : nullptr, d_plan, d_ext, 77u, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<int32_t> g_plan(plan_words), g_ext(ext_words), g_res(NE);
            std::vector<float> g_use(NE);
            ck(cudaMemcpy(g_plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "gplan");
            ck(cudaMemcpy(g_ext.data(), d_ext, ext_words * 4, cudaMemcpyDeviceToHost), "gext");
            ck(cudaMemcpy(g_res.data(), d_res, NE * 4, cudaMemcpyDeviceToHost), "gres");
            ck(cudaMemcpy(g_use.data(), d_use, NE * 4, cudaMemcpyDeviceToHost), "guse");

            const int groups = h_plan[0], entries = h_plan[1], fetches = h_plan[2], nadm = h_ext[2];
            auto same = [&](long long w0, long long words) {
                return std::memcmp(g_plan.data() + w0, h_plan.data() + w0, (size_t) words * 4) == 0;
            };
            const long long st = 4, ds = 4 + capx + 1, tk = ds + capx, p2 = ptr_off + 2 * capx, s2 = ptr_off + 4 * capx;
            bool ok = same(0, 3) && same(st, groups + 1) && same(ds, entries) && same(tk, entries) &&
                      same(ptr_off, 2 * groups) && same(p2, 2 * fetches) && same(s2, fetches + 1) &&
                      same(dst2_off, 2 * fetches);
            ok = ok && std::memcmp(g_ext.data(), h_ext.data(), (size_t) (dp::kHdr + n) * 4) == 0 &&
                 std::memcmp(g_ext.data() + dp::kHdr + capx, h_ext.data() + dp::kHdr + capx, (size_t) (3 * nadm) * 4) == 0;
            ok = ok && g_res == h_res && (!with_use || std::memcmp(g_use.data(), h_use.data(), (size_t) NE * 4) == 0);
            ++cases;
            fetched += fetches;
            admitted += nadm;
            skipped += h_ext[3];
            if (!ok) {
                if (++bad <= 10)
                    std::printf("    *** NE=%d n=%d pool=%d pct=%d pcie_num=%d live=%d tail=%d min1=%d admit=%d use=%d: "
                                "host groups %d entries %d share %d adm %d, device %d %d %d %d ***\n",
                                NE, n, pool, pct, a.pcie_num, (int) live, a.tail_rank, a.min1, a.admit, (int) with_use, groups,
                                entries, fetches, nadm, g_plan[0], g_plan[1], g_plan[2], g_ext[2]);
            }
        }
    }
    std::printf("device_pcie_plan_parity: %d cases, %d differ (%d PCIe groups, %d admissions, %d tail skips covered)\n", cases, bad,
                fetched, admitted, skipped);
    if (admitted == 0 || fetched == 0) {
        std::printf("    *** the sweep never fetched or admitted: it tests nothing ***\n");
        ++bad;
    }
    return bad == 0 ? 0 : 1;
}
