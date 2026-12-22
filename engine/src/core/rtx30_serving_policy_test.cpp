// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/rtx30_serving_policy_test.cpp - Unit tests for RTX 30 serving policies (PR 12, PR 13, PR 14):
//   - Decode-first admission, oldest-ready fairness, canonical graph order, gap-budget spec throttle
//   - Lazy slot state allocation with bounded free list & bounded DFlash2 pinned tap pool (C64)
//   - Shared KV prefix CoW divergence at offsets 0, 1, 2, 3 (mod 4), partial-page rejection, stale epoch,
//     namespace isolation, explicit VRAM+RAM+KV admission, and 0-leak drain recovery.
#include "strata/core/rtx30_serving_policy.hpp"
#include "strata/core/shared_kv_plan.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("rtx30_serving_policy_test\n");

    // 1. PR 14: Decode-first admission reserves 1 row per active writer BEFORE any speculative drafts.
    {
        // 6 active writers on W8 window, each wanting +1 MTP draft: stock MTP would only fit 4 writers (8/2).
        // Decode-first MUST admit all 6 writers first (6 rows) and distribute only 2 spare rows to drafts!
        std::vector<WriterSlotDemand> slots;
        for (int i = 0; i < 6; ++i) slots.push_back({i, true, 100.0, 1});
        const auto plan = plan_rtx30_writer_window(slots, /*win_cap=*/8, /*now_ms=*/108.0, 35.0, false);
        check(plan.picks.size() == 6 && plan.total_rows == 8 && !plan.spec_throttled,
              "PR14: 6 writers on W8 admits all 6 writers first + 2 spare draft rows");
        check(plan.picks[0].extra_rows == 1 && plan.picks[1].extra_rows == 1 && plan.picks[2].extra_rows == 0,
              "PR14: spare rows distributed fairly without starving any writer");
    }

    // 2. PR 14: Oldest-ready fairness when active writers > win_cap (C16 on W8).
    {
        std::vector<WriterSlotDemand> slots;
        for (int i = 0; i < 16; ++i) {
            // Slots 12..15 have been waiting longest (oldest last_commit_ms = 50.0 vs 95.0)
            const double ts = (i >= 12) ? 50.0 : (i < 4 ? 70.0 : 95.0);
            slots.push_back({i, true, ts, 3});
        }
        const auto plan = plan_rtx30_writer_window(slots, /*win_cap=*/8, /*now_ms=*/100.0, 35.0, false);
        check(plan.picks.size() == 8 && plan.total_rows == 8,
              "PR14: C16 on W8 admits exactly 8 oldest-ready writers with 0 spare rows");
        // Chosen set must be {0,1,2,3,12,13,14,15} in canonical ascending slot order!
        std::vector<int> got;
        for (const auto& pk : plan.picks) got.push_back(pk.slot);
        check(got == std::vector<int>({0, 1, 2, 3, 12, 13, 14, 15}),
              "PR14: oldest-ready writers selected and sorted canonically for graph reuse");
    }

    // 3. PR 14: Gap-budget speculative throttle under concurrent reader OR oldest wait >= 0.65 * 35 ms.
    {
        std::vector<WriterSlotDemand> slots = {
            {0, true, 100.0, 4},
            {1, true, 100.0, 4},
            {2, true, 100.0, 4},
        };
        const auto p_free = plan_rtx30_writer_window(slots, 16, 110.0, 35.0, /*reader=*/false);
        check(!p_free.spec_throttled && p_free.total_rows == 15,
              "PR14: 3 writers idle reader within budget get full 15 rows (3x5)");
        const auto p_reader = plan_rtx30_writer_window(slots, 16, 110.0, 35.0, /*reader=*/true);
        check(p_reader.spec_throttled && p_reader.total_rows == 3,
              "PR14: concurrent 32K reader throttles speculative expansion to 3 committed rows");
        const auto p_late = plan_rtx30_writer_window(slots, 16, 124.0, 35.0, /*reader=*/false);
        check(p_late.spec_throttled && p_late.total_rows == 3,
              "PR14: oldest writer wait 24ms (>= 22.75ms) throttles speculative expansion");
    }

    // 4. PR 14: Green Context default SM partition for sm_86 cards.
    {
        check(rtx30_default_green_prefill_sms(82, 24ULL << 30) == 24,
              "PR14: RTX 3090 (82 SMs, 24 GiB) defaults to 24 prefill SMs");
        check(rtx30_default_green_prefill_sms(84, 24ULL << 30) == 24,
              "PR14: RTX 3090 Ti (84 SMs, 24 GiB) defaults to 24 prefill SMs");
        check(rtx30_default_green_prefill_sms(48, 16ULL << 30) == 16,
              "PR14: RTX A4000 (48 SMs, 16 GiB) defaults to 16 prefill SMs");
        check(rtx30_default_green_prefill_sms(28, 12ULL << 30) == 0,
              "PR14: RTX 3060 (28 SMs) stays unpartitioned by default");
    }

    // 5. PR 12: Lazy slot state with bounded free list & bounded DFlash2 pinned tap pool (C64).
    {
        SlotMemoryAccounting acc;
        acc.per_slot_device_bytes = 65863680ULL;      // 62.8125 MiB FP32 GDN+conv
        acc.per_slot_pinned_tap_bytes = 80ULL << 20;  // 80 MiB DFlash2 dpend_
        acc.max_logical_slots = 64;
        acc.max_free_list = 4;
        acc.max_pinned_tap_buffers = 4;

        check(acc.allocated_device_bytes() == 0 && acc.pinned_host_bytes() == 0 && acc.unallocated_slots() == 64,
              "PR12: C64 startup with lazy slots allocates 0 device bytes and 0 pinned bytes");

        // Burst to 10 active slots, then drain back to 0: free list caps at 4, excess 6 freed!
        int mallocs = 0, frees = 0;
        for (int i = 0; i < 10; ++i) {
            bool reused = false;
            check(lazy_slot_acquire(acc, reused) && !reused, "PR12: cold acquire allocates fresh slot");
            if (!reused) ++mallocs;
        }
        check(acc.active_slots == 10 && acc.committed_device_bytes() == 10 * acc.per_slot_device_bytes,
              "PR12: 10 active slots commit exact 10x state bytes");
        for (int i = 0; i < 10; ++i) {
            bool do_free = false;
            lazy_slot_release(acc, do_free);
            if (do_free) ++frees;
        }
        check(mallocs == 10 && frees == 6 && acc.free_list_slots == 4 && acc.active_slots == 0 &&
              acc.allocated_device_bytes() == 4 * acc.per_slot_device_bytes,
              "PR12: drain frees 6 excess slots and bounds free list to 4 (251 MiB vs 3.93 GiB)");

        // Bounded pinned tap pool caps at 4 x 80 MiB = 320 MiB (vs 5.12 GiB at C64)
        bool r = false;
        for (int i = 0; i < 4; ++i) check(pinned_tap_acquire(acc, r) && !r, "PR12: pinned tap acquire <= 4");
        check(!pinned_tap_acquire(acc, r) && acc.pinned_host_bytes() == (320ULL << 20),
              "PR12: 5th concurrent pinned tap refused at 320 MiB cap");
        bool f = false;
        pinned_tap_release(acc, f);
        check(!f && acc.pinned_tap_pooled == 1 && pinned_tap_acquire(acc, r) && r,
              "PR12: released pinned tap buffer reused without re-pinning");
    }

    // 6. PR 13: Shared KV CoW divergence at EVERY offset mod 4 (0, 1, 2, 3), partial-page rejection, & 0-leak drain.
    {
        for (int rem = 0; rem < 4; ++rem) {
            SharedKvPageCore pool;
            pool.init(64, 4);
            std::vector<int32_t> parent(64, -1), child(64, -1);
            int64_t actP = 0, actC = 0, shared = 0;
            std::string err;
            const int64_t prefix_len = 16 + rem;  // 16, 17, 18, 19
            check(pool.prepare_write(parent.data(), 64, actP, 0, prefix_len, err).ok,
                  "PR13: parent writes prefix at offset mod 4");
            check(pool.share_prefix(parent.data(), 64, child.data(), 64, actC, prefix_len, shared, err),
                  "PR13: child shares parent prefix zero-copy");
            const int64_t used_shared = pool.used_pages;
            // Child diverges by writing 1 token at pos = prefix_len
            auto res = pool.prepare_write(child.data(), 64, actC, prefix_len, 1, err);
            const size_t expect_cow = (rem == 0) ? 0u : 1u;
            check(res.ok && res.cow_copies.size() == expect_cow && pool.used_pages == used_shared + 1,
                  "PR13: divergence mod 4 triggers exact CoW copy count (0 for rem=0, 1 for rem=1..3)");
            // Parent stays intact; full drain releases 100% of physical pages!
            pool.release_from(parent.data(), actP, 0);
            pool.release_from(child.data(), actC, 0);
            check(pool.used_pages == 0 && pool.free_pages() == 64,
                  "PR13: full drain returns 100% of pages to baseline (0 leaks)");
        }
    }

    // 7. PR 13: Prefix namespace isolation, exact token & recurrent boundary verification, partial-page rejection.
    {
        PrefixNamespaceKey k1{111, 0, 222, 333, 444, 1, 0, 1};
        PrefixNamespaceKey k2 = k1;
        std::vector<int32_t> t1 = {10, 20, 30, 40, 50, 60, 70, 80};
        std::vector<int32_t> t2 = {10, 20, 30, 40, 50, 60, 70, 99};
        check(prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 4, 4, true),
              "PR13: exact aligned prefix + matching namespace + matching recurrent boundary allowed");
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 5, 5, 4, true),
              "PR13: partial-page share into middle of page rejected when page-aligned required");
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 3, 4, false),
              "PR13: mismatched recurrent GDN state boundary rejected");
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 8, 8, 4, true),
              "PR13: token mismatch at last position rejected");
        k2.auth_namespace_hash = 999;
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 4, 4, true),
              "PR13: cross-namespace private prefix reuse rejected");
        k2 = k1;
        k2.numerical_mode = 2;
        check(!prefix_share_allowed(k1, k2, t1.data(), t1.size(), t2.data(), t2.size(), 4, 4, 4, true),
              "PR13: exact vs fast numerical mode prefix cross-reuse rejected");
    }

    // 8. PR 13: Explicit multi-resource admission across device VRAM, host RAM, and KV pages.
    {
        ExplicitResourceBudget b{};
        b.device_total_bytes = 24ULL << 30;
        b.weights_bytes = 17ULL << 30;
        b.kv_pool_bytes = 3ULL << 30;
        b.active_slot_state_bytes = 1ULL << 30;
        b.scratch_bytes = 1ULL << 30;
        b.emergency_headroom_bytes = 1ULL << 30;  // 23 GiB used -> 1 GiB VRAM headroom
        b.host_available_bytes = 64ULL << 30;
        b.host_reserve_bytes = 8ULL << 30;        // 56 GiB RAM headroom
        b.kv_free_pages = 2000;
        b.kv_evictable_idle_pages = 4000;
        b.idle_reclaimable_slots = 4;
        b.optional_draft_reclaim_bytes = 512ULL << 20;

        check(evaluate_explicit_admission(b, 512ULL << 20, 1ULL << 30, 1000, 256ULL << 20) == AdmissionAction::ADMIT,
              "PR13: request within VRAM + RAM + KV budgets admitted cleanly");
        check(evaluate_explicit_admission(b, 1280ULL << 20, 1ULL << 30, 1000, 256ULL << 20) == AdmissionAction::REDUCE_DRAFT,
              "PR13: tight VRAM sheds optional drafting before queuing");
        check(evaluate_explicit_admission(b, 512ULL << 20, 1ULL << 30, 5000, 256ULL << 20) == AdmissionAction::PARK_IDLE,
              "PR13: tight KV pages triggers idle slot parking when evictable pages cover deficit");
        check(evaluate_explicit_admission(b, 512ULL << 20, 60ULL << 30, 100, 256ULL << 20) == AdmissionAction::QUEUE_RAM,
              "PR13: host RAM pressure queues explicitly without OOM");
        check(evaluate_explicit_admission(b, 4ULL << 30, 1ULL << 30, 100, 256ULL << 20) == AdmissionAction::QUEUE_VRAM,
              "PR13: device VRAM overflow queues explicitly without OOM");
        check(evaluate_explicit_admission(b, 128ULL << 20, 1ULL << 30, 9000, 256ULL << 20) == AdmissionAction::QUEUE_KV_PAGES,
              "PR13: KV pool exhaustion queues explicitly without OOM");
    }

    {
        using Arm = BatchMtpPolicy::Arm;
        const int key = BatchMtpPolicy::bucket(3, 8191, 3);
        const int other = BatchMtpPolicy::bucket(3, 8192, 3);
        const int mixed = BatchMtpPolicy::bucket(3, 8191, 1);
        check(key != other && key != mixed && key != BatchMtpPolicy::bucket(2, 8191, 2),
              "MTP dispatch: context, active slots, and sampler mix are separate");
        check(BatchMtpPolicy::bucket(1, 0, 0) == -1 && BatchMtpPolicy::bucket(9, 0, 0) == -1,
              "MTP dispatch: single requests and oversized cohorts are ineligible");
        BatchMtpPolicy p;
        for (int i = 0; i < 8; ++i)
            p.observe(key, Arm::Fused, 9, 20.0);
        p.observe(key, Arm::Serial, 0, 0.01);
        check(p.choose(key) == Arm::Serial, "MTP dispatch: failed/empty verdict is not evidence");
        for (int i = 0; i < 8; ++i)
            p.observe(key, Arm::Serial, 3, 10.0);
        check(p.choose(key) == Arm::Fused, "MTP dispatch: prefer more committed tokens/ms, not cheaper windows");
        check(p.choose(other) == Arm::Fused && p.choose(other) == Arm::Serial,
              "MTP dispatch: a new bucket learns both arms without inheriting the previous winner");

        for (int i = 0; i < 64; ++i)
            p.observe(key, Arm::Serial, 9, 10.0);
        check(p.choose(key) == Arm::Serial, "MTP dispatch: sustained changes can switch the winner");
        for (int i = 0; i < 64; ++i)
            p.observe(key, Arm::Fused, 9, 9.95);
        check(p.choose(key) == Arm::Serial, "MTP dispatch: a negligible improvement does not switch back");
        int probes = 0;
        for (int i = 0; i < 32; ++i) probes += p.choose(key) == Arm::Fused ? 1 : 0;
        check(probes == 1, "MTP dispatch: the losing arm gets one periodic probe");

        BatchMtpPolicy fresh;
        check(fresh.choose(key) == Arm::Fused && fresh.choose(key) == Arm::Serial,
              "MTP dispatch: runtime reload discards old evidence");
    }

    // STRATA_RTX30_Q4_BATCH_MTP_CAP: the fused drafter's scratch rows.
    {
        check(rtx30_batch_mtp_rows(2, 8, 0, 8) == 2 && rtx30_batch_mtp_rows(12, 8, 0, 8) == 8,
              "MTP_CAP off: the stock min(--spec, narrow) rows");
        check(rtx30_batch_mtp_rows(2, 8, 8, 8) == 8 && rtx30_batch_mtp_rows(2, 3, 8, 8) == 3,
              "MTP_CAP=8: one fused launch covers every slot (8 of 8, 3 of 3)");
        check(rtx30_batch_mtp_rows(2, 8, 4, 8) == 4 && rtx30_batch_mtp_rows(2, 8, 16, 8) == 8,
              "MTP_CAP: bounded by the cap and by the narrow drafter rows (also on a 16-row build)");
        check(rtx30_batch_mtp_rows(4, 2, 8, 8) == 4 && rtx30_batch_mtp_rows(2, 1, 8, 8) == 2,
              "MTP_CAP: never below --spec rows; a single slot keeps the stock rows");
    }

    // STRATA_RTX30_Q4_BATCH_MTP_FULL_SKIP: skip exactly when the decode-first planner leaves no proposal row.
    {
        bool agree = true;
        for (int cap : {8, 16}) {
            for (int n = 1; n <= 12; ++n) {
                std::vector<WriterSlotDemand> slots;
                for (int i = 0; i < n; ++i) slots.push_back({i, true, 100.0, 1});
                const auto plan = plan_rtx30_writer_window(slots, cap, 100.0, 35.0, false);
                int extra = 0;
                for (const auto& pk : plan.picks) extra += pk.extra_rows;
                agree = agree && ((extra == 0) == rtx30_batch_drafts_unused(n, cap));
            }
        }
        check(agree, "FULL_SKIP: drafts are skipped iff the planned window has no draft row");
        check(rtx30_batch_drafts_unused(8, 8) && !rtx30_batch_drafts_unused(7, 8) && !rtx30_batch_drafts_unused(8, 16),
              "FULL_SKIP: 8 writers fill an 8-row window, not a 16-row one");
    }

    // STRATA_RTX30_Q4_BATCH_GDN_COMMIT: grouped commit plan.
    {
        // The rule capture_commit_batch had before the switch (REVIEW-NV M3).
        auto stock = [](const int* rows, int S, int max_groups, bool groups_on, bool wide, bool kqp) {
            int n = 0;
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                ++n;
            }
            bool grp = groups_on && n > 0 && n <= max_groups;
            if (grp && !wide) {
                grp = S <= 8;
                for (int t = 1; grp && t < S; ++t) grp = rows[t] != rows[t - 1];
            }
            return GdnCommitPlan{grp, grp && kqp};
        };
        bool same = true;
        int rows[36];
        // every layout of up to 12 slots with runs of 1..3 rows (base-3 digits), every switch combination
        for (int slots = 1; slots <= 12; ++slots) {
            int code_end = 1;
            for (int i = 0; i < slots; ++i) code_end *= 3;
            for (int code = 0; code < code_end; code += (slots > 8 ? 7 : 1)) {
                int S = 0, c = code;
                for (int b = 0; b < slots; ++b, c /= 3)
                    for (int r = 0; r <= c % 3; ++r) rows[S++] = b;
                for (int sw = 0; sw < 8; ++sw) {
                    const bool g = sw & 1, w = sw & 2, k = sw & 4;
                    const GdnCommitPlan a = plan_gdn_batch_commit(rows, S, 8, g, w, false, k);
                    const GdnCommitPlan e = stock(rows, S, 8, g, w, k);
                    same = same && a.grouped == e.grouped && a.grouped_conv == e.grouped_conv;
                }
            }
        }
        check(same, "GDN_COMMIT off: the stock grouped-commit rule, layout for layout");
        const int spec8[16] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
        const GdnCommitPlan on = plan_gdn_batch_commit(spec8, 16, 16, false, false, true, false);
        const GdnCommitPlan off = plan_gdn_batch_commit(spec8, 16, 16, true, false, false, false);
        check(on.grouped && on.grouped_conv && !off.grouped,
              "GDN_COMMIT: 8 slots x 2 rows commit in one launch per layer (stock: per slot)");
        const int one[3] = {0, 1, 2};
        check(plan_gdn_batch_commit(one, 3, 8, false, false, true, false).grouped_conv &&
              !plan_gdn_batch_commit(one, 3, 8, true, false, false, false).grouped_conv,
              "GDN_COMMIT: the conv commit is grouped too, without the KQP switches");
        check(!plan_gdn_batch_commit(spec8, 16, 4, false, false, true, false).grouped,
              "GDN_COMMIT: more groups than the kernel takes keeps per-slot launches");
    }

    std::printf("%s\n", g_fail == 0 ? "rtx30_serving_policy_test: all passed" : "rtx30_serving_policy_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
