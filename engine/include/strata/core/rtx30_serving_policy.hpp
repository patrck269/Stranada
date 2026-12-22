// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/rtx30_serving_policy.hpp - Pure-CPU serving policies for RTX 30 (sm_86) concurrency (C4..C64),
// mixed reader/writer latency (p99 < 35 ms), lazy slot state & pinned-buffer bounding, and explicit multi-resource
// admission accounting (PR 12, PR 13, PR 14).
//
// Header-only and pure-CPU so unit tests (rtx30_serving_policy_test) validate every invariant without a GPU, and
// engine call sites remain small and strictly gated behind STRATA_RTX30_Q4 / STRATA_RTX30_Q4_EXACT on sm_86.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <cstdint>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------------------------------- PR 14: Mixed Service
/// Per-slot state snapshot for decode-first oldest-ready scheduling and gap-budget speculative throttling.
struct WriterSlotDemand {
    int slot = 0;
    bool active = false;
    double last_commit_ms = 0.0;   ///< monotonic ms timestamp of last committed token (or admission)
    int want_extra = 0;            ///< desired speculative draft rows (>= 0)
};

struct WriterWindowPick {
    int slot = 0;
    int extra_rows = 0;            ///< granted speculative rows (total rows for slot = 1 + extra_rows)
};

struct WriterWindowPlan {
    std::vector<WriterWindowPick> picks;
    int total_rows = 0;
    bool spec_throttled = false;   ///< true when speculative expansion was suppressed to protect writer gap budget
    double oldest_wait_ms = 0.0;
};

/// Plan one batch decode window under decode-first admission, oldest-ready fairness, and gap-budget throttling:
///   1. Reserve 1 committed row per active writer BEFORE assigning any speculative draft rows.
///   2. If active writers exceed `win_cap`, admit the `win_cap` writers with the longest elapsed wait since their
///      last committed token (oldest-ready fairness, tie-broken by ascending slot ID).
///   3. Suppress speculative expansion (`extra_rows = 0`) when a concurrent reader is active OR when the oldest
///      active writer's elapsed wait already exceeds `throttle_frac * target_gap_ms` (default 0.65 * 35 ms = 22.75 ms).
///   4. Allocate remaining spare rows (`win_cap - admitted`) fairly across admitted writers capped by `want_extra`.
///   5. Emit admitted writers in canonical ascending slot order whenever `admitted <= win_cap` so captured CUDA graphs
///      reuse 100% without permutation-induced recapture.
inline WriterWindowPlan plan_rtx30_writer_window(
    const std::vector<WriterSlotDemand>& slots,
    int win_cap,
    double now_ms,
    double target_gap_ms = 35.0,
    bool concurrent_reader_active = false,
    double throttle_frac = 0.65) {
    WriterWindowPlan plan;
    if (win_cap <= 0 || slots.empty()) return plan;

    std::vector<const WriterSlotDemand*> active;
    active.reserve(slots.size());
    for (const auto& s : slots) {
        if (s.active) active.push_back(&s);
    }
    if (active.empty()) return plan;

    for (const auto* s : active) {
        const double wait = now_ms > s->last_commit_ms ? (now_ms - s->last_commit_ms) : 0.0;
        if (wait > plan.oldest_wait_ms) plan.oldest_wait_ms = wait;
    }

    // Oldest-ready ordering when active writers exceed window capacity.
    std::vector<const WriterSlotDemand*> chosen = active;
    if ((int) chosen.size() > win_cap) {
        std::sort(chosen.begin(), chosen.end(), [&](const WriterSlotDemand* a, const WriterSlotDemand* b) {
            const double wa = now_ms > a->last_commit_ms ? (now_ms - a->last_commit_ms) : 0.0;
            const double wb = now_ms > b->last_commit_ms ? (now_ms - b->last_commit_ms) : 0.0;
            if (wa != wb) return wa > wb;  // longest waiting writer first
            return a->slot < b->slot;
        });
        chosen.resize((size_t) win_cap);
    }

    // Canonical ascending slot order maximizes CUDA graph reuse for identical active slot sets.
    std::sort(chosen.begin(), chosen.end(), [](const WriterSlotDemand* a, const WriterSlotDemand* b) {
        return a->slot < b->slot;
    });

    const int n_admit = (int) chosen.size();
    const int spare = std::max(0, win_cap - n_admit);
    const double throttle_ms = target_gap_ms > 0.0 ? target_gap_ms * throttle_frac : 0.0;
    const bool throttle = concurrent_reader_active || (throttle_ms > 0.0 && plan.oldest_wait_ms >= throttle_ms);
    plan.spec_throttled = throttle && spare > 0;

    plan.picks.resize((size_t) n_admit);
    for (int i = 0; i < n_admit; ++i) {
        plan.picks[(size_t) i] = {chosen[(size_t) i]->slot, 0};
    }

    int rem = throttle ? 0 : spare;
    // Water-filling round-robin allocation of spare rows so every writer gets equal speculative share up to want_extra.
    while (rem > 0) {
        bool progressed = false;
        for (int i = 0; i < n_admit && rem > 0; ++i) {
            const int cap = std::max(0, chosen[(size_t) i]->want_extra);
            if (plan.picks[(size_t) i].extra_rows < cap) {
                ++plan.picks[(size_t) i].extra_rows;
                --rem;
                progressed = true;
            }
        }
        if (!progressed) break;
    }

    int total = 0;
    for (const auto& pk : plan.picks) total += 1 + pk.extra_rows;
    plan.total_rows = total;
    return plan;
}

// Compare two schedules for the same one-draft-per-slot verifier, never speculation on/off.
// A policy instance belongs to one model/device load; its bounded buckets contain no prompt data.
class BatchMtpPolicy {
public:
    static constexpr int max_slots = 8;
    enum class Arm { Serial, Fused };
    static int bucket(int slots, int64_t max_pos, int sampled) {
        if (slots < 2 || slots > max_slots || sampled < 0 || sampled > slots) return -1;
        const int context = max_pos < 8192 ? 0 : max_pos < 32768 ? 1 : max_pos < 131072 ? 2 : 3;
        const int sampling = sampled == 0 ? 0 : sampled == slots ? 2 : 1;
        return ((slots - 2) * 4 + context) * 3 + sampling;
    }
    Arm choose(int key) {
        auto& b = buckets_[key];
        // Alternate on attribution failures too (e.g. a new request joining during warm-up).
        if (++b.calls == 32) {
            b.calls = 0;
            return b.best == Arm::Fused ? Arm::Serial : Arm::Fused;
        }
        if (b.serial.n < min_evidence || b.fused.n < min_evidence) {
            if (b.serial.n == b.fused.n) {
                b.warm_fused = !b.warm_fused;
                return b.warm_fused ? Arm::Fused : Arm::Serial;
            }
            return b.serial.n < b.fused.n ? Arm::Serial : Arm::Fused;
        }
        return b.best;
    }
    void observe(int key, Arm arm, int committed, double ms) {
        if (committed <= 0 || !std::isfinite(ms) || ms <= 0.0) return;
        auto& b = buckets_[key];
        auto& a = arm == Arm::Fused ? b.fused : b.serial;
        const double unit = ms / committed;
        a.ms_per_token = a.n ? 0.875 * a.ms_per_token + 0.125 * unit : unit;
        if (a.n < min_evidence) ++a.n;
        if (b.serial.n < min_evidence || b.fused.n < min_evidence) return;
        if (b.fused.ms_per_token < b.serial.ms_per_token * 0.97) b.best = Arm::Fused;
        else if (b.serial.ms_per_token < b.fused.ms_per_token * 0.97) b.best = Arm::Serial;
    }

private:
    static constexpr unsigned min_evidence = 8;
    struct Stats { double ms_per_token = 0; unsigned n = 0; };
    struct Bucket {
        Stats serial, fused;
        Arm best = Arm::Fused;
        unsigned calls = 0;
        bool warm_fused = false;
    };
    std::array<Bucket, (max_slots - 1) * 4 * 3> buckets_{};
};

/// STRATA_RTX30_Q4_BATCH_MTP_CAP=N (with STRATA_BATCH_MTP_FUSED=1): rows of the solo drafter's scratch, so one fused
/// launch drafts up to N active slots instead of chunks of --spec rows.  cap <= 0 or a single slot: the stock rows.
inline int rtx30_batch_mtp_rows(int spec, int batch, int cap, int narrow_t) {
    const int stock = std::min(spec, narrow_t);
    if (cap <= 0 || batch < 2) return stock;
    return std::max(stock, std::min({batch, cap, narrow_t}));
}

/// STRATA_RTX30_Q4_BATCH_MTP_FULL_SKIP=1: under the decode-first planner every active writer takes one row before any
/// draft row, so a window with `next_active >= win_cap` writers has no room for a proposal.  Drafting for it is skipped.
inline bool rtx30_batch_drafts_unused(int next_active, int win_cap) {
    return win_cap > 0 && next_active >= win_cap;
}

/// Grouped GDN commit of a batch window whose row groups are `rows` (contiguous per slot).
/// `groups_on` = STRATA_BATCH_GDN_GROUPS; `wide` = the NV8211 / KQP / AMD widths; `rtx30` = STRATA_RTX30_Q4_BATCH_GDN_COMMIT
/// (sm_86 only, independent of NV8211); `kqp_conv` = the KQP / AMD one-launch conv commit.  With every switch off this is
/// the stock rule: grouped only for one-row runs of at most 8 rows.
struct GdnCommitPlan {
    bool grouped = false;        ///< one gdn_step_norm_groups launch per layer
    bool grouped_conv = false;   ///< one gdn_conv_commit_groups launch per layer
};
inline GdnCommitPlan plan_gdn_batch_commit(const int* rows, int S, int max_groups, bool groups_on, bool wide, bool rtx30,
                                           bool kqp_conv) {
    GdnCommitPlan p;
    int n_groups = 0;
    bool one_row = true;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        one_row = one_row && t - first == 1;
        ++n_groups;
    }
    p.grouped = (groups_on || rtx30) && n_groups > 0 && n_groups <= max_groups;
    if (p.grouped && !wide && !rtx30) p.grouped = S <= 8 && one_row;
    p.grouped_conv = p.grouped && (kqp_conv || rtx30);
    return p;
}

/// Default Green Context prefill SM partition for sm_86 cards when STRATA_RTX30_Q4 is active and
/// STRATA_GREEN_PREFILL_SMS is not explicitly overridden. Leaves enough decode SMs to keep writers < 35 ms p99.
inline int rtx30_default_green_prefill_sms(int total_sms, uint64_t vram_bytes) {
    if (total_sms < 48 || vram_bytes < (12ULL << 30)) return 0;  // keep smaller cards unpartitioned by default
    if (total_sms >= 80) return 24;  // 82-SM 3090 -> 24 prefill + 58 decode (23.4 ms p99, 2562 PPTS); 84-SM 3090 Ti -> 24 + 60
    return 16;                       // 48..79 SMs (e.g. A4000 48 SMs, 3080 68 SMs) -> 16 prefill + remaining decode
}

// ---------------------------------------------------------------------------------------------------- PR 12: Lazy State & Pinned Pool
/// Explicit accounting of reserved, allocated, committed, and pinned-host bytes for batch slot state (PR 12).
struct SlotMemoryAccounting {
    uint64_t per_slot_device_bytes = 0;
    uint64_t per_slot_pinned_tap_bytes = 0;
    int max_logical_slots = 0;
    int max_free_list = 4;
    int max_pinned_tap_buffers = 4;

    int active_slots = 0;
    int free_list_slots = 0;
    int pinned_tap_in_use = 0;
    int pinned_tap_pooled = 0;
    int peak_allocated_slots = 0;
    int peak_pinned_tap_buffers = 0;

    uint64_t reserved_device_bytes() const { return (uint64_t) max_logical_slots * per_slot_device_bytes; }
    uint64_t allocated_device_bytes() const { return (uint64_t) (active_slots + free_list_slots) * per_slot_device_bytes; }
    uint64_t committed_device_bytes() const { return (uint64_t) active_slots * per_slot_device_bytes; }
    uint64_t pinned_host_bytes() const { return (uint64_t) (pinned_tap_in_use + pinned_tap_pooled) * per_slot_pinned_tap_bytes; }
    int unallocated_slots() const { return std::max(0, max_logical_slots - active_slots - free_list_slots); }
};

/// Bounded free-list state machine for lazy slot device-arena allocation (PR 12).
/// Returns true if a slot can reuse an already-allocated free-list buffer, false if a fresh cudaMalloc is needed.
inline bool lazy_slot_acquire(SlotMemoryAccounting& acc, bool& reused_from_free_list) {
    reused_from_free_list = false;
    if (acc.active_slots >= acc.max_logical_slots) return false;
    if (acc.free_list_slots > 0) {
        --acc.free_list_slots;
        reused_from_free_list = true;
    }
    ++acc.active_slots;
    const int total_alloc = acc.active_slots + acc.free_list_slots;
    if (total_alloc > acc.peak_allocated_slots) acc.peak_allocated_slots = total_alloc;
    return true;
}

/// Release an idle slot's device arena: park into bounded free list if below cap, else instruct caller to cudaFree.
inline void lazy_slot_release(SlotMemoryAccounting& acc, bool& should_free_device_buf) {
    should_free_device_buf = false;
    if (acc.active_slots <= 0) return;
    --acc.active_slots;
    if (acc.free_list_slots < acc.max_free_list) {
        ++acc.free_list_slots;
    } else {
        should_free_device_buf = true;
    }
}

/// Bounded pinned-host deferred tap pool (prevents 64 x 80 MiB = 5.12 GiB pinned host leaks on DFlash2).
inline bool pinned_tap_acquire(SlotMemoryAccounting& acc, bool& reused) {
    reused = false;
    if (acc.pinned_tap_pooled > 0) {
        --acc.pinned_tap_pooled;
        ++acc.pinned_tap_in_use;
        reused = true;
        return true;
    }
    if (acc.pinned_tap_in_use >= acc.max_pinned_tap_buffers) return false;
    ++acc.pinned_tap_in_use;
    const int tot = acc.pinned_tap_in_use + acc.pinned_tap_pooled;
    if (tot > acc.peak_pinned_tap_buffers) acc.peak_pinned_tap_buffers = tot;
    return true;
}

inline void pinned_tap_release(SlotMemoryAccounting& acc, bool& should_free_pinned) {
    should_free_pinned = false;
    if (acc.pinned_tap_in_use <= 0) return;
    --acc.pinned_tap_in_use;
    if (acc.pinned_tap_in_use + acc.pinned_tap_pooled < acc.max_pinned_tap_buffers) {
        ++acc.pinned_tap_pooled;
    } else {
        should_free_pinned = true;
    }
}

// ---------------------------------------------------------------------------------------------------- PR 13: Explicit Admission
enum class AdmissionAction : int {
    ADMIT = 0,
    REDUCE_DRAFT = 1,
    PARK_IDLE = 2,
    QUEUE_VRAM = 3,
    QUEUE_RAM = 4,
    QUEUE_KV_PAGES = 5,
};

struct ExplicitResourceBudget {
    // Device VRAM components (05-Serving.md#L60)
    uint64_t device_total_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t ple_bytes = 0;
    uint64_t driver_fixed_bytes = 0;
    uint64_t kv_pool_bytes = 0;
    uint64_t page_table_bytes = 0;
    uint64_t fence_row_bytes = 0;
    uint64_t active_slot_state_bytes = 0;
    uint64_t draft_bytes = 0;
    uint64_t verify_rollback_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t graph_bytes = 0;
    uint64_t transfer_buf_bytes = 0;
    uint64_t frag_headroom_bytes = 0;
    uint64_t emergency_headroom_bytes = 0;

    // Host RAM components
    uint64_t host_available_bytes = 0;
    uint64_t host_pinned_slots_bytes = 0;
    uint64_t host_park_cache_bytes = 0;
    uint64_t host_reserve_bytes = 0;

    // Shared KV pool page counts
    int64_t kv_free_pages = 0;
    int64_t kv_evictable_idle_pages = 0;
    int idle_reclaimable_slots = 0;
    uint64_t optional_draft_reclaim_bytes = 0;

    uint64_t device_used_bytes() const {
        return weights_bytes + ple_bytes + driver_fixed_bytes + kv_pool_bytes + page_table_bytes +
               fence_row_bytes + active_slot_state_bytes + draft_bytes + verify_rollback_bytes +
               scratch_bytes + graph_bytes + transfer_buf_bytes + frag_headroom_bytes + emergency_headroom_bytes;
    }

    uint64_t device_headroom_bytes() const {
        const uint64_t used = device_used_bytes();
        return device_total_bytes > used ? (device_total_bytes - used) : 0;
    }

    uint64_t host_headroom_bytes() const {
        const uint64_t req = host_pinned_slots_bytes + host_park_cache_bytes + host_reserve_bytes;
        return host_available_bytes > req ? (host_available_bytes - req) : 0;
    }
};

/// Evaluate whether a new request / growth reservation fits across device VRAM, host RAM, and KV pages.
/// Never admits when device VRAM or host RAM would breach headroom; degrades gracefully in order:
///   1. ADMIT directly if all three budgets fit.
///   2. REDUCE_DRAFT if shedding optional drafting makes VRAM fit.
///   3. PARK_IDLE if reclaiming idle slots / idle KV pages makes VRAM + KV pages fit.
///   4. Otherwise QUEUE_{VRAM,RAM,KV_PAGES} explicitly (zero silent OOM or corruption).
inline AdmissionAction evaluate_explicit_admission(
    const ExplicitResourceBudget& b,
    uint64_t add_device_bytes,
    uint64_t add_host_bytes,
    int64_t add_kv_pages,
    uint64_t per_idle_slot_device_bytes = 0) {
    if (add_host_bytes > b.host_headroom_bytes()) return AdmissionAction::QUEUE_RAM;

    const bool kv_ok = add_kv_pages <= b.kv_free_pages;
    const bool vram_ok = add_device_bytes <= b.device_headroom_bytes();
    if (kv_ok && vram_ok) return AdmissionAction::ADMIT;

    if (kv_ok && !vram_ok && b.optional_draft_reclaim_bytes > 0 &&
        add_device_bytes <= b.device_headroom_bytes() + b.optional_draft_reclaim_bytes) {
        return AdmissionAction::REDUCE_DRAFT;
    }

    const uint64_t idle_vram = (uint64_t) std::max(0, b.idle_reclaimable_slots) * per_idle_slot_device_bytes;
    const bool kv_after_park = add_kv_pages <= b.kv_free_pages + b.kv_evictable_idle_pages;
    const bool vram_after_park = add_device_bytes <= b.device_headroom_bytes() + idle_vram;
    if (kv_after_park && vram_after_park && (b.idle_reclaimable_slots > 0 || b.kv_evictable_idle_pages > 0)) {
        return AdmissionAction::PARK_IDLE;
    }

    if (!vram_ok) return AdmissionAction::QUEUE_VRAM;
    return AdmissionAction::QUEUE_KV_PAGES;
}

/// Prefix sharing identity key: verifies model, adapter, tokenizer, template, KV format, rotation, and numerical mode
/// before allowing cross-session prefix reuse (05-Serving.md#L44).
struct PrefixNamespaceKey {
    uint64_t model_hash = 0;
    uint64_t adapter_hash = 0;
    uint64_t tokenizer_hash = 0;
    uint64_t template_hash = 0;
    uint64_t auth_namespace_hash = 0;
    int kv_format = 0;
    int kv_rotation = 0;
    int numerical_mode = 0;  // 0=stock, 1=exact, 2=fast

    bool operator==(const PrefixNamespaceKey& o) const {
        return model_hash == o.model_hash && adapter_hash == o.adapter_hash &&
               tokenizer_hash == o.tokenizer_hash && template_hash == o.template_hash &&
               auth_namespace_hash == o.auth_namespace_hash && kv_format == o.kv_format &&
               kv_rotation == o.kv_rotation && numerical_mode == o.numerical_mode;
    }
    bool operator!=(const PrefixNamespaceKey& o) const { return !(*this == o); }
};

/// Verify whether two sessions may share a prefix of length `match_tokens`:
///   - namespace keys must match exactly
///   - `match_tokens` must be positive and verified token-for-token identical
///   - recurrent state boundary must match `match_tokens` exactly
///   - partial-page sharing into the middle of an unaligned page without boundary preservation is rejected when
///     `require_page_aligned` is true
inline bool prefix_share_allowed(
    const PrefixNamespaceKey& a,
    const PrefixNamespaceKey& b,
    const int32_t* tok_a,
    size_t len_a,
    const int32_t* tok_b,
    size_t len_b,
    int64_t match_tokens,
    int64_t recurrent_boundary_tokens,
    int64_t page_size = 4,
    bool require_page_aligned = false) {
    if (a != b) return false;
    if (match_tokens <= 0 || recurrent_boundary_tokens != match_tokens) return false;
    if (require_page_aligned && page_size > 1 && (match_tokens % page_size) != 0) return false;
    if (!tok_a || !tok_b || (size_t) match_tokens > len_a || (size_t) match_tokens > len_b) return false;
    for (int64_t i = 0; i < match_tokens; ++i) {
        if (tok_a[(size_t) i] != tok_b[(size_t) i]) return false;
    }
    return true;
}

}  // namespace strata::core
