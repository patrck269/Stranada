#pragma once

#include <cstddef>
#include <cstdio>

namespace strata::glimmer {

// Validate image placeholder (<|patch|>) count against supplied image paths.
inline constexpr const char* image_placeholder_error(std::size_t placeholders,
                                                     std::size_t images) noexcept {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

// Emit the full 16-field DONE record consumed by serve.server.StrataEngine._parse_done.
inline void emit_done16(long long produced, size_t prompt_n, double pp_ms, double dec_ms,
                        const char* finish, int drafts_acc, int drafts_off, int cached_n,
                        int fresh_n, int suffix_acc = 0, int suffix_off = 0) {
    std::printf("DONE %lld %zu %.1f %.1f %s %d %d %d 0 0 0 0 0.0 %d 0",
                produced, prompt_n, pp_ms, dec_ms, finish,
                drafts_acc, drafts_off, cached_n, fresh_n);
    if (suffix_off)
        std::printf(" suffix_accepted=%d suffix_offered=%d", suffix_acc, suffix_off);
    std::putchar('\n');
}

} // namespace strata::glimmer
