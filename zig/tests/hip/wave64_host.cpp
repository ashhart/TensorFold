// Real helper bodies under instrumented native32/native64 intrinsics, against logical32 ownership oracles.
#if TF_WAVE == 32
#define tf tf_test_native32
#else
#define tf tf_test_native64
#endif
#include "common/arch.hpp"
namespace tested = tf;
#undef tf
#if TF_WAVE == 64
static_assert(tested::rocm::kGen == tested::rocm::Gen::cdna3);
static_assert(!TF_DEVICE_BF16_DOT2 && !TF_DEVICE_WMMA_GFX11 && !TF_DEVICE_WMMA_GFX12);
#else
static_assert(TF_DEVICE_BF16_DOT2 && TF_DEVICE_WMMA_GFX11);
#endif

extern "C" int TEST_NAME() {
    unsigned legacy_mask_errors = 0, legacy_owner_errors = 0, unconditional_shift_errors = 0;
    for (unsigned block = 32; block <= 256; block *= 2) {
        blockDim = {16, block == 32 ? 2u : 4u, block < 64 ? 1u : block / 64};
        unsigned owners[8] = {};
        unsigned bad_owners[8] = {};
        for (unsigned tid = 0; tid < block; ++tid) {
            threadIdx = {tid % 16, (tid / 16) % blockDim.y, tid / (16 * blockDim.y)};
            const unsigned group = tid / 32;
            const unsigned owner = tested::subwave_id(tid);
            if (owner != group) return 1;
            owners[owner] = group + 1;
            const unsigned old_owner = __builtin_amdgcn_readfirstlane(int(tid >> 5));
            bad_owners[old_owner] = group + 1;
            for (unsigned pattern = 0; pattern < 5; ++pattern) {
                uint32_t expected = 0;
                tf_native_mask = 0;
                for (unsigned lane = 0; lane < TF_WAVE; ++lane) {
                    const unsigned absolute = (tid / TF_WAVE) * TF_WAVE + lane;
                    const bool pred = pattern == 0 || (pattern == 1 && (absolute & 32)) ||
                        (pattern == 2 && !(absolute & 32)) || (pattern == 3 && absolute % 11 == 0) ||
                        (pattern == 4 && absolute % 32 == 31);
                    if (pred && absolute < block) tf_native_mask |= uint64_t(1) << lane;
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const unsigned absolute = group * 32 + lane;
                    const bool pred = pattern == 0 || (pattern == 1 && (absolute & 32)) ||
                        (pattern == 2 && !(absolute & 32)) || (pattern == 3 && absolute % 11 == 0) ||
                        (pattern == 4 && absolute % 32 == 31);
                    if (pred) expected |= uint32_t(1) << lane;
                }
                if (tested::subwave_ballot(true) != expected) return 2;
                legacy_mask_errors += uint32_t(tf_native_mask) != expected;
                unconditional_shift_errors += uint32_t(tf_native_mask >> (tid & 32)) != expected;
            }
        }
        for (unsigned group = 0; group < block / 32; ++group) {
            if (owners[group] != group + 1) return 3;
            legacy_owner_errors += bad_owners[group] != group + 1;
        }
    }
    if (TF_WAVE == 64 && (!legacy_owner_errors || !legacy_mask_errors)) return 4;
    if (TF_WAVE == 32 && !unconditional_shift_errors) return 5;
    return 0;
}
