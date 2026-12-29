#pragma once

// Exhaustive 65,536-pattern BF16 scalar + compact tile round-trip self-test for
// tools/gaac_bf16_flash_decode.cu (kept in a separate header to stay within the 600-line cap).

static size_t run_exhaustive_codec_self_test(
    size_t &out_packed,
    size_t &out_fallback,
    size_t &out_tile_mismatches)
{
    uint8_t lut16[16] = {1, 2, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 254, 255, 0};
    std::array<int8_t, 256> rev;
    rev.fill(-1);
    for (int i = 0; i < 15; ++i) rev[lut16[i]] = int8_t(i);
    size_t mismatches = 0;
    out_packed = 0;
    out_fallback = 0;
    std::vector<uint16_t> all_bf16(65536);
    for (int b = 0; b < 65536; ++b) {
        uint16_t bf16 = uint16_t(b);
        all_bf16[b] = bf16;
        uint16_t exp  = (bf16 >> 7) & 0xFFu;
        uint16_t mant = bf16 & 0x7Fu;
        bool expected_pack = (exp == 0 && mant == 0) || (rev[exp] >= 0);
        uint16_t c12 = 0;
        bool packed = try_pack_lut12(bf16, rev, c12);
        if (packed != expected_pack) {
            ++mismatches;
            continue;
        }
        if (packed) {
            ++out_packed;
            if (unpack_lut12_host(c12, lut16) != bf16) ++mismatches;
        } else {
            ++out_fallback;
        }
    }

    // Complete tile-level encode -> compact store (compressed uint4[96] + raw_side) -> decode
    // round-trip across all 65,536 BF16 bit patterns (64 tiles x 1024 elems, covering compressed,
    // raw, and mixed tiles including all 254 nonzero subnormals, signed zeros, and Inf/NaN).
    constexpr int N_TEST_TILES = 65536 / (TILE_TOK * HEAD_DIM);
    std::vector<uint4> comp_tiles;
    std::vector<uint16_t> raw_side;
    std::vector<int32_t> slots(N_TEST_TILES, 0);
    uint4 tmp[96];
    for (int tl = 0; tl < N_TEST_TILES; ++tl) {
        bool any_escape = false;
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t w[12] = {};
            for (int u = 0; u < TILE_TOK; ++u) {
                uint64_t bits = 0;
                for (int j = 0; j < 4; ++j) {
                    int idx = (tl * TILE_TOK + u) * HEAD_DIM + lane * 4 + j;
                    uint16_t c12 = 0;
                    if (!try_pack_lut12(all_bf16[idx], rev, c12)) any_escape = true;
                    bits |= uint64_t(c12) << (j * 12);
                }
                int bit_off = u * 48;
                int wi = bit_off >> 5, sh = bit_off & 31;
                if (sh == 0) { w[wi] = uint32_t(bits); w[wi + 1] |= uint32_t(bits >> 32); }
                else         { w[wi] |= uint32_t(bits & 0xFFFFu) << 16; w[wi + 1] = uint32_t(bits >> 16); }
            }
            tmp[lane + 0]  = make_uint4(w[0], w[1], w[2], w[3]);
            tmp[lane + 32] = make_uint4(w[4], w[5], w[6], w[7]);
            tmp[lane + 64] = make_uint4(w[8], w[9], w[10], w[11]);
        }
        if (any_escape) {
            int32_t ridx = int32_t(raw_side.size() / (TILE_TOK * HEAD_DIM));
            slots[tl] = -(ridx + 1);
            size_t src = (size_t)tl * TILE_TOK * HEAD_DIM;
            raw_side.insert(raw_side.end(), all_bf16.begin() + src, all_bf16.begin() + src + TILE_TOK * HEAD_DIM);
        } else {
            int32_t cidx = int32_t(comp_tiles.size() / 96);
            slots[tl] = cidx;
            comp_tiles.insert(comp_tiles.end(), tmp, tmp + 96);
        }
    }

    out_tile_mismatches = 0;
    for (int tl = 0; tl < N_TEST_TILES; ++tl) {
        int32_t slot = slots[tl];
        if (slot < 0) {
            int32_t ridx = -(slot + 1);
            for (int i = 0; i < TILE_TOK * HEAD_DIM; ++i) {
                uint16_t orig = all_bf16[(size_t)tl * TILE_TOK * HEAD_DIM + i];
                uint16_t got  = raw_side[(size_t)ridx * TILE_TOK * HEAD_DIM + i];
                if (got != orig) ++out_tile_mismatches;
            }
        } else {
            for (int lane = 0; lane < 32; ++lane) {
                size_t base = (size_t)slot * 96 + lane;
                uint4 q0 = comp_tiles[base + 0], q1 = comp_tiles[base + 32], q2 = comp_tiles[base + 64];
                uint32_t w[12] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w};
                for (int u = 0; u < TILE_TOK; ++u) {
                    int bit_off = u * 48;
                    int wi = bit_off >> 5, sh = bit_off & 31;
                    uint64_t bits = (sh == 0)
                        ? (uint64_t(w[wi]) | (uint64_t(w[wi + 1] & 0xFFFFu) << 32))
                        : ((uint64_t(w[wi]) >> 16) | (uint64_t(w[wi + 1]) << 16));
                    for (int j = 0; j < 4; ++j) {
                        int idx = (tl * TILE_TOK + u) * HEAD_DIM + lane * 4 + j;
                        uint16_t got = unpack_lut12_host(uint32_t(bits >> (j * 12)) & 0xFFFu, lut16);
                        if (got != all_bf16[idx]) ++out_tile_mismatches;
                    }
                }
            }
        }
    }
    return mismatches;
}
