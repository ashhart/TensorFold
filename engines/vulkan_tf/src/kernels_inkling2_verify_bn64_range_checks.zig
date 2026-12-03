//! kernels inkling2 implementation.
const std = @import("std");
pub fn verifyBn64RangeChecks() !void {
    // Verify hoisted zero-div BN=64 KV ring modulo matches (k0 + kr) % ring bit-for-bit across all ring >= 1.
    const checkRingModBn64 = struct {
        fn run(ring: u32, kv_lo_min: u32, num_tiles: u32) !void {
            var k0_mod: u32 = kv_lo_min % ring;
            const step64_mod: u32 = if (ring >= 64) 64 else (64 % ring);
            const step16_mod: u32 = if (ring >= 16) 16 else (16 % ring);
            var k0: u32 = kv_lo_min;
            for (0..num_tiles) |_| {
                try std.testing.expectEqual(k0 % ring, k0_mod);
                for (0..16) |ld_row0_us| {
                    const ld_row0: u32 = @intCast(ld_row0_us);
                    const kr0_mod: u32 = if (ring >= 16) ld_row0 else (ld_row0 % ring);
                    const raw0: u32 = k0_mod + kr0_mod;
                    var slot: u32 = if (raw0 >= ring) (raw0 - ring) else raw0;
                    for (0..4) |ks_us| {
                        const ks: u32 = @intCast(ks_us);
                        const kr: u32 = ld_row0 + (ks << 4);
                        try std.testing.expectEqual((k0 + kr) % ring, slot);
                        const next_s: u32 = slot + step16_mod;
                        slot = if (next_s >= ring) (next_s - ring) else next_s;
                    }
                }
                k0 += 64;
                const next_k0: u32 = k0_mod + step64_mod;
                k0_mod = if (next_k0 >= ring) (next_k0 - ring) else next_k0;
            }
        }
    }.run;
    const large_rings = [_]u32{ 64, 65, 96, 128, 512, 513, 1024, 4096 };
    const large_starts = [_]u32{ 0, 1, 15, 16, 31, 32, 47, 63, 64, 65, 95, 127, 499, 500, 511, 512, 1023, 4090, 9999 };
    for (large_rings) |ring| {
        for (large_starts) |start| {
            try checkRingModBn64(ring, start, 16);
        }
    }
    const small_starts = [_]u32{ 0, 1, 5, 13, 15, 16, 17, 31, 32, 47, 63, 64, 100, 255 };
    for (1..64) |ring_us| {
        const ring: u32 = @intCast(ring_us);
        for (small_starts) |start| {
            try checkRingModBn64(ring, start, 8);
        }
    }
    // Exhaustive equivalence proof: scalar any_valid == exact 64-col OR across empty causal/SWA tiles, boundaries, and partial tiles.
    var saw_empty_causal = false;
    var saw_empty_swa = false;
    var saw_exact_boundary = false;
    var saw_partial_tile = false;
    var saw_oob_row = false;
    const q_counts = [_]u32{ 1, 5, 16, 31, 32 };
    const pos_firsts = [_]u32{ 0, 1, 15, 31, 32, 63, 64, 511, 512, 513, 600, 1024 };
    const windows = [_]u32{ 0, 1, 16, 32, 63, 64, 65, 512, 1024 };
    for (q_counts) |q_count| {
        for (pos_firsts) |pos_first| {
            for (windows) |window| {
                const kv_hi_first = pos_first + 1;
                const kv_lo_min: u32 = if (window > 0 and kv_hi_first > window) kv_hi_first - window else 0;
                const kv_hi_max = pos_first + q_count;
                const k_starts = [_]u32{ 0, kv_lo_min };
                for (k_starts) |k_start| {
                    var k0: u32 = k_start;
                    while (k0 < kv_hi_max) : (k0 += 64) {
                        const tile_end = @min(k0 + 64, kv_hi_max);
                        const tile_len = tile_end - k0;
                        if (tile_len < 64) saw_partial_tile = true;
                        for (0..32) |qr_us| {
                            const qr: u32 = @intCast(qr_us);
                            const qr_ok = qr < q_count;
                            if (!qr_ok) saw_oob_row = true;
                            const pos_q = pos_first + qr;
                            const kv_hi_q = pos_q + 1;
                            const kv_lo_q: u32 = if (window > 0 and kv_hi_q > window) kv_hi_q - window else 0;
                            const scalar_any = qr_ok and (k0 <= pos_q) and (tile_end > kv_lo_q);
                            var ref_any = false;
                            for (0..64) |c_us| {
                                const c: u32 = @intCast(c_us);
                                const kp = k0 + c;
                                if (qr_ok and c < tile_len and kp <= pos_q and kp >= kv_lo_q) ref_any = true;
                            }
                            try std.testing.expectEqual(ref_any, scalar_any);
                            if (qr_ok and k0 > pos_q) saw_empty_causal = true;
                            if (qr_ok and tile_end <= kv_lo_q) saw_empty_swa = true;
                            if (qr_ok and (k0 == pos_q or tile_end == kv_lo_q or tile_end == kv_lo_q + 1)) saw_exact_boundary = true;
                        }
                    }
                }
            }
        }
    }
    try std.testing.expect(saw_empty_causal);
    try std.testing.expect(saw_empty_swa);
    try std.testing.expect(saw_exact_boundary);
    try std.testing.expect(saw_partial_tile);
    try std.testing.expect(saw_oob_row);
}
