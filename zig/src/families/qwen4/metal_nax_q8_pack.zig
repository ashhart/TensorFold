//! Packing helpers for Qwen4 Metal 4 NAX uint8 weights (lossless mlx8 delegates + opt-in BF16->Q8 quantization).
const std = @import("std");
const hc_nax = @import("metal_nax_q8.zig");

pub fn Pack(comptime M: type) type {
    const HcEngine = hc_nax.Engine(M);
    return struct {
        pub const Weight = HcEngine.Weight;
        pub const Mlx8Src = HcEngine.Mlx8Src;
        pub const packMlx8Concat = HcEngine.packMlx8Concat;
        pub const packHcDownInjectN32 = HcEngine.packHcDownInjectN32;

        pub const Bf16Src = struct {
            bytes: []const u8,
            n: usize,
        };

        inline fn bf16ToF32(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }

        inline fn f32ToBf16(v: f32) u16 {
            const u: u32 = @bitCast(v);
            if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x0040);
            const lsb = (u >> 16) & 1;
            const rounded = u +% (0x7FFF + lsb);
            return @truncate(rounded >> 16);
        }

        /// Quantizes 1..10 BF16 weight matrices along N to affine-8 g64 in NAX [N/32][K/64][32][64] layout.
        pub fn packBf16ConcatToQ8(device: M.Device, srcs: []const Bf16Src, k: usize) !Weight {
            if (srcs.len == 0 or srcs.len > 10) return error.InvalidNaxPack;
            if (k == 0 or (k & 63) != 0) return error.InvalidNaxPack;
            var n_tot: usize = 0;
            for (srcs) |s| {
                if (s.n == 0 or (s.n & 31) != 0 or s.bytes.len != s.n * k * 2) return error.InvalidNaxPack;
                n_tot += s.n;
            }
            const opts = M.ResourceOptions.shared | M.ResourceOptions.untracked;
            const w_bytes = n_tot * k;
            const sb_u16s = (k / 64) * n_tot * 2;
            const words_buf = try device.buffer(w_bytes, opts);
            errdefer words_buf.deinit();
            const sb_buf = try device.buffer(sb_u16s * 2, opts);
            errdefer sb_buf.deinit();

            const out_w = words_buf.slice(u8, w_bytes);
            const out_sb = sb_buf.slice(u16, sb_u16s);
            const ng = k / 64;
            const total_tiles = n_tot / 32;

            var s_arr: [10]Bf16Src = undefined;
            var s_off: [11]usize = @splat(0);
            for (srcs, 0..) |s, i| {
                s_arr[i] = s;
                s_off[i + 1] = s_off[i] + s.n;
            }
            const n_srcs = srcs.len;

            const Worker = struct {
                fn run(
                    sa: [10]Bf16Src,
                    so: [11]usize,
                    ns: usize,
                    dw: []u8,
                    dsb: []u16,
                    nn: usize,
                    kk: usize,
                    n_g: usize,
                    t_lo: usize,
                    t_hi: usize,
                ) void {
                    for (t_lo..t_hi) |tile| {
                        const base_row = tile * 32;
                        var si: usize = 0;
                        while (si + 1 < ns and base_row >= so[si + 1]) : (si += 1) {}
                        const src_bytes = sa[si].bytes;
                        const loc_base = base_row - so[si];
                        for (0..n_g) |gi| {
                            const tile_dst = (tile * n_g + gi) * 2048;
                            const sb_g = gi * nn + base_row;
                            for (0..32) |col| {
                                const loc_row = loc_base + col;
                                const row_off = (loc_row * kk + gi * 64) * 2;
                                var vals: [64]f32 = undefined;
                                var lo: f32 = std.math.inf(f32);
                                var hi: f32 = -std.math.inf(f32);
                                for (0..64) |j| {
                                    const b = std.mem.readInt(u16, src_bytes[row_off + j * 2 ..][0..2], .little);
                                    const v = bf16ToF32(b);
                                    vals[j] = v;
                                    if (v < lo) lo = v;
                                    if (v > hi) hi = v;
                                }
                                const span = hi - lo;
                                const scale_f: f32 = if (span > 0.0) span / 255.0 else 0.0;
                                const s_bf = f32ToBf16(scale_f);
                                const b_bf = f32ToBf16(lo);
                                const s_real = bf16ToF32(s_bf);
                                const b_real = bf16ToF32(b_bf);
                                const inv_s: f32 = if (s_real > 0.0) 1.0 / s_real else 0.0;
                                const sbi = (sb_g + col) * 2;
                                dsb[sbi] = s_bf;
                                dsb[sbi + 1] = b_bf;
                                const dst = tile_dst + col * 64;
                                for (0..64) |j| {
                                    const qf = @round((vals[j] - b_real) * inv_s);
                                    const qc = std.math.clamp(qf, 0.0, 255.0);
                                    dw[dst + j] = @intFromFloat(qc);
                                }
                            }
                        }
                    }
                }
            };

            const max_w = 16;
            const nworkers = @min(max_w, std.Thread.getCpuCount() catch 1, @max(1, total_tiles / 8));
            if (nworkers > 1) {
                const per = (total_tiles + nworkers - 1) / nworkers;
                var threads: [max_w]?std.Thread = @splat(null);
                for (1..nworkers) |wi| {
                    const lo = wi * per;
                    const hi = @min(total_tiles, lo + per);
                    if (lo < hi) threads[wi] = std.Thread.spawn(.{}, Worker.run, .{ s_arr, s_off, n_srcs, out_w, out_sb, n_tot, k, ng, lo, hi }) catch null;
                }
                Worker.run(s_arr, s_off, n_srcs, out_w, out_sb, n_tot, k, ng, 0, @min(total_tiles, per));
                for (1..nworkers) |wi| {
                    if (threads[wi]) |t| t.join() else {
                        const lo = wi * per;
                        const hi = @min(total_tiles, lo + per);
                        if (lo < hi) Worker.run(s_arr, s_off, n_srcs, out_w, out_sb, n_tot, k, ng, lo, hi);
                    }
                }
            } else {
                Worker.run(s_arr, s_off, n_srcs, out_w, out_sb, n_tot, k, ng, 0, total_tiles);
            }

            return .{ .words = words_buf, .sb = sb_buf, .n = @intCast(n_tot), .k = @intCast(k), .n_tile = 32 };
        }
    };
}
