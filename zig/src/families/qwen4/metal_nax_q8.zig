//! Metal 4 hardware uint8_t matmul2d engine and mlx8 HC down-inject kernels for Qwen4.
const std = @import("std");

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/nax_q8.metal");
pub const hc_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/nax_q8_hc.metal");

pub fn Engine(comptime M: type) type {
    return struct {
        const Self = @This();

        pub const Weight = struct {
            words: M.Buffer,
            sb: M.Buffer,
            n: u32,
            k: u32,
            n_tile: u32,

            pub fn deinit(w: Weight) void {
                w.words.deinit();
                w.sb.deinit();
            }
        };

        pub const Mlx8Src = struct {
            w: [*]const u32,
            s: [*]const u16,
            b: [*]const u16,
            n: usize,
        };

        pub const Bf16Src = struct {
            bytes: []const u8,
            n: usize,
        };

        const DenseArgs = extern struct {
            m: u32,
            n: u32,
            k: u32,
            y_stride: u32,
            m_ext: u32,
        };

        const HcUpArgs = extern struct {
            m: u32,
            hidden: u32,
            streams: u32,
            k: u32,
            m_ext: u32,
        };

        const HcDownArgs = extern struct {
            rows: u32,
            k: u32,
            n_down: u32,
            n_inj: u32,
            streams: u32,
            pad0: u32 = 0,
            pad1: u32 = 0,
            pad2: u32 = 0,
        };

        const pipe_names = [_][:0]const u8{
            "tf_nax_u8_m8_s1",
            "tf_nax_u8_m8_s2",
            "tf_nax_u8_m8_s4",
            "tf_nax_u8_m8_s8",
            "tf_nax_u8_m16_s1",
            "tf_nax_u8_m16_s2",
            "tf_nax_u8_m16_s4",
            "tf_nax_u8_m16_s8",
            "tf_nax_u8_gu_swiglu_m8_s2",
            "tf_nax_u8_gu_swiglu_m8_s4",
            "tf_nax_u8_gu_swiglu_m16_s2",
            "tf_nax_u8_gu_swiglu_m16_s4",
            "tf_nax_u8_hc_upmix_128_m8",
            "tf_nax_u8_hc_upmix_128_m16",
            "tf_nax_u8_n16_m8_s8",
            "tf_nax_u8_n16_m8_s16",
            "tf_nax_u8_n16_m16_s8",
            "tf_nax_u8_n16_m16_s16",
        };

        const hc_pipe_names = [_][:0]const u8{
            "tf_nax_hc_down_m1_q8",
            "tf_nax_hc_down_m2_q8",
            "tf_nax_hc_down_m3_q8",
            "tf_nax_hc_down_m4_q8",
            "tf_nax_hc_down_mr8_q8",
        };

        pipes: [pipe_names.len]M.Pipeline,
        hc_pipes: [hc_pipe_names.len]M.Pipeline,

        pub fn load(device: M.Device) !Self {
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var pipes: [pipe_names.len]M.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (pipes[0..made]) |p| p.deinit();
            for (pipe_names, 0..) |name, i| {
                pipes[i] = try M.Pipeline.init(device, lib, name, false);
                made += 1;
            }
            const hlib = try M.Library.fromSource(device, hc_source, M.CompileOptions.mlx());
            defer hlib.deinit();
            var hc_pipes: [hc_pipe_names.len]M.Pipeline = undefined;
            var hmade: usize = 0;
            errdefer for (hc_pipes[0..hmade]) |p| p.deinit();
            for (hc_pipe_names, 0..) |name, i| {
                hc_pipes[i] = try M.Pipeline.init(device, hlib, name, false);
                hmade += 1;
            }
            return .{ .pipes = pipes, .hc_pipes = hc_pipes };
        }

        pub fn deinit(self: *Self) void {
            for (self.pipes) |p| p.deinit();
            for (self.hc_pipes) |p| p.deinit();
            self.* = undefined;
        }

        /// Repacks 1..4 mlx8 matrices along N into [N/n_tile][K/64][n_tile][64] u8 and SB[K/64][N][2] bf16.
        pub fn packMlx8Concat(device: M.Device, srcs: []const Mlx8Src, k: usize, n_tile: u32) !Weight {
            if (srcs.len == 0 or srcs.len > 4) return error.InvalidNaxPack;
            if (k == 0 or (k & 63) != 0) return error.InvalidNaxPack;
            if (n_tile != 16 and n_tile != 32) return error.InvalidNaxPack;
            var n_tot: usize = 0;
            for (srcs) |s| {
                if (s.n == 0 or (s.n % n_tile) != 0) return error.InvalidNaxPack;
                n_tot += s.n;
            }
            const opts = M.ResourceOptions.shared | M.ResourceOptions.untracked;
            const w_words = (n_tot * k) / 4;
            const sb_u16s = (k / 64) * n_tot * 2;
            const words_buf = try device.buffer(w_words * 4, opts);
            errdefer words_buf.deinit();
            const sb_buf = try device.buffer(sb_u16s * 2, opts);
            errdefer sb_buf.deinit();
            packMlx8Host(srcs, k, n_tile, words_buf.slice(u32, w_words), sb_buf.slice(u16, sb_u16s));
            return .{ .words = words_buf, .sb = sb_buf, .n = @intCast(n_tot), .k = @intCast(k), .n_tile = n_tile };
        }

        /// Quantizes 1..10 BF16 drafter matrices along N to group-64 affine u8 in NAX [N/32][K/64][32][64] layout.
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
            packBf16Host(srcs, k, words_buf.slice(u8, w_bytes), sb_buf.slice(u16, sb_u16s));
            return .{ .words = words_buf, .sb = sb_buf, .n = @intCast(n_tot), .k = @intCast(k), .n_tile = 32 };
        }

        fn chooseNsg(n: u32, k: u32) u32 {
            const n_tiles = n >> 5;
            const k_tiles = k >> 6;
            const want: u32 = if (n_tiles <= 96) 8 else if (n_tiles <= 320) 4 else if (n_tiles <= 512) 2 else 4;
            if (want >= 8 and k_tiles >= 8) return 8;
            if (want >= 4 and k_tiles >= 4) return 4;
            if (want >= 2 and k_tiles >= 2) return 2;
            return 1;
        }

        fn nsgIndex(nsg: u32) usize {
            return switch (nsg) {
                1 => 0,
                2 => 1,
                4 => 2,
                else => 3,
            };
        }

        fn safeMExt(x_buf: M.Buffer, x_off: usize, rows: usize, k: usize) u32 {
            const rows_pad = ((rows + 15) / 16) * 16;
            const need_bytes = rows_pad * k * 2;
            if (x_off + need_bytes <= x_buf.length()) return @intCast(rows_pad);
            return @intCast(rows);
        }

        /// One tile shape at every row count keeps each row's sums independent of the batch.
        pub fn encodeDense(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            x_buf: M.Buffer,
            x_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
            rows: usize,
            y_stride: usize,
            emit_barrier: bool,
        ) void {
            const k_tiles = w.k >> 6;
            const args: DenseArgs = .{
                .m = @intCast(rows),
                .n = w.n,
                .k = w.k,
                .y_stride = @intCast(y_stride),
                .m_ext = safeMExt(x_buf, x_off, rows, w.k),
            };
            if (w.n <= 2560 and (w.n & 31) == 0 and k_tiles >= 16) {
                const use_s16 = (k_tiles >= 32);
                const nsg: usize = if (use_s16) 16 else 8;
                const pidx: usize = @as(usize, 16) + (if (use_s16) @as(usize, 1) else @as(usize, 0));
                enc.setPipeline(self.pipes[pidx]);
                enc.setBuffer(x_buf, x_off, 0);
                enc.setBuffer(w.words, 0, 1);
                enc.setBuffer(w.sb, 0, 2);
                enc.setBuffer(y_buf, y_off, 3);
                enc.setValue(args, 4);
                const gy: usize = (rows + 15) / 16;
                enc.dispatchGroups(M.Size.of(w.n / 16, gy, 1), M.Size.of(32 * nsg, 1, 1));
                if (emit_barrier) enc.barrier();
                return;
            }
            const nsg = chooseNsg(w.n, w.k);
            const pidx: usize = @as(usize, 4) + nsgIndex(nsg);
            enc.setPipeline(self.pipes[pidx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setValue(args, 4);
            const gy: usize = (rows + 15) / 16;
            enc.dispatchGroups(M.Size.of(w.n / 32, gy, 1), M.Size.of(32 * nsg, 1, 1));
            if (emit_barrier) enc.barrier();
        }

        /// Fused gate+up + SwiGLU for DFlash2 MLP where w concatenates [gate (N/2), up (N/2)].
        pub fn encodeGuSwiglu(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            x_buf: M.Buffer,
            x_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
            rows: usize,
            emit_barrier: bool,
        ) void {
            const n_half = w.n >> 1;
            const n_tiles = n_half >> 5;
            const k_tiles = w.k >> 6;
            const nsg: u32 = if (n_tiles <= 256 and k_tiles >= 4) 4 else 2;
            const pidx: usize = @as(usize, 10) + (if (nsg == 4) @as(usize, 1) else @as(usize, 0));
            const args: DenseArgs = .{
                .m = @intCast(rows),
                .n = w.n,
                .k = w.k,
                .y_stride = n_half,
                .m_ext = safeMExt(x_buf, x_off, rows, w.k),
            };
            enc.setPipeline(self.pipes[pidx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(y_buf, y_off, 3);
            enc.setValue(args, 4);
            const gy: usize = (rows + 15) / 16;
            enc.dispatchGroups(M.Size.of(n_tiles, gy, 1), M.Size.of(32 * nsg, 1, 1));
            if (emit_barrier) enc.barrier();
        }

        /// Fused 1-pass HC up-mix (requires streams == 4, K == 256, hidden % 16 == 0, w.n_tile == 16).
        pub fn encodeHcUpMix(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            low_buf: M.Buffer,
            low_off: usize,
            normed_buf: M.Buffer,
            normed_off: usize,
            mixed_buf: M.Buffer,
            mixed_off: usize,
            rows: usize,
            hidden: usize,
            streams: usize,
            emit_barrier: bool,
        ) void {
            const pidx: usize = 13;
            const args: HcUpArgs = .{
                .m = @intCast(rows),
                .hidden = @intCast(hidden),
                .streams = @intCast(streams),
                .k = w.k,
                .m_ext = safeMExt(low_buf, low_off, rows, w.k),
            };
            enc.setPipeline(self.pipes[pidx]);
            enc.setBuffer(low_buf, low_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(normed_buf, normed_off, 3);
            enc.setBuffer(mixed_buf, mixed_off, 4);
            enc.setValue(args, 5);
            const gy: usize = (rows + 15) / 16;
            enc.dispatchGroups(M.Size.of(hidden / 16, gy, 1), M.Size.of(256, 1, 1));
            if (emit_barrier) enc.barrier();
        }

        /// Fused mlx8 group-64 HC down + inject + activation across M=1..4 or 8-row tiles.
        pub fn encodeHcDownInject(
            self: *const Self,
            enc: M.ComputeEncoder,
            x_buf: M.Buffer,
            x_off: usize,
            w_down: M.Buffer,
            s_down: M.Buffer,
            b_down: M.Buffer,
            w_inj: M.Buffer,
            s_inj: M.Buffer,
            b_inj: M.Buffer,
            out_low_buf: M.Buffer,
            out_low_off: usize,
            out_inj_buf: M.Buffer,
            out_inj_off: usize,
            rows: usize,
            k: usize,
            n_down: usize,
            n_inj: usize,
            streams: usize,
        ) void {
            const args: HcDownArgs = .{
                .rows = @intCast(rows),
                .k = @intCast(k),
                .n_down = @intCast(n_down),
                .n_inj = @intCast(n_inj),
                .streams = @intCast(streams),
            };
            // The 8-row kernel at every row count: a row's bits never depend on how many rows share the pass.
            const pidx: usize = 4;
            const gy: usize = (rows + 7) / 8;
            enc.setPipeline(self.hc_pipes[pidx]);
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w_down, 0, 1);
            enc.setBuffer(s_down, 0, 2);
            enc.setBuffer(b_down, 0, 3);
            enc.setBuffer(w_inj, 0, 4);
            enc.setBuffer(s_inj, 0, 5);
            enc.setBuffer(b_inj, 0, 6);
            enc.setBuffer(out_low_buf, out_low_off, 7);
            enc.setBuffer(out_inj_buf, out_inj_off, 8);
            enc.setValue(args, 9);
            enc.dispatchGroups(M.Size.of(n_down + n_inj, gy, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }
    };
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const lsb = (u >> 16) & 1;
    const rounded = u +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub fn packMlx8Host(srcs: anytype, k: usize, n_tile: u32, out_w: []u32, out_sb: []u16) void {
    var n_tot: usize = 0;
    var s_off: [5]usize = @splat(0);
    for (srcs, 0..) |s, i| {
        n_tot += s.n;
        s_off[i + 1] = n_tot;
    }
    const nt: usize = n_tile;
    const ng = k / 64;
    const rw = k / 4;
    const total_tiles = n_tot / nt;
    const S = @TypeOf(srcs[0]);
    var s_arr: [4]S = undefined;
    for (srcs, 0..) |s, i| s_arr[i] = s;
    const Worker = struct {
        fn run(sa: [4]S, so: [5]usize, ns: usize, dw: []u32, dsb: []u16, nn: usize, n_g: usize, r_w: usize, tn: usize, lo: usize, hi: usize) void {
            for (lo..hi) |tile| {
                const base_row = tile * tn;
                var si: usize = 0;
                while (si + 1 < ns and base_row >= so[si + 1]) : (si += 1) {}
                const src = sa[si];
                const loc_base = base_row - so[si];
                for (0..n_g) |gi| {
                    const tile_dst = (tile * n_g + gi) * tn * 16;
                    const sb_g = gi * nn + base_row;
                    for (0..tn) |col| {
                        const loc_row = loc_base + col;
                        const dst = tile_dst + col * 16;
                        @memcpy(dw[dst..][0..16], src.w[loc_row * r_w + gi * 16 ..][0..16]);
                        const sbi = (sb_g + col) * 2;
                        dsb[sbi] = src.s[loc_row * n_g + gi];
                        dsb[sbi + 1] = src.b[loc_row * n_g + gi];
                    }
                }
            }
        }
    };
    const nworkers = @min(@as(usize, 16), std.Thread.getCpuCount() catch 1, @max(@as(usize, 1), total_tiles / 16));
    if (nworkers > 1) {
        const per = (total_tiles + nworkers - 1) / nworkers;
        var threads: [16]?std.Thread = @splat(null);
        for (1..nworkers) |wi| {
            const lo = wi * per;
            const hi = @min(total_tiles, lo + per);
            if (lo < hi) threads[wi] = std.Thread.spawn(.{}, Worker.run, .{ s_arr, s_off, srcs.len, out_w, out_sb, n_tot, ng, rw, nt, lo, hi }) catch null;
        }
        Worker.run(s_arr, s_off, srcs.len, out_w, out_sb, n_tot, ng, rw, nt, 0, @min(total_tiles, per));
        for (1..nworkers) |wi| {
            if (threads[wi]) |t| t.join() else {
                const lo = wi * per;
                const hi = @min(total_tiles, lo + per);
                if (lo < hi) Worker.run(s_arr, s_off, srcs.len, out_w, out_sb, n_tot, ng, rw, nt, lo, hi);
            }
        }
    } else {
        Worker.run(s_arr, s_off, srcs.len, out_w, out_sb, n_tot, ng, rw, nt, 0, total_tiles);
    }
}

pub fn packBf16Host(srcs: anytype, k: usize, out_w: []u8, out_sb: []u16) void {
    var n_tot: usize = 0;
    var s_off: [11]usize = @splat(0);
    for (srcs, 0..) |s, i| {
        n_tot += s.n;
        s_off[i + 1] = n_tot;
    }
    const ng = k / 64;
    const total_tiles = n_tot / 32;
    const S = @TypeOf(srcs[0]);
    var s_arr: [10]S = undefined;
    for (srcs, 0..) |s, i| s_arr[i] = s;
    const Worker = struct {
        fn run(sa: [10]S, so: [11]usize, ns: usize, dw: []u8, dsb: []u16, nn: usize, kk: usize, n_g: usize, lo: usize, hi: usize) void {
            for (lo..hi) |tile| {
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
                        var lo_v: f32 = std.math.inf(f32);
                        var hi_v: f32 = -std.math.inf(f32);
                        for (0..64) |j| {
                            const v = bf16ToF32(std.mem.readInt(u16, src_bytes[row_off + j * 2 ..][0..2], .little));
                            vals[j] = v;
                            if (v < lo_v) lo_v = v;
                            if (v > hi_v) hi_v = v;
                        }
                        const span = hi_v - lo_v;
                        const s_bf = f32ToBf16(if (span > 0.0) span / 255.0 else 0.0);
                        const b_bf = f32ToBf16(lo_v);
                        const s_real = bf16ToF32(s_bf);
                        const b_real = bf16ToF32(b_bf);
                        const inv_s: f32 = if (s_real > 0.0) 1.0 / s_real else 0.0;
                        const sbi = (sb_g + col) * 2;
                        dsb[sbi] = s_bf;
                        dsb[sbi + 1] = b_bf;
                        const dst = tile_dst + col * 64;
                        for (0..64) |j| dw[dst + j] = @intFromFloat(std.math.clamp(@round((vals[j] - b_real) * inv_s), 0.0, 255.0));
                    }
                }
            }
        }
    };
    const nworkers = @min(@as(usize, 16), std.Thread.getCpuCount() catch 1, @max(@as(usize, 1), total_tiles / 8));
    if (nworkers > 1) {
        const per = (total_tiles + nworkers - 1) / nworkers;
        var threads: [16]?std.Thread = @splat(null);
        for (1..nworkers) |wi| {
            const lo = wi * per;
            const hi = @min(total_tiles, lo + per);
            if (lo < hi) threads[wi] = std.Thread.spawn(.{}, Worker.run, .{ s_arr, s_off, srcs.len, out_w, out_sb, n_tot, k, ng, lo, hi }) catch null;
        }
        Worker.run(s_arr, s_off, srcs.len, out_w, out_sb, n_tot, k, ng, 0, @min(total_tiles, per));
        for (1..nworkers) |wi| {
            if (threads[wi]) |t| t.join() else {
                const lo = wi * per;
                const hi = @min(total_tiles, lo + per);
                if (lo < hi) Worker.run(s_arr, s_off, srcs.len, out_w, out_sb, n_tot, k, ng, lo, hi);
            }
        }
    } else {
        Worker.run(s_arr, s_off, srcs.len, out_w, out_sb, n_tot, k, ng, 0, total_tiles);
    }
}

test "metal_nax_q8: host mlx8 tile packing preserves every word, scale, and bias across concat sources" {
    const k: usize = 128;
    const n0: usize = 32;
    const n1: usize = 32;
    const rw = k / 4;
    const ng = k / 64;
    var w0: [n0 * rw]u32 = undefined;
    var w1: [n1 * rw]u32 = undefined;
    var s0: [n0 * ng]u16 = undefined;
    var b0: [n0 * ng]u16 = undefined;
    var s1: [n1 * ng]u16 = undefined;
    var b1: [n1 * ng]u16 = undefined;
    for (0..n0) |r| {
        for (0..rw) |c| w0[r * rw + c] = @intCast(0x10000 + r * 256 + c);
        for (0..ng) |g| {
            s0[r * ng + g] = @intCast(0x3F80 + r + g);
            b0[r * ng + g] = @intCast(0x3E00 + r + g);
        }
    }
    for (0..n1) |r| {
        for (0..rw) |c| w1[r * rw + c] = @intCast(0x20000 + r * 256 + c);
        for (0..ng) |g| {
            s1[r * ng + g] = @intCast(0x4000 + r + g);
            b1[r * ng + g] = @intCast(0x3C00 + r + g);
        }
    }
    const Src = struct { w: [*]const u32, s: [*]const u16, b: [*]const u16, n: usize };
    const srcs = [_]Src{
        .{ .w = &w0, .s = &s0, .b = &b0, .n = n0 },
        .{ .w = &w1, .s = &s1, .b = &b1, .n = n1 },
    };
    var out_w: [(n0 + n1) * rw]u32 = undefined;
    var out_sb: [ng * (n0 + n1) * 2]u16 = undefined;
    packMlx8Host(&srcs, k, 32, &out_w, &out_sb);
    // Check tile 0 (src 0, row 5, group 1) and tile 1 (src 1, row 7, group 0)
    try std.testing.expectEqual(w0[5 * rw + 16 + 3], out_w[(0 * ng + 1) * 32 * 16 + 5 * 16 + 3]);
    try std.testing.expectEqual(s0[5 * ng + 1], out_sb[(1 * 64 + 5) * 2]);
    try std.testing.expectEqual(b0[5 * ng + 1], out_sb[(1 * 64 + 5) * 2 + 1]);
    try std.testing.expectEqual(w1[7 * rw + 9], out_w[(1 * ng + 0) * 32 * 16 + 7 * 16 + 9]);
    try std.testing.expectEqual(s1[7 * ng + 0], out_sb[(0 * 64 + 32 + 7) * 2]);
    try std.testing.expectEqual(b1[7 * ng + 0], out_sb[(0 * 64 + 32 + 7) * 2 + 1]);
}

test "metal_nax_q8: host bf16 affine-8 quantization round-trips within half-step error" {
    const k: usize = 64;
    const n: usize = 32;
    var raw: [n * k * 2]u8 = undefined;
    for (0..n) |r| {
        for (0..k) |j| {
            const val: f32 = (@as(f32, @floatFromInt(j)) - 32.0) * 0.05 + @as(f32, @floatFromInt(r)) * 0.01;
            std.mem.writeInt(u16, raw[(r * k + j) * 2 ..][0..2], f32ToBf16(val), .little);
        }
    }
    const Src = struct { bytes: []const u8, n: usize };
    var out_w: [n * k]u8 = undefined;
    var out_sb: [n * 2]u16 = undefined;
    packBf16Host(&[_]Src{.{ .bytes = &raw, .n = n }}, k, &out_w, &out_sb);
    const sc = bf16ToF32(out_sb[5 * 2]);
    const bi = bf16ToF32(out_sb[5 * 2 + 1]);
    for (0..k) |j| {
        const expected = bf16ToF32(std.mem.readInt(u16, raw[(5 * k + j) * 2 ..][0..2], .little));
        const deq = @as(f32, @floatFromInt(out_w[5 * 64 + j])) * sc + bi;
        try std.testing.expect(@abs(expected - deq) <= 0.02);
    }
}
