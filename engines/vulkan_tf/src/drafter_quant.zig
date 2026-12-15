//! Host-side Q4 (group 64) and QK4 quantizers for the drafter linear weights, row ranges on worker threads.
const drafter = @import("drafter.zig");
const kpack = @import("kernels_pack.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const Qk4WorkerCtx = drafter.Qk4WorkerCtx;
const QuantQ4 = drafter.QuantQ4;
const QuantWorkerCtx = drafter.QuantWorkerCtx;
const bf16ToF32 = drafter.bf16ToF32;
const f32ToBf16 = drafter.f32ToBf16;
const readTensorValF32 = drafter.readTensorValF32;

fn validateTensor(t: st.Tensor, n: u32, k: u32, group: u32) !void {
    if (n == 0 or k == 0 or k % group != 0 or t.rank != 2 or t.shape[0] != n or t.shape[1] != k)
        return error.InvalidTensorShape;
    const element_bytes: usize = switch (t.dtype) {
        .f32 => 4,
        .bf16, .f16 => 2,
        else => return error.UnsupportedDType,
    };
    const elements = std.math.mul(usize, n, k) catch return error.InvalidTensorShape;
    const bytes = std.math.mul(usize, elements, element_bytes) catch return error.InvalidTensorShape;
    if (t.bytes.len != bytes) return error.InvalidTensorShape;
}

pub fn quantRowsRange(ctx: QuantWorkerCtx) void {
    const k = ctx.k;
    const groups = k / 64;
    const words_per_row = k / 8;
    for (ctx.row_start..ctx.row_end) |r| {
        const w_row = ctx.words[r * words_per_row ..][0..words_per_row];
        const s_row = ctx.scales[r * groups ..][0..groups];
        const b_row = ctx.biases[r * groups ..][0..groups];
        for (0..groups) |g| {
            var vals: [64]f32 = undefined;
            var w_min: f32 = std.math.inf(f32);
            var w_max: f32 = -std.math.inf(f32);
            const base = r * k + g * 64;
            for (0..64) |j| {
                const v = readTensorValF32(ctx.src, base + j);
                vals[j] = v;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }
            const scale_bf = f32ToBf16((w_max - w_min) / 15.0);
            const bias_bf = f32ToBf16(w_min);
            const scale = bf16ToF32(scale_bf);
            const bias = bf16ToF32(bias_bf);
            const inv_scale: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
            s_row[g] = scale_bf;
            b_row[g] = bias_bf;

            for (0..8) |wi| {
                var packed_w: u32 = 0;
                for (0..8) |ni| {
                    const v = vals[wi * 8 + ni];
                    const q: u32 = if (inv_scale > 0.0)
                        @intFromFloat(@round(std.math.clamp((v - bias) * inv_scale, 0.0, 15.0)))
                    else
                        0;
                    packed_w |= (q & 0xF) << @intCast(ni * 4);
                }
                w_row[g * 8 + wi] = packed_w;
            }
        }
    }
}

pub fn quantizeTensorToQ4G64(a: std.mem.Allocator, t: st.Tensor, n: u32, k: u32) !QuantQ4 {
    try validateTensor(t, n, k, 64);
    const nu: usize = n;
    const ku: usize = k;
    const groups = ku / 64;
    const words_per_row = ku / 8;

    const words = try a.alloc(u32, nu * words_per_row);
    errdefer a.free(words);
    const scales = try a.alloc(u16, nu * groups);
    errdefer a.free(scales);
    const biases = try a.alloc(u16, nu * groups);
    errdefer a.free(biases);

    const n_threads: usize = if (nu >= 512) 4 else 1;
    if (n_threads == 1) {
        quantRowsRange(.{ .src = t, .words = words, .scales = scales, .biases = biases, .k = ku, .row_start = 0, .row_end = nu });
        return .{ .words = words, .scales = scales, .biases = biases };
    }

    var threads: [4]?std.Thread = @splat(null);
    const chunk = (nu + n_threads - 1) / n_threads;
    for (0..n_threads) |ti| {
        const rs = ti * chunk;
        if (rs >= nu) break;
        const re = @min(nu, rs + chunk);
        const wctx = QuantWorkerCtx{ .src = t, .words = words, .scales = scales, .biases = biases, .k = ku, .row_start = rs, .row_end = re };
        threads[ti] = std.Thread.spawn(.{}, quantRowsRange, .{wctx}) catch blk: {
            quantRowsRange(wctx);
            break :blk null;
        };
    }
    for (threads) |th_opt| {
        if (th_opt) |th| th.join();
    }
    return .{ .words = words, .scales = scales, .biases = biases };
}

pub fn quantQk4RowsRange(ctx: Qk4WorkerCtx) void {
    const k = ctx.k;
    const n_tiles = k / kpack.QK4_TILE_ELEMS;
    const tile_bytes: usize = kpack.QK4_TILE_BYTES;
    for (ctx.row_start..ctx.row_end) |r| {
        for (0..n_tiles) |t| {
            const tile_dst = ctx.dst[(r * n_tiles + t) * tile_bytes ..][0..tile_bytes];
            for (0..4) |sub| {
                var vals: [64]f32 = undefined;
                var w_min: f32 = std.math.inf(f32);
                var w_max: f32 = -std.math.inf(f32);
                const base = r * k + t * 256 + sub * 64;
                for (0..64) |j| {
                    const v = readTensorValF32(ctx.src, base + j);
                    vals[j] = v;
                    if (v < w_min) w_min = v;
                    if (v > w_max) w_max = v;
                }
                const sc_clamped = std.math.clamp((w_max - w_min) / 15.0, 0.0, 65504.0);
                const bi_clamped = std.math.clamp(w_min, -65504.0, 65504.0);
                const sc_h: f16 = @floatCast(sc_clamped);
                const bi_h: f16 = @floatCast(bi_clamped);
                const sc: f32 = @floatCast(sc_h);
                const bi: f32 = @floatCast(bi_h);
                const inv_sc: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
                std.mem.writeInt(u32, tile_dst[sub * 4 ..][0..4], hdr, .little);

                for (0..8) |wi| {
                    var packed_w: u32 = 0;
                    for (0..8) |ni| {
                        const v = vals[wi * 8 + ni];
                        const q: u32 = if (inv_sc > 0.0)
                            @intFromFloat(@round(std.math.clamp((v - bi) * inv_sc, 0.0, 15.0)))
                        else
                            0;
                        packed_w |= (q & 0xF) << @intCast(ni * 4);
                    }
                    const pay_off = kpack.QK4_HEADER_BYTES + (sub * 8 + wi) * 4;
                    std.mem.writeInt(u32, tile_dst[pay_off..][0..4], packed_w, .little);
                }
            }
        }
    }
}

pub fn quantizeTensorToQk4(a: std.mem.Allocator, t: st.Tensor, n: u32, k: u32) ![]u8 {
    try validateTensor(t, n, k, kpack.QK4_TILE_ELEMS);
    const nu: usize = n;
    const ku: usize = k;
    const dst = try a.alloc(u8, kpack.qk4ByteSize(nu, ku));
    errdefer a.free(dst);

    const cpus = std.Thread.getCpuCount() catch 4;
    const n_threads: usize = if (nu >= 256) @min(@max(cpus, 1), 16) else 1;
    if (n_threads == 1) {
        quantQk4RowsRange(.{ .src = t, .dst = dst, .k = ku, .row_start = 0, .row_end = nu });
        return dst;
    }

    var threads: [16]?std.Thread = @splat(null);
    const chunk = (nu + n_threads - 1) / n_threads;
    for (0..n_threads) |ti| {
        const rs = ti * chunk;
        if (rs >= nu) break;
        const re = @min(nu, rs + chunk);
        const wctx = Qk4WorkerCtx{ .src = t, .dst = dst, .k = ku, .row_start = rs, .row_end = re };
        threads[ti] = std.Thread.spawn(.{}, quantQk4RowsRange, .{wctx}) catch blk: {
            quantQk4RowsRange(wctx);
            break :blk null;
        };
    }
    for (threads) |th_opt| {
        if (th_opt) |th| th.join();
    }
    return dst;
}
