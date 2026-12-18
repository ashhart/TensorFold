//! Opt-in release dense MXFP4 (1x32 UE8M0) and head FP8/MXFP4 quantization and packing helpers.
const std = @import("std");
const env = @import("sys").environment;
const bf16Widen = @import("named.zig").bf16Widen;

pub const HeadMode = enum(u8) { bf16 = 0, fp8 = 1, mxfp4 = 2 };
pub const DenseMode = enum(u8) { off = 0, shared = 1, attn = 2, all = 3, ultra = 4 };

pub const QuantPair = struct { w: []align(16) u8, s: []align(16) u8 };

pub fn parseHeadMode(raw: ?[]const u8) !HeadMode {
    return @fromBackingInt(@intCast(try env.value(u8, "TF_DSV41_HEAD_FP8", raw, 0)));
}

pub fn headMode() !HeadMode {
    return @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_HEAD_FP8", 0)));
}

pub fn parseDenseMode(raw: ?[]const u8) !DenseMode {
    return @fromBackingInt(@intCast(try env.value(u8, "TF_DSV41_DENSE_MXFP4", raw, 0)));
}

pub fn denseMode() !DenseMode {
    return @fromBackingInt(@intCast(try env.read(u8, "TF_DSV41_DENSE_MXFP4", 0)));
}

pub fn shouldDenseMxfp4For(mode: DenseMode, base: []const u8, rows: usize, cols: usize) bool {
    if (mode == .off or rows < 64 or cols < 256 or rows % 32 != 0 or cols % 32 != 0) return false;
    const is_shared = std.mem.indexOf(u8, base, ".moe.shared.") != null;
    if (mode == .shared) return is_shared;
    const is_big_attn = std.mem.endsWith(u8, base, ".attn.wo_b") or
        std.mem.endsWith(u8, base, ".attn.wq_b") or
        std.mem.indexOf(u8, base, ".attn.wo_a.") != null;
    if (mode == .attn) return is_shared or is_big_attn;
    const is_other = std.mem.endsWith(u8, base, ".attn.wq_a") or
        std.mem.endsWith(u8, base, ".attn.wkv") or
        std.mem.eql(u8, base, "dspark.main_proj");
    if (mode == .ultra) {
        const is_ultra = std.mem.endsWith(u8, base, ".engram.wkv") or
            std.mem.endsWith(u8, base, ".attn.ix_wq_b");
        return is_shared or is_big_attn or is_other or is_ultra;
    }
    return is_shared or is_big_attn or is_other;
}

pub fn shouldDenseMxfp4(base: []const u8, rows: usize, cols: usize) !bool {
    return shouldDenseMxfp4For(try denseMode(), base, rows, cols);
}

pub const e4m3_lut: [256]f32 = blk_lut: {
    @setEvalBranchQuota(65536);
    var t: [256]f32 = undefined;
    for (0..256) |b_idx| {
        const sign: f32 = if ((b_idx & 0x80) != 0) -1.0 else 1.0;
        const exp: i32 = @intCast((b_idx >> 3) & 0xF);
        const man: f32 = @floatFromInt(b_idx & 0x7);
        const val: f32 = if (exp == 0)
            (man / 8.0) * @as(f32, 0x1p-6)
        else if (exp == 15 and (b_idx & 0x7) == 7)
            0.0
        else
            (1.0 + man / 8.0) * @as(f32, @bitCast(@as(u32, @intCast(exp + 120)) << 23));
        t[b_idx] = sign * val;
    }
    break :blk_lut t;
};

pub inline fn ue8m0ToF32(b: u8) f32 {
    if (b == 0) return @bitCast(@as(u32, 0x00400000));
    if (b >= 255) return @bitCast(@as(u32, 0x7F000000));
    return @bitCast(@as(u32, b) << 23);
}

pub inline fn f32ToE4M3(x: f32) u8 {
    const sign: u8 = if (x < 0.0) 0x80 else 0;
    const a: f32 = @abs(x);
    if (!(a > 0.0)) return 0;
    if (a >= 448.0) return sign | 0x7E;
    if (a < 0.0009765625) return 0;
    if (a < 0.015625) {
        const q: u32 = @intFromFloat(@round(a * 512.0));
        if (q == 0) return 0;
        if (q >= 8) return sign | 0x08;
        return sign | @as(u8, @intCast(q));
    }
    const u: u32 = @bitCast(a);
    const fe: i32 = @intCast((u >> 23) & 0xFF);
    const fm: u32 = u & 0x7FFFFF;
    const rounded = fm + 0x7FFFF + ((fm >> 20) & 1);
    var man: u32 = rounded >> 20;
    var exp: i32 = fe - 120;
    if (man >= 8) {
        man = 0;
        exp += 1;
    }
    if (exp > 15 or (exp == 15 and man >= 7)) {
        exp = 15;
        man = 6;
    }
    return sign | (@as(u8, @intCast(exp)) << 3) | @as(u8, @intCast(man));
}

pub inline fn f32ToE2M1(x: f32, val_out: *f32) u8 {
    const a: f32 = @abs(x);
    var code: u8 = undefined;
    var mag: f32 = undefined;
    if (a < 0.25) {
        val_out.* = 0.0;
        return 0;
    } else if (a < 0.75) {
        code = 1;
        mag = 0.5;
    } else if (a < 1.25) {
        code = 2;
        mag = 1.0;
    } else if (a < 1.75) {
        code = 3;
        mag = 1.5;
    } else if (a < 2.5) {
        code = 4;
        mag = 2.0;
    } else if (a < 3.5) {
        code = 5;
        mag = 3.0;
    } else if (a < 5.0) {
        code = 6;
        mag = 4.0;
    } else {
        code = 7;
        mag = 6.0;
    }
    if (x < 0.0) {
        val_out.* = -mag;
        return code | 8;
    }
    val_out.* = mag;
    return code;
}

fn packGroupMxfp4(vals: *const [32]f32, amax: f32, ds_slot: *u8, dw_dst: *[16]u8) void {
    if (!(amax > 0.0)) {
        ds_slot.* = 127;
        @memset(dw_dst, 0);
        return;
    }
    const e0: i32 = @max(-125, @min(125, @as(i32, @intFromFloat(@ceil(@log2(amax / 6.0))))));
    var best_err: f32 = std.math.inf(f32);
    var best_e: i32 = e0;
    var q_best: [32]u8 = undefined;
    var q_cur: [32]u8 = undefined;
    for ([_]i32{ e0 - 1, e0 }) |cand_e| {
        const e = @max(-126, @min(126, cand_e));
        const sc = ue8m0ToF32(@intCast(e + 127));
        const inv = ue8m0ToF32(@intCast(127 - e));
        var se: f32 = 0.0;
        for (0..32) |k| {
            var qv: f32 = undefined;
            q_cur[k] = f32ToE2M1(vals[k] * inv, &qv);
            const d = vals[k] - qv * sc;
            se += d * d;
        }
        if (se < best_err) {
            best_err = se;
            best_e = e;
            q_best = q_cur;
        }
    }
    ds_slot.* = @intCast(best_e + 127);
    for (0..16) |k| dw_dst[k] = q_best[2 * k] | (q_best[2 * k + 1] << 4);
}

pub fn quantBf16ToFp8Block(gpa: std.mem.Allocator, src: []const u8, rows: usize, cols: usize) !QuantPair {
    const w_out = try gpa.alignedAlloc(u8, .@"16", rows * cols);
    errdefer gpa.free(w_out);
    const br = rows / 32;
    const bc = cols / 32;
    const s_out = try gpa.alignedAlloc(u8, .@"16", br * bc);
    errdefer gpa.free(s_out);

    const Ctx = struct {
        src: []const u8,
        w: []u8,
        s: []u8,
        rows: usize,
        cols: usize,
        br: usize,
        bc: usize,
        fn run(ctx: @This(), tid: usize, nt: usize) void {
            const lo = ctx.br * tid / nt;
            const hi = ctx.br * (tid + 1) / nt;
            var vals: [32 * 32]f32 = undefined;
            for (lo..hi) |rblk| {
                for (0..ctx.bc) |cblk| {
                    var amax: f32 = 0.0;
                    for (0..32) |dr| {
                        const r = rblk * 32 + dr;
                        const row_off = (r * ctx.cols + cblk * 32) * 2;
                        for (0..32) |dc| {
                            const h = std.mem.readInt(u16, ctx.src[row_off + dc * 2 ..][0..2], .little);
                            const v = bf16Widen(h);
                            vals[dr * 32 + dc] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                    }
                    var sb: u8 = 127;
                    var inv: f32 = 1.0;
                    if (amax > 0.0) {
                        const ef = @ceil(@log2(amax / 448.0));
                        const ei: i32 = @max(-126, @min(126, @as(i32, @intFromFloat(ef))));
                        sb = @intCast(ei + 127);
                        inv = ue8m0ToF32(@intCast(127 - ei));
                    }
                    ctx.s[rblk * ctx.bc + cblk] = sb;
                    for (0..32) |dr| {
                        const r = rblk * 32 + dr;
                        const dst = ctx.w[r * ctx.cols + cblk * 32 ..][0..32];
                        for (0..32) |dc| dst[dc] = f32ToE4M3(vals[dr * 32 + dc] * inv);
                    }
                }
            }
        }
    };
    const ctx: Ctx = .{ .src = src, .w = w_out, .s = s_out, .rows = rows, .cols = cols, .br = br, .bc = bc };
    const nt: usize = @min(@as(usize, 16), @max(@as(usize, 1), br / 16));
    var threads: [16]?std.Thread = @splat(null);
    for (1..nt) |ti| threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{ ctx, ti, nt }) catch null;
    ctx.run(0, nt);
    for (1..nt) |ti| {
        if (threads[ti]) |t| t.join() else ctx.run(ti, nt);
    }
    return .{ .w = w_out, .s = s_out };
}

pub fn quantFp8BlockToMxfp4(gpa: std.mem.Allocator, src_w: []const u8, src_s: []const u8, rows: usize, cols: usize) !QuantPair {
    const groups = cols / 32;
    const w_out = try gpa.alignedAlloc(u8, .@"16", rows * (cols / 2));
    errdefer gpa.free(w_out);
    const s_out = try gpa.alignedAlloc(u8, .@"16", rows * groups);
    errdefer gpa.free(s_out);

    const Ctx = struct {
        sw: []const u8,
        ss: []const u8,
        dw: []u8,
        ds: []u8,
        rows: usize,
        cols: usize,
        groups: usize,
        fn run(ctx: @This(), tid: usize, nt: usize) void {
            const lo = ctx.rows * tid / nt;
            const hi = ctx.rows * (tid + 1) / nt;
            var vals: [32]f32 = undefined;
            for (lo..hi) |r| {
                const s_row = (r / 32) * ctx.groups;
                for (0..ctx.groups) |g| {
                    const sb = ue8m0ToF32(ctx.ss[s_row + g]);
                    const in_row = ctx.sw[r * ctx.cols + g * 32 ..][0..32];
                    var amax: f32 = 0.0;
                    for (0..32) |k| {
                        const v = e4m3_lut[in_row[k]] * sb;
                        vals[k] = v;
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                    packGroupMxfp4(&vals, amax, &ctx.ds[r * ctx.groups + g], ctx.dw[r * (ctx.cols / 2) + g * 16 ..][0..16]);
                }
            }
        }
    };
    const ctx: Ctx = .{ .sw = src_w, .ss = src_s, .dw = w_out, .ds = s_out, .rows = rows, .cols = cols, .groups = groups };
    const nt: usize = @min(@as(usize, 16), @max(@as(usize, 1), rows / 64));
    var threads: [16]?std.Thread = @splat(null);
    for (1..nt) |ti| threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{ ctx, ti, nt }) catch null;
    ctx.run(0, nt);
    for (1..nt) |ti| {
        if (threads[ti]) |t| t.join() else ctx.run(ti, nt);
    }
    return .{ .w = w_out, .s = s_out };
}

pub fn quantBf16ToMxfp4(gpa: std.mem.Allocator, src: []const u8, rows: usize, cols: usize) !QuantPair {
    const groups = cols / 32;
    const w_out = try gpa.alignedAlloc(u8, .@"16", rows * (cols / 2));
    errdefer gpa.free(w_out);
    const s_out = try gpa.alignedAlloc(u8, .@"16", rows * groups);
    errdefer gpa.free(s_out);

    const Ctx = struct {
        src: []const u8,
        dw: []u8,
        ds: []u8,
        rows: usize,
        cols: usize,
        groups: usize,
        fn run(ctx: @This(), tid: usize, nt: usize) void {
            const lo = ctx.rows * tid / nt;
            const hi = ctx.rows * (tid + 1) / nt;
            var vals: [32]f32 = undefined;
            for (lo..hi) |r| {
                const row_byte = r * ctx.cols * 2;
                for (0..ctx.groups) |g| {
                    var amax: f32 = 0.0;
                    const g_byte = row_byte + g * 64;
                    for (0..32) |k| {
                        const h = std.mem.readInt(u16, ctx.src[g_byte + k * 2 ..][0..2], .little);
                        const v = bf16Widen(h);
                        vals[k] = v;
                        const av = @abs(v);
                        if (av > amax) amax = av;
                    }
                    packGroupMxfp4(&vals, amax, &ctx.ds[r * ctx.groups + g], ctx.dw[r * (ctx.cols / 2) + g * 16 ..][0..16]);
                }
            }
        }
    };
    const ctx: Ctx = .{ .src = src, .dw = w_out, .ds = s_out, .rows = rows, .cols = cols, .groups = groups };
    const nt: usize = @min(@as(usize, 16), @max(@as(usize, 1), rows / 64));
    var threads: [16]?std.Thread = @splat(null);
    for (1..nt) |ti| threads[ti] = std.Thread.spawn(.{}, Ctx.run, .{ ctx, ti, nt }) catch null;
    ctx.run(0, nt);
    for (1..nt) |ti| {
        if (threads[ti]) |t| t.join() else ctx.run(ti, nt);
    }
    return .{ .w = w_out, .s = s_out };
}
