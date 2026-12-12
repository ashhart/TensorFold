//! Multi-threaded BF16 -> MXFP8/NVFP4 projection encoder for CUDA Flash Next loads.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const projection = @import("cuda_projection.zig");

pub const Mode = enum { bf16, mxfp8, nvfp4 };

pub fn parseMode(raw: ?[]const u8) error{InvalidEnvironment}!Mode {
    const s = raw orelse return .bf16;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "bf16")) return .bf16;
    if (std.mem.eql(u8, t, "mxfp8")) return .mxfp8;
    if (std.mem.eql(u8, t, "nvfp4")) return .nvfp4;
    return error.InvalidEnvironment;
}

inline fn readBf16(raw: []const u8, idx: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)) << 16);
}

/// Encode scalar `u` to 4-bit E2M1 code (bit3 = sign, bits[2:0] = nearest in {0, 0.5, 1, 1.5, 2, 3, 4, 6}).
pub inline fn encodeE2m1Nibble(u: f32) u8 {
    if (!std.math.isFinite(u) or u == 0.0) return 0;
    const sign: u8 = if (u < 0.0) 8 else 0;
    const a: f32 = @abs(u);
    const mag: u8 = if (a < 0.25)
        0
    else if (a < 0.75)
        1
    else if (a < 1.25)
        2
    else if (a < 1.75)
        3
    else if (a < 2.5)
        4
    else if (a < 3.5)
        5
    else if (a < 5.0)
        6
    else
        7;
    if (mag == 0) return 0;
    return sign | mag;
}

pub const Nvfp4Encoded = struct {
    codes: []u8,
    scales: []u8,
    global_scale: f32,

    pub fn deinit(self: *Nvfp4Encoded, gpa: std.mem.Allocator) void {
        gpa.free(self.codes);
        gpa.free(self.scales);
        self.* = undefined;
    }
};

pub fn maxAbsSlice(raw_bf16: []const u8, r0: usize, r1: usize, k: usize, out_max: *f32) void {
    var m: f32 = 0.0;
    for (r0..r1) |r| {
        const base = r * k;
        for (0..k) |j| {
            const v = readBf16(raw_bf16, base + j);
            if (std.math.isFinite(v)) m = @max(m, @abs(v));
        }
    }
    out_max.* = m;
}

pub fn encodeNvfp4Slice(raw_bf16: []const u8, r0: usize, r1: usize, k: usize, global_scale: f32, codes: []u8, scales: []u8) void {
    const groups = k / 16;
    const half_k = k / 2;
    const denom = 6.0 * global_scale;
    for (r0..r1) |r| {
        const row_base = r * k;
        const c_row = codes[r * half_k ..][0..half_k];
        const s_row = scales[r * groups ..][0..groups];
        for (0..groups) |g| {
            var v: [16]f32 = undefined;
            var gmax: f32 = 0.0;
            for (0..16) |m| {
                const raw = readBf16(raw_bf16, row_base + g * 16 + m);
                const fv = if (std.math.isFinite(raw)) raw else 0.0;
                v[m] = fv;
                gmax = @max(gmax, @abs(fv));
            }
            const s_raw: f32 = if (gmax > 0.0 and denom > 0.0) gmax / denom else 0.0;
            const sb: u8 = core.exlr8.codec.e4m3FromF32(s_raw);
            const s_eff: f32 = core.exlr8.codec.e4m3Value(sb) * global_scale;
            const inv: f32 = if (s_eff > 0.0 and std.math.isFinite(s_eff)) 1.0 / s_eff else 0.0;
            s_row[g] = sb;
            for (0..8) |p| {
                const n0 = encodeE2m1Nibble(v[2 * p] * inv);
                const n1 = encodeE2m1Nibble(v[2 * p + 1] * inv);
                c_row[g * 8 + p] = n0 | (n1 << 4);
            }
        }
    }
}

/// Multi-threaded BF16 `[n, k]` -> NVFP4 encoder (`codes` `[n, k/2]`, `scales` `[n, k/16]`, `global_scale`).
pub fn encodeNvfp4(gpa: std.mem.Allocator, raw_bf16: []const u8, n: usize, k: usize) !Nvfp4Encoded {
    if (n == 0 or k == 0 or k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, n * (k / 2));
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 16));
    errdefer gpa.free(scales);

    const max_threads: usize = 8;
    const cpu_n = @min(max_threads, std.Thread.getCpuCount() catch 1);
    const workers: usize = if (n >= 4096 and cpu_n > 1) cpu_n else 1;

    var max_abs: f32 = 0.0;
    if (workers == 1) {
        maxAbsSlice(raw_bf16, 0, n, k, &max_abs);
    } else {
        var partials: [max_threads]f32 = @splat(0.0);
        var threads: [max_threads]std.Thread = undefined;
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        const chunk = (n + workers - 1) / workers;
        for (0..workers) |wi| {
            const r0 = wi * chunk;
            if (r0 >= n) break;
            const r1 = @min(n, r0 + chunk);
            threads[spawned] = try std.Thread.spawn(.{}, maxAbsSlice, .{ raw_bf16, r0, r1, k, &partials[spawned] });
            spawned += 1;
        }
        for (threads[0..spawned]) |th| th.join();
        for (partials[0..spawned]) |p| max_abs = @max(max_abs, p);
    }

    const global_scale: f32 = if (max_abs > 0.0 and std.math.isFinite(max_abs)) max_abs / (448.0 * 6.0) else 1.0;

    if (workers == 1) {
        encodeNvfp4Slice(raw_bf16, 0, n, k, global_scale, codes, scales);
    } else {
        var threads: [max_threads]std.Thread = undefined;
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        const chunk = (n + workers - 1) / workers;
        for (0..workers) |wi| {
            const r0 = wi * chunk;
            if (r0 >= n) break;
            const r1 = @min(n, r0 + chunk);
            threads[spawned] = try std.Thread.spawn(.{}, encodeNvfp4Slice, .{ raw_bf16, r0, r1, k, global_scale, codes, scales });
            spawned += 1;
        }
        for (threads[0..spawned]) |th| th.join();
    }

    return .{ .codes = codes, .scales = scales, .global_scale = global_scale };
}

pub const Mxfp8Encoded = struct {
    codes: []u8,
    scales: []u8,

    pub fn deinit(self: *Mxfp8Encoded, gpa: std.mem.Allocator) void {
        gpa.free(self.codes);
        gpa.free(self.scales);
        self.* = undefined;
    }
};

const mxfp8_top_code: f32 = 448.0;
const mxfp8_group: usize = 32;

fn mxfp8ExponentFor(top: f32) i32 {
    if (!(top > 0) or !std.math.isFinite(top)) return 0;
    var e: i32 = @intFromFloat(@ceil(@log2(top / mxfp8_top_code)));
    while (std.math.ldexp(top, -e) > mxfp8_top_code) e += 1;
    while (e > -126 and std.math.ldexp(top, -(e - 1)) <= mxfp8_top_code) e -= 1;
    return std.math.clamp(e, -126, 127);
}

pub fn encodeMxfp8Slice(raw_bf16: []const u8, r0: usize, r1: usize, k: usize, codes: []u8, scales: []u8) void {
    const g_per_row = k / mxfp8_group;
    for (r0..r1) |r| {
        for (0..g_per_row) |rg| {
            const g = r * g_per_row + rg;
            const base = g * mxfp8_group;
            var top: f32 = 0.0;
            for (0..mxfp8_group) |i| top = @max(top, @abs(readBf16(raw_bf16, base + i)));
            const e = mxfp8ExponentFor(top);
            scales[g] = @intCast(127 + e);
            for (0..mxfp8_group) |i| {
                codes[base + i] = core.exlr8.codec.e4m3FromF32(std.math.ldexp(readBf16(raw_bf16, base + i), -e));
            }
        }
    }
}

/// Multi-threaded BF16 `[n, k]` -> MXFP8 encoder matching `cuda_mtp_mxfp8.encode` byte-for-byte.
pub fn encodeMxfp8(gpa: std.mem.Allocator, raw_bf16: []const u8, n: usize, k: usize) !Mxfp8Encoded {
    if (n == 0 or k == 0 or k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, n * k);
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / mxfp8_group));
    errdefer gpa.free(scales);

    const max_threads: usize = 8;
    const cpu_n = @min(max_threads, std.Thread.getCpuCount() catch 1);
    const workers: usize = if (n >= 4096 and cpu_n > 1) cpu_n else 1;

    if (workers == 1) {
        encodeMxfp8Slice(raw_bf16, 0, n, k, codes, scales);
    } else {
        var threads: [max_threads]std.Thread = undefined;
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        const chunk = (n + workers - 1) / workers;
        for (0..workers) |wi| {
            const r0 = wi * chunk;
            if (r0 >= n) break;
            const r1 = @min(n, r0 + chunk);
            threads[spawned] = try std.Thread.spawn(.{}, encodeMxfp8Slice, .{ raw_bf16, r0, r1, k, codes, scales });
            spawned += 1;
        }
        for (threads[0..spawned]) |th| th.join();
    }

    return .{ .codes = codes, .scales = scales };
}

/// Encode and upload a quantized `Projection` for DFlash2 draft logits (`null` when `mode == .bf16`).
pub fn buildProjection(
    gpa: std.mem.Allocator,
    driver: *const cuda.Driver,
    mode: Mode,
    raw_bf16: []const u8,
    n: usize,
    k: usize,
) !?projection.Projection {
    switch (mode) {
        .bf16 => return null,
        .mxfp8 => {
            var enc = try encodeMxfp8(gpa, raw_bf16, n, k);
            defer enc.deinit(gpa);
            const p = try projection.mxfp8(
                gpa,
                driver,
                .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = enc.codes },
                .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / mxfp8_group, 1, 1, 1 }, .bytes = enc.scales },
            );
            const mib = @as(f64, @floatFromInt(p.w.len + p.s.len)) / (1024.0 * 1024.0);
            std.log.info("flashnext: encoded MXFP8 projection ({d}x{d}, {d:.1} MiB VRAM)", .{ n, k, mib });
            return p;
        },
        .nvfp4 => {
            var enc = try encodeNvfp4(gpa, raw_bf16, n, k);
            defer enc.deinit(gpa);
            const p = try projection.nvfp4(
                gpa,
                driver,
                .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = enc.codes },
                .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k / 16, 1, 1, 1 }, .bytes = enc.scales },
                enc.global_scale,
            );
            const mib = @as(f64, @floatFromInt(p.w.len + p.s.len)) / (1024.0 * 1024.0);
            std.log.info("flashnext: encoded NVFP4 projection ({d}x{d}, {d:.1} MiB VRAM, gs={e:.4})", .{ n, k, mib, enc.global_scale });
            return p;
        },
    }
}
