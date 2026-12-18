//! Contract suite for Qwen4 Metal 4 NAX uint8 dense, SwiGLU, HC up-mix, and N16 kernels.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;
const dense_mod = family.metal_nax_q8_dense;
const hc_mod = family.metal_nax_q8;

pub const Variant = enum { dense_n32_m8, dense_n32_m16, dense_n16_m8, dense_n16_m16, gu_swiglu_m8, gu_swiglu_m16, hc_up_m8, hc_up_m16 };
pub const Control = enum { production, bad_nan, bad_repeat, bad_shapes, bad_sums };

pub const ProdSpec = struct { name: [:0]const u8, variant: Variant, nsg: usize, threads: usize, tg_memory: usize };
pub const ControlSpec = struct { label: []const u8, variant: Variant, control: Control, fn_name: [:0]const u8, nsg: usize };

const dense_m8_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 64, .k = 512 }, .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 2, .n = 96, .k = 512 }, .{ .rows = 8, .n = 128, .k = 1024 } };
const dense_m16_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 512 }, .{ .rows = 9, .n = 96, .k = 512 }, .{ .rows = 13, .n = 64, .k = 1024 }, .{ .rows = 16, .n = 128, .k = 1024 }, .{ .rows = 20, .n = 96, .k = 1024 } };
const n16_m8_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 64, .k = 1024 }, .{ .rows = 1, .n = 64, .k = 1024 }, .{ .rows = 3, .n = 96, .k = 1024 }, .{ .rows = 8, .n = 128, .k = 1024 } };
const n16_m16_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 1024 }, .{ .rows = 9, .n = 96, .k = 1024 }, .{ .rows = 13, .n = 64, .k = 1024 }, .{ .rows = 16, .n = 128, .k = 1024 }, .{ .rows = 21, .n = 128, .k = 1024 } };
const swiglu_m8_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 64, .k = 512 }, .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 3, .n = 96, .k = 512 }, .{ .rows = 8, .n = 128, .k = 512 } };
const swiglu_m16_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 512 }, .{ .rows = 9, .n = 96, .k = 512 }, .{ .rows = 13, .n = 64, .k = 512 }, .{ .rows = 16, .n = 128, .k = 512 }, .{ .rows = 20, .n = 128, .k = 512 } };
const hc_m8_shapes = [_]spec.Shape{ .{ .rows = 5, .n = 64, .k = 256 }, .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 3, .n = 96, .k = 256 }, .{ .rows = 8, .n = 128, .k = 256 } };
const hc_m16_shapes = [_]spec.Shape{ .{ .rows = 8, .n = 64, .k = 256 }, .{ .rows = 9, .n = 96, .k = 256 }, .{ .rows = 13, .n = 64, .k = 256 }, .{ .rows = 16, .n = 128, .k = 256 }, .{ .rows = 20, .n = 128, .k = 256 } };

/// All 18 exported kernels in `metal_nax_q8_dense.metal`, used for both Gate 5 limits and Gates 1-4.
pub const prod_specs = [_]ProdSpec{
    .{ .name = "tf_nax_u8_m8_s1", .variant = .dense_n32_m8, .nsg = 1, .threads = 32, .tg_memory = 256 },
    .{ .name = "tf_nax_u8_m8_s2", .variant = .dense_n32_m8, .nsg = 2, .threads = 64, .tg_memory = 1280 },
    .{ .name = "tf_nax_u8_m8_s4", .variant = .dense_n32_m8, .nsg = 4, .threads = 128, .tg_memory = 3328 },
    .{ .name = "tf_nax_u8_m8_s8", .variant = .dense_n32_m8, .nsg = 8, .threads = 256, .tg_memory = 7424 },
    .{ .name = "tf_nax_u8_m16_s1", .variant = .dense_n32_m16, .nsg = 1, .threads = 32, .tg_memory = 256 },
    .{ .name = "tf_nax_u8_m16_s2", .variant = .dense_n32_m16, .nsg = 2, .threads = 64, .tg_memory = 2304 },
    .{ .name = "tf_nax_u8_m16_s4", .variant = .dense_n32_m16, .nsg = 4, .threads = 128, .tg_memory = 6400 },
    .{ .name = "tf_nax_u8_m16_s8", .variant = .dense_n32_m16, .nsg = 8, .threads = 256, .tg_memory = 14592 },
    .{ .name = "tf_nax_u8_gu_swiglu_m8_s2", .variant = .gu_swiglu_m8, .nsg = 2, .threads = 64, .tg_memory = 2304 },
    .{ .name = "tf_nax_u8_gu_swiglu_m8_s4", .variant = .gu_swiglu_m8, .nsg = 4, .threads = 128, .tg_memory = 6400 },
    .{ .name = "tf_nax_u8_gu_swiglu_m16_s2", .variant = .gu_swiglu_m16, .nsg = 2, .threads = 64, .tg_memory = 4352 },
    .{ .name = "tf_nax_u8_gu_swiglu_m16_s4", .variant = .gu_swiglu_m16, .nsg = 4, .threads = 128, .tg_memory = 12544 },
    .{ .name = "tf_nax_u8_hc_upmix_128_m8", .variant = .hc_up_m8, .nsg = 8, .threads = 256, .tg_memory = 2304 },
    .{ .name = "tf_nax_u8_hc_upmix_128_m16", .variant = .hc_up_m16, .nsg = 8, .threads = 256, .tg_memory = 4352 },
    .{ .name = "tf_nax_u8_n16_m8_s8", .variant = .dense_n16_m8, .nsg = 8, .threads = 256, .tg_memory = 4352 },
    .{ .name = "tf_nax_u8_n16_m8_s16", .variant = .dense_n16_m8, .nsg = 16, .threads = 512, .tg_memory = 8448 },
    .{ .name = "tf_nax_u8_n16_m16_s8", .variant = .dense_n16_m16, .nsg = 8, .threads = 256, .tg_memory = 8448 },
    .{ .name = "tf_nax_u8_n16_m16_s16", .variant = .dense_n16_m16, .nsg = 16, .threads = 512, .tg_memory = 16640 },
};

/// Planted fault controls exercising Gates 1-4 against real dense shader source.
pub const control_entries = [_]ControlSpec{
    .{ .label = "metal Qwen4 nax_q8_dense tf_nax_u8_m8_s2 bad_nan", .variant = .dense_n32_m8, .control = .bad_nan, .fn_name = "tf_nax_u8_m8_s2", .nsg = 2 },
    .{ .label = "metal Qwen4 nax_q8_dense tf_nax_u8_m8_s2 bad_repeat", .variant = .dense_n32_m8, .control = .bad_repeat, .fn_name = "tf_nax_u8_m8_s2", .nsg = 2 },
    .{ .label = "metal Qwen4 nax_q8_dense tf_nax_u8_m8_s2 bad_shapes", .variant = .dense_n32_m8, .control = .bad_shapes, .fn_name = "tf_nax_u8_m8_s2", .nsg = 2 },
    .{ .label = "metal Qwen4 nax_q8_dense tf_nax_u8_m8_s2 bad_sums", .variant = .dense_n32_m8, .control = .bad_sums, .fn_name = "tf_nax_u8_m8_s2", .nsg = 2 },
};

fn depthK(s: spec.Shape) usize {
    return s.k;
}

fn replaceMust(a: std.mem.Allocator, text: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, text, old) == null) return error.Qwen4ContractSourceChanged;
    return std.mem.replaceOwned(u8, a, text, old, new);
}

pub fn sourceFor(a: std.mem.Allocator, control: Control) ![]u8 {
    const base = dense_mod.source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => blk: {
            const s1 = try replaceMust(a, base, "yrow[j]       = bfloat(C[j]);", "yrow[j]       = isnan(C[j]) ? bfloat(0.0f) : bfloat(C[j]);");
            defer a.free(s1);
            break :blk try replaceMust(a, s1, "yrow[16u + j] = bfloat(C[4 + j]);", "yrow[16u + j] = isnan(C[4 + j]) ? bfloat(0.0f) : bfloat(C[4 + j]);");
        },
        .bad_repeat => replaceMust(a, base, "if (sgi == 0u && mb < m_lim) {", "if (tgid.x == 0u && tgid.y == 0u && sgi == 0u && lane == 0u) X[0] = bfloat(float(X[0]) + 1.0f);\n        if (sgi == 0u && mb < m_lim) {"),
        .bad_shapes => replaceMust(a, base, "if (sgi == 0u && mb < m_lim) {", "if (sgi == 0u && mb + 1u < m_lim) {"),
        .bad_sums => replaceMust(a, base, "C[j]     = fma(s0, P[j],     fma(b0, xs0, C[j]));", "C[j]     = float(bfloat(fma(s0, P[j],     fma(b0, xs0, C[j]))));"),
    };
}

/// Gate 5 launch-resource qualification kept distinct from numerical gate registration.
pub fn limits(device: mtl.Device, only: ?[]const u8) !usize {
    if (!hc_mod.available(device)) return 0;
    const lib = try mtl.Library.fromSource(device, dense_mod.source, dense_mod.compileOptions(mtl));
    defer lib.deinit();
    const cap = mtl.objc.msg(usize, device.id, "maxThreadgroupMemoryLength", .{});
    var problems: usize = 0;
    for (prod_specs) |lim| {
        if (only) |needle| if (std.mem.indexOf(u8, lim.name, needle) == null) continue;
        const p = mtl.Pipeline.init(device, lib, lim.name, false) catch |err| {
            std.debug.print("FAIL limits here {s}: pipeline error ({t})\n", .{ lim.name, err });
            problems += 1;
            continue;
        };
        defer p.deinit();
        const tg = rig.tgMemory(p);
        const bad = p.simdWidth() != 32 or p.maxThreads() < lim.threads or tg > lim.tg_memory or lim.tg_memory > cap or tg > cap;
        if (bad) problems += 1;
        std.debug.print("{s} limits here {s}: simd {d}, {d} threads (max {d}), {d} tg bytes (decl {d}, cap {d})\n", .{ if (bad) "FAIL" else "PASS", lim.name, p.simdWidth(), lim.threads, p.maxThreads(), tg, lim.tg_memory, cap });
    }
    return problems;
}

fn packTileHost(a: std.mem.Allocator, q: []const u8, scales: []const u16, biases: []const u16, n: usize, k: usize, n_tile: usize, words_out: *std.ArrayList(u8), sb_out: *std.ArrayList(u16)) !void {
    const ng = k / 64;
    const n_tiles = n / n_tile;
    const tile_bytes = n_tile * 64;
    words_out.clearRetainingCapacity();
    sb_out.clearRetainingCapacity();
    try words_out.resize(a, n * k);
    try sb_out.resize(a, ng * n * 2);
    for (0..n_tiles) |ti| {
        const base_r = ti * n_tile;
        for (0..ng) |gi| {
            const dst_t = (ti * ng + gi) * tile_bytes;
            const sb_g = gi * n + base_r;
            for (0..n_tile) |c| {
                const row = base_r + c;
                @memcpy(words_out.items[dst_t + c * 64 ..][0..64], q[row * k + gi * 64 ..][0..64]);
                sb_out.items[(sb_g + c) * 2] = scales[row * ng + gi];
                sb_out.items[(sb_g + c) * 2 + 1] = biases[row * ng + gi];
            }
        }
    }
}

pub fn weightRows(v: Variant, n: usize) usize {
    return switch (v) {
        .gu_swiglu_m8, .gu_swiglu_m16 => n * 2,
        .hc_up_m8, .hc_up_m16 => n * 4,
        else => n,
    };
}

pub fn shapeFits(v: Variant, nsg: usize, s: spec.Shape) bool {
    if (s.rows == 0 or s.n == 0 or s.k == 0 or (s.k % 64) != 0) return false;
    return switch (v) {
        .dense_n32_m8, .dense_n16_m8, .gu_swiglu_m8 => s.rows <= 8 and (s.n % 32) == 0 and s.k >= nsg * 64,
        .dense_n32_m16, .dense_n16_m16, .gu_swiglu_m16 => (s.n % 32) == 0 and s.k >= nsg * 64,
        .hc_up_m8 => s.rows <= 8 and (s.n % 16) == 0 and s.k == 256,
        .hc_up_m16 => (s.n % 16) == 0 and s.k == 256,
    };
}

pub fn fillHostFixture(v: Variant, s: spec.Shape, fill: g.Fill, seed: u64, x: []u16, normed: []u16, q: []u8, scales: []u16, biases: []u16) void {
    const is_hc = v == .hc_up_m8 or v == .hc_up_m16;
    const is_gu = v == .gu_swiglu_m8 or v == .gu_swiglu_m16;
    const w_rows = weightRows(v, s.n);
    const ng = s.k / 64;
    if (fill == .stress) {
        @memset(x, spec.toBf16(0.0));
        @memset(q, 1);
        @memset(scales, spec.toBf16(1.0));
        @memset(biases, spec.toBf16(0.0));
        if (is_hc) @memset(normed, spec.toBf16(1.0));
        for (0..s.rows) |r| {
            const row = x[r * s.k ..][0..s.k];
            row[0] = spec.toBf16(32768.0);
            if (is_hc) {
                row[32] = spec.toBf16(-2.0);
                row[64] = spec.toBf16(-2.0);
                row[96] = spec.toBf16(-2.0);
                row[s.k - 32] = spec.toBf16(-32768.0);
            } else {
                row[32] = spec.toBf16(-4.0);
                row[64] = spec.toBf16(-4.0);
                row[128] = spec.toBf16(-32768.0);
                row[256] = spec.toBf16(2.0);
            }
        }
        return;
    }
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (x) |*e| e.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    for (q) |*e| e.* = rng.int(u8);
    for (scales) |*e| e.* = spec.toBf16(0.005 + rng.float(f32) * 0.015);
    for (biases) |*e| e.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    if (is_hc) for (normed) |*e| {
        e.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    };
    if (fill != .nonfinite) return;
    // Use strictly non-zero same-sign scales/biases so +inf/-inf propagate without 0*inf ambiguity.
    for (q, 0..) |*e, idx| e.* = @intCast(1 + (idx % 7));
    for (0..w_rows) |wr| {
        const neg_up = is_gu and wr >= s.n and ((wr & 1) == 1);
        const sc: f32 = if (neg_up) -0.125 else 0.125;
        const bi: f32 = if (neg_up) -0.0625 else 0.0625;
        for (0..ng) |gi| {
            scales[wr * ng + gi] = spec.toBf16(sc);
            biases[wr * ng + gi] = spec.toBf16(bi);
        }
    }
    const nan = spec.toBf16(std.math.nan(f32));
    const pinf = spec.toBf16(std.math.inf(f32));
    const ninf = spec.toBf16(-std.math.inf(f32));
    if (is_hc) {
        if (s.rows > 0) x[1] = nan;
        if (s.rows > 1) @memset(normed[s.n * 4 ..][0 .. s.n * 4], pinf);
        if (s.rows > 2) @memset(normed[2 * s.n * 4 ..][0 .. s.n * 4], ninf);
        if (s.rows > 3) {
            x[3 * s.k + 0] = pinf;
            x[3 * s.k + 64] = ninf;
        }
    } else {
        if (s.rows > 0) x[1] = nan;
        if (s.rows > 1) x[s.k + 2] = pinf;
        if (s.rows > 2) x[2 * s.k + 3] = ninf;
        if (s.rows > 3) {
            x[3 * s.k + 0] = pinf;
            x[3 * s.k + 64] = ninf;
        }
    }
}

pub fn evalHost(a: std.mem.Allocator, v: Variant, s: spec.Shape, x: []const u16, normed: []const u16, q: []const u8, scales: []const u16, biases: []const u16, acc: ?spec.Accum, order: rows_mod.Order, out: []f64, mag: ?[]f64) !void {
    const ng = s.k / 64;
    const terms = try a.alloc(f64, s.k);
    defer a.free(terms);
    const terms2 = try a.alloc(f64, s.k);
    defer a.free(terms2);
    switch (v) {
        .dense_n32_m8, .dense_n32_m16, .dense_n16_m8, .dense_n16_m16 => {
            for (0..s.rows) |r| for (0..s.n) |col| {
                var sum: f64 = 0;
                var mg: f64 = 0;
                for (0..s.k) |kk| {
                    const gi = kk / 64;
                    const xv: f64 = spec.fromBf16(x[r * s.k + kk]);
                    const sc: f64 = spec.fromBf16(scales[col * ng + gi]);
                    const bi: f64 = spec.fromBf16(biases[col * ng + gi]);
                    const term = xv * (@as(f64, @floatFromInt(q[col * s.k + kk])) * sc + bi);
                    terms[kk] = term;
                    sum += term;
                    mg += @abs(term);
                }
                out[r * s.n + col] = if (acc) |ac| rows_mod.sumIn(ac, order, terms) else sum;
                if (mag) |m| m[r * s.n + col] = mg;
            };
        },
        .gu_swiglu_m8, .gu_swiglu_m16 => {
            for (0..s.rows) |r| for (0..s.n) |col| {
                var gs: f64 = 0;
                var us: f64 = 0;
                var mg: f64 = 0;
                for (0..s.k) |kk| {
                    const gi = kk / 64;
                    const xv: f64 = spec.fromBf16(x[r * s.k + kk]);
                    const g_w = @as(f64, @floatFromInt(q[col * s.k + kk])) * spec.fromBf16(scales[col * ng + gi]) + spec.fromBf16(biases[col * ng + gi]);
                    const u_row = s.n + col;
                    const u_w = @as(f64, @floatFromInt(q[u_row * s.k + kk])) * spec.fromBf16(scales[u_row * ng + gi]) + spec.fromBf16(biases[u_row * ng + gi]);
                    terms[kk] = xv * g_w;
                    terms2[kk] = xv * u_w;
                    gs += terms[kk];
                    us += terms2[kk];
                    mg += @abs(terms[kk]) + @abs(terms2[kk]);
                }
                const gf = if (acc) |ac| rows_mod.sumIn(ac, order, terms) else gs;
                const uf = if (acc) |ac| rows_mod.sumIn(ac, order, terms2) else us;
                const gb: f64 = spec.fromBf16(spec.toBf16(@floatCast(gf)));
                const ub: f64 = spec.fromBf16(spec.toBf16(@floatCast(uf)));
                out[r * s.n + col] = (gb / (1.0 + @exp(-gb))) * ub;
                if (mag) |m| m[r * s.n + col] = mg;
            };
        },
        .hc_up_m8, .hc_up_m16 => {
            for (0..s.rows) |r| for (0..s.n) |h| {
                var acc_h: f64 = 0;
                var mg: f64 = 0;
                for (0..4) |st| {
                    const wr = st * s.n + h;
                    var dot: f64 = 0;
                    for (0..s.k) |kk| {
                        const gi = kk / 64;
                        const xv: f64 = spec.fromBf16(x[r * s.k + kk]);
                        const wv = @as(f64, @floatFromInt(q[wr * s.k + kk])) * spec.fromBf16(scales[wr * ng + gi]) + spec.fromBf16(biases[wr * ng + gi]);
                        terms[kk] = xv * wv;
                        dot += terms[kk];
                        mg += @abs(terms[kk]);
                    }
                    const uf = if (acc) |ac| rows_mod.sumIn(ac, order, terms) else dot;
                    const u: f64 = spec.fromBf16(spec.toBf16(@floatCast(uf)));
                    const sig: f64 = spec.fromBf16(spec.toBf16(@floatCast(1.0 / (1.0 + @exp(-u)))));
                    const nv: f64 = spec.fromBf16(normed[r * 4 * s.n + st * s.n + h]);
                    const term: f64 = spec.fromBf16(spec.toBf16(@floatCast(sig * nv)));
                    acc_h += term;
                }
                out[r * s.n + h] = acc_h * 0.25;
                if (mag) |m| m[r * s.n + h] = mg;
            };
        },
    }
}

const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    variant: Variant,
    control: Control,
    nsg: usize,
    shape: spec.Shape = dense_m8_shapes[0],
    x_host: std.ArrayList(u16) = .empty,
    normed_host: std.ArrayList(u16) = .empty,
    q_host: std.ArrayList(u8) = .empty,
    s_host: std.ArrayList(u16) = .empty,
    b_host: std.ArrayList(u16) = .empty,
    w_packed: std.ArrayList(u8) = .empty,
    sb_packed: std.ArrayList(u16) = .empty,
    x_ref: rig.Ref = undefined,
    w_ref: rig.Ref = undefined,
    sb_ref: rig.Ref = undefined,
    normed_ref: rig.Ref = undefined,
    y_ref: rig.Ref = undefined,

    fn deinit(c: *Case) void {
        c.sb_packed.deinit(c.a);
        c.w_packed.deinit(c.a);
        c.b_host.deinit(c.a);
        c.s_host.deinit(c.a);
        c.q_host.deinit(c.a);
        c.normed_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (!shapeFits(c.variant, c.nsg, s)) return false;
        c.rig.reset();
        c.shape = s;
        const w_rows = weightRows(c.variant, s.n);
        const ng = s.k / 64;
        const is_hc = c.variant == .hc_up_m8 or c.variant == .hc_up_m16;
        c.x_host.clearRetainingCapacity();
        c.q_host.clearRetainingCapacity();
        c.s_host.clearRetainingCapacity();
        c.b_host.clearRetainingCapacity();
        c.normed_host.clearRetainingCapacity();
        try c.x_host.resize(c.a, s.rows * s.k);
        try c.q_host.resize(c.a, w_rows * s.k);
        try c.s_host.resize(c.a, w_rows * ng);
        try c.b_host.resize(c.a, w_rows * ng);
        if (is_hc) try c.normed_host.resize(c.a, s.rows * 4 * s.n);
        fillHostFixture(c.variant, s, fill, seed, c.x_host.items, c.normed_host.items, c.q_host.items, c.s_host.items, c.b_host.items);
        try packTileHost(c.a, c.q_host.items, c.s_host.items, c.b_host.items, w_rows, s.k, if (is_hc) 16 else 32, &c.w_packed, &c.sb_packed);
        c.x_ref = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.w_ref = try c.rig.input(c.w_packed.items);
        c.sb_ref = try c.rig.input(std.mem.sliceAsBytes(c.sb_packed.items));
        if (is_hc) c.normed_ref = try c.rig.input(std.mem.sliceAsBytes(c.normed_host.items));
        c.y_ref = try c.rig.output(s.rows * s.n * 2);
        return true;
    }

    pub fn run(c: *Case) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        e.setPipeline(c.pipe);
        e.setBuffer(c.x_ref.buf, c.x_ref.off, 0);
        e.setBuffer(c.w_ref.buf, c.w_ref.off, 1);
        e.setBuffer(c.sb_ref.buf, c.sb_ref.off, 2);
        const rows_g: usize = switch (c.variant) {
            .dense_n32_m8, .dense_n16_m8, .gu_swiglu_m8, .hc_up_m8 => 1,
            else => (c.shape.rows + 15) / 16,
        };
        if (c.variant == .hc_up_m8 or c.variant == .hc_up_m16) {
            const args: dense_mod.HcUpArgs = .{ .m = @intCast(c.shape.rows), .hidden = @intCast(c.shape.n), .streams = 4, .k = @intCast(c.shape.k), .m_ext = @intCast(c.shape.rows) };
            e.setBuffer(c.normed_ref.buf, c.normed_ref.off, 3);
            e.setBuffer(c.y_ref.buf, c.y_ref.off, 4);
            e.setBytes(std.mem.asBytes(&args), 5);
            e.dispatchGroups(.{ .width = c.shape.n / 16, .height = rows_g, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            const args: dense_mod.DenseArgs = .{ .m = @intCast(c.shape.rows), .n = @intCast(weightRows(c.variant, c.shape.n)), .k = @intCast(c.shape.k), .y_stride = @intCast(c.shape.n), .m_ext = @intCast(c.shape.rows) };
            e.setBuffer(c.y_ref.buf, c.y_ref.off, 3);
            e.setBytes(std.mem.asBytes(&args), 4);
            const tile_n: usize = if (c.variant == .dense_n16_m8 or c.variant == .dense_n16_m16) 16 else 32;
            e.dispatchGroups(.{ .width = c.shape.n / tile_n, .height = rows_g, .depth = 1 }, .{ .width = 32 * c.nsg, .height = 1, .depth = 1 });
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *Case) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        try evalHost(c.a, c.variant, c.shape, c.x_host.items, c.normed_host.items, c.q_host.items, c.s_host.items, c.b_host.items, null, .sequential, want, mag);
    }

    pub fn simulate(c: *Case, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        try evalHost(c.a, c.variant, c.shape, c.x_host.items, c.normed_host.items, c.q_host.items, c.s_host.items, c.b_host.items, acc, order, out, null);
    }

    fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = g.hooks(Case);
        const is_hc = c.variant == .hc_up_m8 or c.variant == .hc_up_m16;
        const is_gu = c.variant == .gu_swiglu_m8 or c.variant == .gu_swiglu_m16;
        const is_m8 = c.variant == .dense_n32_m8 or c.variant == .dense_n16_m8 or c.variant == .gu_swiglu_m8 or c.variant == .hc_up_m8;
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depthK,
                .ops = if (is_gu or is_hc) 8 else 2,
                .mids = if (is_hc) 3 else if (is_gu) 2 else 0,
                .out = .bf16,
                .tiles = .{ .{ .size = if (is_m8) 8 else 16, .step = 1, .min = 1 }, .{ .size = if (is_hc) 16 else 32, .step = if (is_hc) 16 else 32, .min = if (is_hc) 16 else 32 }, if (is_hc) .{} else .{ .size = c.nsg * 64, .step = 64, .min = c.nsg * 64 } },
                .served = switch (c.variant) {
                    .dense_n32_m8 => &dense_m8_shapes,
                    .dense_n32_m16 => &dense_m16_shapes,
                    .dense_n16_m8 => &n16_m8_shapes,
                    .dense_n16_m16 => &n16_m16_shapes,
                    .gu_swiglu_m8 => &swiglu_m8_shapes,
                    .gu_swiglu_m16 => &swiglu_m16_shapes,
                    .hc_up_m8 => &hc_m8_shapes,
                    .hc_up_m16 => &hc_m16_shapes,
                },
            },
            .ctx = c,
            .vt = &vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_repeat => .repeat,
                .bad_shapes => .shapes,
                .bad_sums => .sums,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [prod_specs.len + control_entries.len]Case = undefined,
    made: usize = 0,
    labels: [prod_specs.len][]u8 = undefined,
    labels_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!hc_mod.available(device)) return s;
        const opts = dense_mod.compileOptions(mtl);
        const prod_lib = try mtl.Library.fromSource(device, dense_mod.source, opts);
        defer prod_lib.deinit();
        for (prod_specs) |item| {
            const label = try std.fmt.allocPrint(a, "metal Qwen4 nax_q8_dense {s}", .{item.name});
            if (only) |needle| if (std.mem.indexOf(u8, label, needle) == null) {
                a.free(label);
                continue;
            };
            s.labels[s.labels_made] = label;
            s.labels_made += 1;
            const pipe = try mtl.Pipeline.init(device, prod_lib, item.name, false);
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = .production, .nsg = item.nsg };
            s.made += 1;
            try out.append(a, c.kernel(label));
        }
        for (control_entries) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try sourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, opts);
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = item.control, .nsg = item.nsg };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        for (s.labels[0..s.labels_made]) |lbl| s.a.free(lbl);
        s.a.destroy(s);
    }
};
