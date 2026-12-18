//! Contract suite for Qwen4 Metal 4 fused EXL3 prefill Hadamard+NAX kernels (p32/p64 x mcg/mul1/8bpw/2.5bpw).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
const Bucket = extern struct { expert: u32, offset: u32, count: u32, pad: u32 = 0 };
const ExpertDesc = extern struct {
    trellis: u64,
    su: u64 = 0,
    sv: u64 = 0,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32 = 0,
    sv_signs: u32 = 0,
    has_bias: u32 = 0,
    reserved: u32 = 1,
};

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const FusedControl = enum { production, bad_fp16_sums, bad_8bpw_shuffle, bad_2p5bpw_shift };
const p32_shapes = [_]spec.Shape{.{ .rows = 32, .n = 128, .k = 512 }};
const p64_shapes = [_]spec.Shape{.{ .rows = 50, .n = 128, .k = 512 }};

fn mul1Half(pat: u16) f16 {
    const x: u32 = @as(u32, pat) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const s: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1EEE))));
    const b: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xC931))));
    return @floatCast(@mulAdd(f32, @floatFromInt(h), s, b));
}

fn mcgHalf(pat: u16) f16 {
    const x: u32 = ((@as(u32, pat) *% 0xCBAC1FED) & 0x8FFF8FFF) ^ 0x3B603B60;
    const h0: f16 = @bitCast(@as(u16, @truncate(x)));
    const h1: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
    return h0 + h1;
}

fn mappedState(tile: []const u8, halves: u32, i: u32, cc: u32) u16 {
    const ring: u32 = 128 * halves;
    const m: u32 = (i & 7) >> 1;
    const n_sub: u32 = (i & 1) + 2 * ((i >> 3) & 1);
    const p: u32 = (4 * (cc & 7) + m) * 8 + 4 * (cc >> 3) + n_sub;
    const end: u32 = ((p + 1) * halves) >> 1;
    const start: u32 = (end + ring - 16) % ring;
    const wi: u32 = start >> 5;
    const off: u5 = @intCast(start & 31);
    const next: u32 = if (wi + 1 == 4 * halves) 0 else wi + 1;
    const lo: u32 = std.mem.readInt(u32, tile[4 * wi ..][0..4], .little);
    const hi: u32 = std.mem.readInt(u32, tile[4 * next ..][0..4], .little);
    const carry: u32 = if (off != 0) (hi >> @intCast(32 - @as(u6, off))) else 0;
    return @truncate(((lo << off) | carry) >> 16);
}

fn hadamard128(v: *[128]f32) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
}

const Exl3FusedCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    is_mcg: bool,
    bpw_mode: u8,
    is_p64: bool,
    control: FusedControl,
    shape: spec.Shape = p32_shapes[0],
    x_raw: std.ArrayList(u16) = .empty,
    x_rot: std.ArrayList(f16) = .empty,
    su_h: std.ArrayList(f16) = .empty,
    w_full: std.ArrayList(f16) = .empty,
    x_r: rig.Ref = undefined,
    trellis_r: rig.Ref = undefined,
    su_r: rig.Ref = undefined,
    desc_r: rig.Ref = undefined,
    bkts_r: rig.Ref = undefined,
    bp_r: rig.Ref = undefined,
    bc_r: rig.Ref = undefined,
    sg_r: rig.Ref = undefined,
    su_out_r: rig.Ref = undefined,

    fn deinit(c: *Exl3FusedCase) void {
        c.w_full.deinit(c.a);
        c.su_h.deinit(c.a);
        c.x_rot.deinit(c.a);
        c.x_raw.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *Exl3FusedCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const n = s.n;
        const k = s.k;
        const k_tiles = k / 16;
        const n_tiles = n / 16;
        const n_pairs = n_tiles / 2;
        const halves: u32 = switch (c.bpw_mode) {
            1 => 16,
            2 => 5,
            else => 8,
        };
        const tile_b: usize = switch (c.bpw_mode) {
            1 => 256,
            2 => 80,
            else => 128,
        };
        const trellis = try c.a.alloc(u8, k_tiles * n_tiles * tile_b);
        defer c.a.free(trellis);
        c.w_full.clearRetainingCapacity();
        try c.w_full.resize(c.a, k * n);
        for (0..n_pairs) |np| for (0..k_tiles) |kt| for (0..2) |hp| {
            const nt = np * 2 + hp;
            const off = np * k_tiles * (tile_b * 2) + kt * (tile_b * 2) + hp * tile_b;
            const tile = trellis[off..][0..tile_b];
            if (fill == .stress) {
                @memset(tile, 0);
            } else if (c.bpw_mode != 0) {
                for (tile, 0..) |*byte, bi| byte.* = @truncate((kt * 17 + nt * 31 + bi * 13 + 7) & 255);
            } else {
                const nib: u16 = @intCast((kt * 3 + nt * 5) & 15);
                const pat: u16 = nib * 0x1111;
                for (0..tile_b / 2) |wi| std.mem.writeInt(u16, tile[wi * 2 ..][0..2], pat, .little);
            }
            for (0..16) |ki| for (0..16) |ni| {
                const st = mappedState(tile, halves, @intCast(ki), @intCast(ni));
                c.w_full.items[(kt * 16 + ki) * n + (nt * 16 + ni)] = if (c.is_mcg) mcgHalf(st) else mul1Half(st);
            };
        };
        c.su_h.clearRetainingCapacity();
        try c.su_h.resize(c.a, k);
        for (c.su_h.items, 0..) |*v, idx| {
            v.* = if (fill == .stress or (idx & 1) == 0) @floatCast(@as(f32, 1.0)) else @floatCast(@as(f32, -1.0));
        }
        c.x_raw.clearRetainingCapacity();
        try c.x_raw.resize(c.a, rows * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            for (0..rows) |r| {
                // Constant blocks concentrate FWHT energy at kb+0 (+5792, +5792, -5792, -5700): exact FP32, bad FP16.
                @memset(c.x_raw.items[r * k ..][0..256], spec.toBf16(512.0));
                @memset(c.x_raw.items[r * k + 256 ..][0..128], spec.toBf16(-512.0));
                @memset(c.x_raw.items[r * k + 384 ..][0..128], spec.toBf16(-504.0));
            }
        } else {
            for (c.x_raw.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite) c.x_raw.items[0] = spec.toBf16(std.math.nan(f32));
        }
        c.x_rot.clearRetainingCapacity();
        try c.x_rot.resize(c.a, rows * k);
        for (0..rows) |r| {
            var kb: usize = 0;
            while (kb < k) : (kb += 128) {
                var blk_v: [128]f32 = undefined;
                for (0..128) |j| blk_v[j] = spec.fromBf16(c.x_raw.items[r * k + kb + j]) * @as(f32, @floatCast(c.su_h.items[kb + j]));
                hadamard128(&blk_v);
                for (0..128) |j| c.x_rot.items[r * k + kb + j] = @floatCast(blk_v[j] * 0.08838834764831845);
            }
        }
        const pairs = try c.a.alloc(u32, rows);
        defer c.a.free(pairs);
        for (pairs, 0..) |*p, i| p.* = @intCast(i);
        const bkts = [_]Bucket{.{ .expert = 0, .offset = 0, .count = @intCast(rows) }};
        const bc = [_]u32{1};
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_raw.items));
        c.trellis_r = try c.rig.input(trellis);
        c.su_r = try c.rig.input(std.mem.sliceAsBytes(c.su_h.items));
        const desc = [_]ExpertDesc{.{
            .trellis = c.trellis_r.buf.gpuAddress() + c.trellis_r.off,
            .su = c.su_r.buf.gpuAddress() + c.su_r.off,
            .tile_k_stride = tile_b * 2,
            .tile_n_stride = k_tiles * tile_b * 2,
            .halves = halves,
            .codebook = if (c.is_mcg) 1 else 2,
        }};
        c.desc_r = try c.rig.input(std.mem.sliceAsBytes(&desc));
        c.bkts_r = try c.rig.input(std.mem.sliceAsBytes(&bkts));
        c.bp_r = try c.rig.input(std.mem.sliceAsBytes(pairs));
        c.bc_r = try c.rig.input(std.mem.sliceAsBytes(&bc));
        c.sg_r = try c.rig.output(rows * n * 4);
        c.su_out_r = try c.rig.scratch(rows * n * 4);
        return true;
    }

    pub fn run(c: *Exl3FusedCase) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const nargs: NaxArgs = .{ .rows = @intCast(c.shape.rows), .hidden = @intCast(c.shape.k), .num_experts = 1, .top_k = 1, .moe_inter = @intCast(c.shape.n), .use_buckets = 1 };
        e.useResource(c.trellis_r.buf, mtl.ResourceUsage.read);
        e.useResource(c.su_r.buf, mtl.ResourceUsage.read);
        e.setPipeline(c.pipe);
        e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        e.setBuffer(c.desc_r.buf, c.desc_r.off, 1);
        e.setBuffer(c.desc_r.buf, c.desc_r.off, 2);
        e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 3);
        e.setBuffer(c.bp_r.buf, c.bp_r.off, 4);
        e.setBuffer(c.bc_r.buf, c.bc_r.off, 5);
        e.setBuffer(c.sg_r.buf, c.sg_r.off, 6);
        e.setBuffer(c.su_out_r.buf, c.su_out_r.off, 7);
        e.setBytes(std.mem.asBytes(&nargs), 8);
        e.dispatchGroups(.{ .width = (c.shape.n + 127) / 128, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *Exl3FusedCase) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Exl3FusedCase, want: []f64, mag: []f64) !void {
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_rot.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_full.items[kk * c.shape.n + j]);
                const p = xv * wv;
                sum += p;
                mg += @abs(p);
            }
            want[r * c.shape.n + j] = sum;
            mag[r * c.shape.n + j] = mg;
        };
    }

    pub fn simulate(c: *Exl3FusedCase, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const terms = try c.a.alloc(f64, c.shape.k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |j| {
            for (0..c.shape.k) |kk| {
                const xv: f64 = @floatCast(c.x_rot.items[r * c.shape.k + kk]);
                const wv: f64 = @floatCast(c.w_full.items[kk * c.shape.n + j]);
                terms[kk] = xv * wv;
            }
            out[r * c.shape.n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Exl3FusedCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Exl3FusedCase);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depthK,
                .ops = 8,
                .out = .f32,
                .served = if (c.is_p64) &p64_shapes else &p32_shapes,
                .sums = .{ .f16 = 50, .bf16 = 50, .exact = true },
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_fp16_sums => .sums,
                .bad_8bpw_shuffle, .bad_2p5bpw_shift => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [11]Exl3FusedCase = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        const Entry = struct { label: []const u8, fn_name: []const u8, is_mcg: bool, bpw_mode: u8, is_p64: bool, control: FusedControl };
        const entries = [_]Entry{
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p32_mcg production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mcg_fused", .is_mcg = true, .bpw_mode = 0, .is_p64 = false, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p32_mul1 production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1_fused", .is_mcg = false, .bpw_mode = 0, .is_p64 = false, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p32_mul1_8bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused", .is_mcg = false, .bpw_mode = 1, .is_p64 = false, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p32_mul1_2p5bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw_fused", .is_mcg = false, .bpw_mode = 2, .is_p64 = false, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p64_mcg production", .fn_name = "qwen4_moe_exl3_nax_gu_p64_mcg_fused", .is_mcg = true, .bpw_mode = 0, .is_p64 = true, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p64_mul1 production", .fn_name = "qwen4_moe_exl3_nax_gu_p64_mul1_fused", .is_mcg = false, .bpw_mode = 0, .is_p64 = true, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p64_mul1_8bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused", .is_mcg = false, .bpw_mode = 1, .is_p64 = true, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p64_mul1_2p5bpw production", .fn_name = "qwen4_moe_exl3_nax_gu_p64_mul1_2p5bpw_fused", .is_mcg = false, .bpw_mode = 2, .is_p64 = true, .control = .production },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p32_mul1 bad_fp16_sums", .fn_name = "qwen4_moe_exl3_nax_gu_p32_mul1_fused", .is_mcg = false, .bpw_mode = 0, .is_p64 = false, .control = .bad_fp16_sums },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p64_mul1_8bpw bad_8bpw_shuffle", .fn_name = "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused", .is_mcg = false, .bpw_mode = 1, .is_p64 = true, .control = .bad_8bpw_shuffle },
            .{ .label = "metal Qwen4 moe_exl3_nax_fused p64_mul1_2p5bpw bad_2p5bpw_shift", .fn_name = "qwen4_moe_exl3_nax_gu_p64_mul1_2p5bpw_fused", .is_mcg = false, .bpw_mode = 2, .is_p64 = true, .control = .bad_2p5bpw_shift },
        };
        const base = family.metal_exl3_nax.nax_source;
        for (entries) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = switch (item.control) {
                .production => try a.dupe(u8, base),
                .bad_fp16_sums => blk: {
                    const needle = "*(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "*(device float4*)out = float4(half4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]));");
                },
                .bad_8bpw_shuffle => blk: {
                    const needle = "const uint wm = simd_shuffle(v.w, wm_src);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "const uint wm = 0u;");
                },
                .bad_2p5bpw_shift => blk: {
                    const needle = "const uint mid = (u0 << 20) | (u1 >> 12);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "const uint mid = 0u;");
                },
            };
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.cases[s.made];
            c.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .pipe = pipe,
                .is_mcg = item.is_mcg,
                .bpw_mode = item.bpw_mode,
                .is_p64 = item.is_p64,
                .control = item.control,
            };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
