//! Contract suite for Qwen4 Metal 4 NAX INT8 EXL3 dense & MoE prefill kernels (int8_exl3_prefill.metal) + red controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const moe_mod = @import("metal_qwen4_nax_exl3_i8_moe.zig");

const g = ct.gates;
const spec = ct.spec;
const DenseArgs = family.metal_int8_prefill.DenseArgs;

pub const hscale: f64 = 0.08838834764831845;
pub const Control = enum { production, bad_nan, bad_shapes };

const dense_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 256, .k = 1024 },
    .{ .rows = 65, .n = 256, .k = 1024 },
};

pub fn depthZero(_: spec.Shape) usize {
    return 0;
}

pub fn mul1Half(pat: u16) f16 {
    const x: u32 = @as(u32, pat) *% 0x83DCD12D;
    const h: u32 = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const s: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1EEE))));
    const b: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xC931))));
    return @floatCast(@mulAdd(f32, @floatFromInt(h), s, b));
}

pub fn mappedState(tile: []const u8, halves: u32, i: u32, cc: u32) u16 {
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

pub fn hadamard128(v: *[128]f64) void {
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

pub fn fillTile(tile: []u8, _: u32, salt: usize) void {
    for (tile, 0..) |*byte, bi| byte.* = @truncate((salt * 17 + bi * 13 + 7) & 255);
}

fn sourceFor(a: std.mem.Allocator, is_moe: bool, control: Control) ![]u8 {
    const base = family.metal_int8_prefill.source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => blk: {
            if (is_moe) {
                const n1 = "const bool rbg = (badg[0] | badg[1] | badg[2] | badg[3]) != 0u || !isfinite(rmg);";
                const n2 = "const bool rbu = (badu[0] | badu[1] | badu[2] | badu[3]) != 0u || !isfinite(rmu);";
                if (std.mem.indexOf(u8, base, n1) == null or std.mem.indexOf(u8, base, n2) == null) return error.Qwen4ContractSourceChanged;
                const s1 = try std.mem.replaceOwned(u8, a, base, n1, "const bool rbg = false;");
                defer a.free(s1);
                break :blk try std.mem.replaceOwned(u8, a, s1, n2, "const bool rbu = false;");
            }
            const needle = "if (row_bad) {";
            if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
            break :blk try std.mem.replaceOwned(u8, a, base, needle, "if (false) {");
        },
        .bad_shapes => blk: {
            const needle = if (is_moe)
                "float4(float(acc[4 * g]), float(acc[4 * g + 1]), float(acc[4 * g + 2]), float(acc[4 * g + 3])) * sc;"
            else
                "*(device bfloat4*)(OUT + ulong(row) * a.n + n) = bfloat4(bfloat(o.x), bfloat(o.y), bfloat(o.z), bfloat(o.w));";
            if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
            const rep = if (is_moe)
                "float4(float(acc[4 * g]), float(acc[4 * g + 1]), float(acc[4 * g + 2]), float(acc[4 * g + 3])) * (sc * 0.5f);"
            else
                "*(device bfloat4*)(OUT + ulong(row) * a.n + n) = bfloat4(bfloat(o.x + 2.0f), bfloat(o.y), bfloat(o.z), bfloat(o.w));";
            break :blk try std.mem.replaceOwned(u8, a, base, needle, rep);
        },
    };
}

const DenseCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    p_dec: mtl.Pipeline,
    p_rot: mtl.Pipeline,
    p_mm: mtl.Pipeline,
    halves: u16,
    control: Control,
    shape: spec.Shape = dense_shapes[0],
    x_host: std.ArrayList(u16) = .empty,
    su_host: std.ArrayList(f16) = .empty,
    sv_host: std.ArrayList(f16) = .empty,
    w_full: std.ArrayList(f64) = .empty,
    tr_r: rig.Ref = undefined,
    su_r: rig.Ref = undefined,
    sv_r: rig.Ref = undefined,
    x_r: rig.Ref = undefined,
    w8_r: rig.Ref = undefined,
    xq_r: rig.Ref = undefined,
    xs_r: rig.Ref = undefined,
    y_r: rig.Ref = undefined,

    fn deinit(c: *DenseCase) void {
        c.w_full.deinit(c.a);
        c.sv_host.deinit(c.a);
        c.su_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.rig.deinit();
        c.p_mm.deinit();
        c.p_rot.deinit();
        c.p_dec.deinit();
    }

    pub fn prepare(c: *DenseCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k < 1024 or s.k % 1024 != 0 or s.n < 128 or s.n % 128 != 0) return false;
        c.rig.reset();
        c.shape = s;
        const rows, const k, const n = .{ s.rows, s.k, s.n };
        const kt_n = k / 16;
        const nt_n = n / 16;
        const tile_b: usize = @as(usize, c.halves) * 16;
        const trellis = try c.a.alloc(u8, kt_n * nt_n * tile_b);
        defer c.a.free(trellis);
        try c.w_full.resize(c.a, k * n);
        for (0..kt_n) |kt| for (0..nt_n) |nt| {
            const tile = trellis[(kt * nt_n + nt) * tile_b ..][0..tile_b];
            fillTile(tile, c.halves, kt * 19 + nt * 31);
            for (0..16) |ki| for (0..16) |ni| {
                const st = mappedState(tile, c.halves, @intCast(ki), @intCast(ni));
                c.w_full.items[(kt * 16 + ki) * n + (nt * 16 + ni)] = @floatCast(mul1Half(st));
            };
        };
        try c.su_host.resize(c.a, k);
        try c.sv_host.resize(c.a, n);
        for (c.su_host.items, 0..) |*v, i| v.* = if ((i & 1) == 0) @floatCast(@as(f32, 1.0)) else @floatCast(@as(f32, -1.0));
        for (c.sv_host.items, 0..) |*v, i| v.* = if ((i & 3) == 0) @floatCast(@as(f32, -1.0)) else @floatCast(@as(f32, 1.0));
        try c.x_host.resize(c.a, rows * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (c.x_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
        if (fill == .nonfinite) {
            c.x_host.items[0] = spec.toBf16(std.math.nan(f32));
            if (rows > 1) c.x_host.items[k + 7] = spec.toBf16(std.math.inf(f32));
        }
        c.tr_r = try c.rig.input(trellis);
        c.su_r = try c.rig.input(std.mem.sliceAsBytes(c.su_host.items));
        c.sv_r = try c.rig.input(std.mem.sliceAsBytes(c.sv_host.items));
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.w8_r = try c.rig.scratch(n * k);
        c.xq_r = try c.rig.scratch(rows * k);
        c.xs_r = try c.rig.scratch(rows * 4);
        c.y_r = try c.rig.output(rows * n * 2);
        return true;
    }

    pub fn run(c: *DenseCase) !void {
        const rows, const k, const n = .{ c.shape.rows, c.shape.k, c.shape.n };
        const tile_b: u64 = @as(u64, c.halves) * 16;
        const args: DenseArgs = .{
            .k = @intCast(k),
            .n = @intCast(n),
            .rows = @intCast(rows),
            .halves = c.halves,
            .su_signs = 0,
            .sv_signs = 0,
            .has_bias = 0,
            .out_f32 = 0,
            .tile_k_stride = @as(u64, n / 16) * tile_b,
            .tile_n_stride = tile_b,
        };
        const pass = c.rig.begin();
        const e = pass.e;
        e.setPipeline(c.p_rot);
        e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        e.setBuffer(c.su_r.buf, c.su_r.off, 1);
        e.setBuffer(c.xq_r.buf, c.xq_r.off, 2);
        e.setBuffer(c.xs_r.buf, c.xs_r.off, 3);
        e.setBytes(std.mem.asBytes(&args), 4);
        e.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.setPipeline(c.p_dec);
        e.setBuffer(c.tr_r.buf, c.tr_r.off, 0);
        e.setBuffer(c.w8_r.buf, c.w8_r.off, 1);
        e.setBytes(std.mem.asBytes(&args), 2);
        e.dispatchGroups(.{ .width = n / 64, .height = (k / 64 + 3) / 4, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        const tm_n = (rows + 63) / 64;
        const grp = @min(@as(usize, 8), tm_n);
        const grid = ((tm_n + grp - 1) / grp) * grp * (n / 128);
        e.setPipeline(c.p_mm);
        e.setBuffer(c.xq_r.buf, c.xq_r.off, 0);
        e.setBuffer(c.xs_r.buf, c.xs_r.off, 1);
        e.setBuffer(c.w8_r.buf, c.w8_r.off, 2);
        e.setBuffer(c.sv_r.buf, c.sv_r.off, 3);
        e.setBuffer(c.sv_r.buf, c.sv_r.off, 4);
        e.setBuffer(c.y_r.buf, c.y_r.off, 5);
        e.setBytes(std.mem.asBytes(&args), 6);
        e.dispatchGroups(.{ .width = grid, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *DenseCase) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(_: *DenseCase, _: []f64, _: []f64) !void {}

    pub fn check(c: *DenseCase, gate: g.Gate) !?[]const u8 {
        const rows, const k, const n = .{ c.shape.rows, c.shape.k, c.shape.n };
        const y_bytes = c.rig.bytes(c.y_r, rows * n * 2);
        if (gate == .nonfinite) {
            for (0..@min(rows, 2)) |r| for (0..n) |j| {
                const v = spec.fromBf16(std.mem.readInt(u16, y_bytes[(r * n + j) * 2 ..][0..2], .little));
                if (std.math.isFinite(v)) return "nonfinite X did not propagate to dense Y";
            };
            if (rows > 2) for (0..n) |j| {
                const v = spec.fromBf16(std.mem.readInt(u16, y_bytes[(2 * n + j) * 2 ..][0..2], .little));
                if (!std.math.isFinite(v)) return "clean row became nonfinite in dense Y";
            };
            return null;
        }
        const x_rot = try c.a.alloc(f64, k);
        defer c.a.free(x_rot);
        const y_mid = try c.a.alloc(f64, n);
        defer c.a.free(y_mid);
        var err_sq: f64 = 0;
        var ref_sq: f64 = 0;
        for ([_]usize{ 0, rows / 2, rows - 1 }) |r| {
            var kb: usize = 0;
            while (kb < k) : (kb += 128) {
                var bv: [128]f64 = undefined;
                for (0..128) |j| bv[j] = spec.fromBf16(c.x_host.items[r * k + kb + j]) * @as(f64, @floatCast(c.su_host.items[kb + j]));
                hadamard128(&bv);
                for (0..128) |j| x_rot[kb + j] = bv[j] * hscale;
            }
            for (0..n) |j| {
                var sum: f64 = 0;
                for (0..k) |kk| sum += x_rot[kk] * c.w_full.items[kk * n + j];
                y_mid[j] = sum;
            }
            var nb: usize = 0;
            while (nb < n) : (nb += 128) {
                var bv: [128]f64 = undefined;
                for (0..128) |j| bv[j] = y_mid[nb + j];
                hadamard128(&bv);
                for (0..128) |j| {
                    const want = bv[j] * hscale * @as(f64, @floatCast(c.sv_host.items[nb + j]));
                    const got = spec.fromBf16(std.mem.readInt(u16, y_bytes[(r * n + nb + j) * 2 ..][0..2], .little));
                    const d = got - want;
                    err_sq += d * d;
                    ref_sq += want * want;
                }
            }
        }
        const rel = @sqrt(err_sq / @max(ref_sq, 1e-12));
        if (!(rel < 0.03)) return "exl3_int8 dense relative L2 exceeded 3% INT8 bound";
        return null;
    }

    fn kernel(c: *DenseCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(DenseCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthZero, .out = .raw, .served = &dense_shapes },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_shapes => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    dense: [4]DenseCase = undefined,
    dense_n: usize = 0,
    moe: [4]moe_mod.MoeCase = undefined,
    moe_n: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        const DE = struct { label: []const u8, halves: u16, control: Control };
        for ([_]DE{
            .{ .label = "metal Qwen4 nax exl3_int8 dense_4bpw production", .halves = 8, .control = .production },
            .{ .label = "metal Qwen4 nax exl3_int8 dense_8bpw production", .halves = 16, .control = .production },
            .{ .label = "metal Qwen4 nax exl3_int8 dense_4bpw bad_nan", .halves = 8, .control = .bad_nan },
            .{ .label = "metal Qwen4 nax exl3_int8 dense_4bpw bad_shapes", .halves = 8, .control = .bad_shapes },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try sourceFor(a, false, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const p_dec = try mtl.Pipeline.init(device, lib, "q4i_decode_w8", false);
            errdefer p_dec.deinit();
            const p_rot = try mtl.Pipeline.init(device, lib, "q4i_rot_quant", false);
            errdefer p_rot.deinit();
            const p_mm = try mtl.Pipeline.init(device, lib, "q4i_mm64", false);
            const c = &s.dense[s.dense_n];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .p_dec = p_dec, .p_rot = p_rot, .p_mm = p_mm, .halves = item.halves, .control = item.control };
            s.dense_n += 1;
            try out.append(a, c.kernel(item.label));
        }
        const blib = try mtl.Library.fromSource(device, family.metal_exl3_nax.source, mtl.CompileOptions.mlx());
        defer blib.deinit();
        for ([_]DE{
            .{ .label = "metal Qwen4 nax exl3_int8 moe_4bpw production", .halves = 8, .control = .production },
            .{ .label = "metal Qwen4 nax exl3_int8 moe_8bpw production", .halves = 16, .control = .production },
            .{ .label = "metal Qwen4 nax exl3_int8 moe_4bpw bad_nan", .halves = 8, .control = .bad_nan },
            .{ .label = "metal Qwen4 nax exl3_int8 moe_4bpw bad_shapes", .halves = 8, .control = .bad_shapes },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = try sourceFor(a, true, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const p_rot = try mtl.Pipeline.init(device, lib, "q4im_rot_gu_i8", false);
            errdefer p_rot.deinit();
            const p_gu = try mtl.Pipeline.init(device, lib, if (item.halves == 16) "q4im_gu_i8_mul1_8bpw" else "q4im_gu_i8_mul1", false);
            errdefer p_gu.deinit();
            const p_sw = try mtl.Pipeline.init(device, lib, "q4im_swiglu_i8", false);
            errdefer p_sw.deinit();
            const p_dn = try mtl.Pipeline.init(device, lib, if (item.halves == 16) "q4im_down_i8_mul1_8bpw" else "q4im_down_i8_mul1", false);
            errdefer p_dn.deinit();
            const p_comb = try mtl.Pipeline.init(device, blib, "qwen4_moe_exl3_rot_out_combine", false);
            const c = &s.moe[s.moe_n];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .p_rot = p_rot, .p_gu = p_gu, .p_sw = p_sw, .p_dn = p_dn, .p_comb = p_comb, .halves = item.halves, .control = item.control };
            s.moe_n += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.moe[0..s.moe_n]) |*c| c.deinit();
        for (s.dense[0..s.dense_n]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
