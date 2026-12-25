//! DeepSeek-V4.1 Ozaki-II dense/fixup and small-row contract: 20 ops and 15 controls over 40 launches.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const row = @import("metal_dsv41_exl3_row.zig");
const rig_ = @import("rig.zig");
const ref = @import("ozaki_ref.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const oz = tf.exl3_ozaki;
const oz_small = tf.exl3_ozaki_small;
const base_dense = "dsv41 exl3 ozaki dense ";
const base_small = "dsv41 exl3 ozaki small ";

const kept_mul1 = "0x83DCD12Du";
const planted_mul1 = "0x83DCD12Eu";
const kept_guard = "const bool lossy_coord = (trunc(s) != s) || (raw_min_exact > 30);";
const kept_hlut = "return int2(float2(half2(hl[sa], hl[sb])) * 131072.0f);";
const planted_hlut = "return int2(float2(half2(hl[sa], hl[sb])) * 131072.0f) ^ int2(16, 0);";
const kept_s6 = "if (sum_sq <= lim6) n = 6u;";
const planted_s6 = "if (true) n = 6u;";
const planted_guard = "const bool lossy_coord = false;";
const kept_fixup = "if (ex[row] != 0x7fffffff) continue;";
const planted_fixup = "continue;";
const kept_small_sums_guard = "const bool lc_r1 = trunc(qs) != qs;";
const planted_small_sums_guard = "const bool lc_r1 = false;";
const kept_small_r2_guard = "const bool lc_small = trunc(s) != s;";
const planted_small_r2_guard = "const bool lc_small = false;";
const kept_small_rot_fix = "const bool skip_rot_fix = (fix_buf[0] != f.epoch);";
const planted_small_rot_fix = "const bool skip_rot_fix = true;";
const kept_small_sums_fix = "const bool skip_sums_fix = (fix_buf[0] != f.epoch);";
const planted_small_sums_fix = "const bool skip_sums_fix = true;";
const kept_small_out_guard = "const bool lc_out = trunc(s) != s;";
const planted_small_out_guard = "const bool lc_out = false;";
const kept_small_out_fix = "const bool skip_out_fix = (fix_buf[0] != f.epoch);";
const planted_small_out_fix = "const bool skip_out_fix = true;";

pub const Control = enum {
    none,
    mul1_lut,
    hlut_corrupt,
    s6_limit_bypass,
    lossy_guard,
    fixup_skip,
    small_sums_lossy_guard,
    small_sums_r2_lossy_guard,
    small_sums_fixup_skip,
    small_rot_out_fixup_skip,
    small_out_lossy_guard,
    small_out_fixup_skip,
};
pub const Kind = enum { dense, dense_batch, small_sums, small_rot, small_out };
pub const RowSet = enum { dense_std, dense_k8192, dense_fix, r1, r2, r4, r124 };
pub const Variant = struct {
    kind: Kind = .dense,
    halves: u16,
    out: ex.Output = .bf16,
    rows: RowSet = .dense_std,
    ctl: Control = .none,
    lossy_input: bool = false,
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const dense_served = [_]c.Shape{ sh(64, 128, 256), sh(65, 256, 512), sh(128, 384, 1024) };
const dense_k8192_served = [_]c.Shape{sh(64, 128, 8192)};
const dense_fix_served = [_]c.Shape{ sh(64, 128, 256), sh(128, 128, 256) };
const r1_served = [_]c.Shape{ sh(1, 128, 256), sh(1, 256, 512) };
const r2_served = [_]c.Shape{ sh(2, 128, 256), sh(2, 256, 512) };
const r4_served = [_]c.Shape{ sh(4, 128, 256), sh(7, 256, 512), sh(63, 128, 256) };
const r124_served = [_]c.Shape{ sh(1, 128, 256), sh(2, 128, 256), sh(4, 256, 512) };

pub fn spec(v: Variant, name: []const u8) c.Spec {
    var s = row.spec(.{ .halves = v.halves, .book = .mul1, .out = v.out }, name);
    s.served = switch (v.rows) {
        .dense_std => &dense_served,
        .dense_k8192 => &dense_k8192_served,
        .dense_fix => &dense_fix_served,
        .r1 => &r1_served,
        .r2 => &r2_served,
        .r4 => &r4_served,
        .r124 => &r124_served,
    };
    s.tiles = switch (v.rows) {
        .dense_k8192 => .{ .{ .size = 64, .min = 64 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 8192, .step = 8192, .min = 8192 } },
        .dense_std, .dense_fix => .{ .{ .size = 64, .min = 1 }, .{ .size = 128, .step = 64, .min = 64 }, .{ .size = 256, .step = 128, .min = 128 } },
        .r1 => .{ .{ .size = 1, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
        .r2 => .{ .{ .size = 2, .min = 2 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
        .r4, .r124 => .{ .{ .size = 4, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
    };
    s.replaces = "exact-rounded rn(sum_R x_k w_k) over fp16 rotated x and mul1 fp16 weights";
    s.nan = .{ .stated = "exact ascending-k FP32 dot product over fp16 rotated x and mul1 fp16 weights" };
    return s;
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn vRef(v: ex.View) rig_.Ref {
    return .{ .buf = v.buffer, .off = v.offset };
}

fn replaceOne(a: std.mem.Allocator, src: []const u8, kept: []const u8, planted: []const u8) ![]u8 {
    if (std.mem.count(u8, src, kept) != 1) return error.ControlNotPlanted;
    return try std.mem.replaceOwned(u8, a, src, kept, planted);
}

fn replaceAny(a: std.mem.Allocator, src: []const u8, kept: []const u8, planted: []const u8) ![]u8 {
    if (std.mem.count(u8, src, kept) == 0) return error.ControlNotPlanted;
    return try std.mem.replaceOwned(u8, a, src, kept, planted);
}

fn buildDenseSrc(a: std.mem.Allocator, v: Variant) !?[]u8 {
    var int8: []const u8 = sources.ozaki_int8;
    var s8: []const u8 = sources.ozaki_int8_s8;
    var mutated: ?[]u8 = null;
    errdefer if (mutated) |m| a.free(m);
    switch (v.ctl) {
        .mul1_lut => {
            mutated = try replaceAny(a, sources.ozaki_int8, kept_mul1, planted_mul1);
            int8 = mutated.?;
        },
        .s6_limit_bypass => {
            mutated = try replaceOne(a, sources.ozaki_int8_s8, kept_s6, planted_s6);
            s8 = mutated.?;
        },
        .lossy_guard => {
            mutated = try replaceOne(a, sources.ozaki_int8_s8, kept_guard, planted_guard);
            s8 = mutated.?;
        },
        .fixup_skip => {
            mutated = try replaceOne(a, sources.ozaki_int8_s8, kept_fixup, planted_fixup);
            s8 = mutated.?;
        },
        else => return null,
    }
    return try std.mem.concat(a, u8, &.{
        sources.core_exl3_rows, sources.core_exl3_tensorops_dense, int8, s8, sources.ozaki_dense,
    });
}

fn buildSmallSrc(a: std.mem.Allocator, v: Variant) !?[]u8 {
    var int8: []const u8 = sources.ozaki_int8;
    var sm: []const u8 = sources.ozaki_small;
    var mutated: ?[]u8 = null;
    errdefer if (mutated) |m| a.free(m);
    switch (v.ctl) {
        .mul1_lut => {
            mutated = try replaceAny(a, sources.ozaki_int8, kept_mul1, planted_mul1);
            int8 = mutated.?;
        },
        .hlut_corrupt => {
            mutated = try replaceOne(a, sources.ozaki_int8, kept_hlut, planted_hlut);
            int8 = mutated.?;
        },
        .small_sums_lossy_guard => {
            mutated = try replaceOne(a, sources.ozaki_small, kept_small_sums_guard, planted_small_sums_guard);
            sm = mutated.?;
        },
        .small_sums_r2_lossy_guard => {
            mutated = try replaceOne(a, sources.ozaki_small, kept_small_r2_guard, planted_small_r2_guard);
            sm = mutated.?;
        },
        .small_sums_fixup_skip => {
            mutated = try replaceOne(a, sources.ozaki_small, kept_small_sums_fix, planted_small_sums_fix);
            sm = mutated.?;
        },
        .small_rot_out_fixup_skip => {
            mutated = try replaceOne(a, sources.ozaki_small, kept_small_rot_fix, planted_small_rot_fix);
            sm = mutated.?;
        },
        .small_out_lossy_guard => {
            mutated = try replaceOne(a, sources.ozaki_small, kept_small_out_guard, planted_small_out_guard);
            sm = mutated.?;
        },
        .small_out_fixup_skip => {
            mutated = try replaceOne(a, sources.ozaki_small, kept_small_out_fix, planted_small_out_fix);
            sm = mutated.?;
        },
        else => return null,
    }
    return try std.mem.concat(a, u8, &.{ int8, sm });
}

/// Nonzero-lane intra-block lossy witness: lane 0 is strictly 0.0, all 128-blocks share identical exponent.
fn fillLossyRow(dst: []align(1) u16) void {
    @memset(dst, 0);
    var blk: usize = 0;
    while (blk + 128 <= dst.len) : (blk += 128) {
        dst[blk + 0] = c.toBf16(0.00048828125);
        dst[blk + 2] = c.toBf16(32768.0);
        dst[blk + 3] = c.toBf16(-32768.0);
        dst[blk + 4] = c.toBf16(-0.00048828125);
    }
}

pub const Proj = struct {
    inner: *row.Proj,
    rig: *rig_.Rig,
    oz: oz.Pipelines,
    sums_sc: rig_.Ref = undefined,
    v: Variant,
    name: []const u8,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        const inner = try a.create(row.Proj);
        errdefer a.destroy(inner);
        inner.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = .mul1, .out = v.out }, name);
        errdefer inner.deinit();
        const dsrc = try buildDenseSrc(a, v);
        defer if (dsrc) |t| a.free(t);
        const ssrc = try buildSmallSrc(a, v);
        defer if (ssrc) |t| a.free(t);
        const dense_full = dsrc orelse (sources.core_exl3_rows ++ sources.core_exl3_tensorops_dense ++
            sources.ozaki_int8 ++ sources.ozaki_int8_s8 ++ sources.ozaki_dense);
        const small_full = ssrc orelse (sources.ozaki_int8 ++ sources.ozaki_small);
        return .{
            .inner = inner,
            .rig = &inner.rig,
            .oz = try oz.Pipelines.loadSources(device, dense_full, small_full),
            .v = v,
            .name = name,
        };
    }

    pub fn deinit(p: *Proj) void {
        const a = p.inner.a;
        p.oz.deinit();
        p.inner.deinit();
        a.destroy(p.inner);
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (p.v.rows == .dense_k8192 and shape.k <= 5120) return false;
        if (fill != .nonfinite) {
            if (p.v.rows == .r1 and shape.rows != 1) return false;
            if (p.v.rows == .r2 and shape.rows != 2) return false;
            if (p.v.rows == .r4 and (shape.rows < 3 or shape.rows >= 64)) return false;
        }
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        if (p.v.kind == .small_sums or p.v.kind == .small_rot or p.v.kind == .dense_batch) {
            p.sums_sc = try p.rig.scratch(shape.rows * shape.n * 4);
        }
        if (p.v.ctl == .s6_limit_bypass and fill != .nonfinite) {
            // High dynamic-range clean row (bx = 22) whose exact dot overflows M_6/2 if forced to S=6.
            const k = shape.k;
            const x = p.rig.bytes(p.inner.x, shape.rows * k * 2);
            const row0 = std.mem.bytesAsSlice(u16, x[0 .. k * 2]);
            for (0..k) |i| row0[i] = c.toBf16(if (i == 0) 2048.0 else 0.015625);
        }
        if (p.v.lossy_input and fill != .nonfinite) {
            const k = shape.k;
            const n = shape.n;
            const x = p.rig.bytes(p.inner.x, shape.rows * k * 2);
            const row0 = std.mem.bytesAsSlice(u16, x[0 .. k * 2]);
            fillLossyRow(row0);
            @memset(p.inner.words, 0);
            @memcpy(p.rig.bytes(vRef(p.inner.m.trellis), p.inner.words.len * 2), std.mem.sliceAsBytes(p.inner.words));
            const su_b = p.rig.bytes(vRef(p.inner.m.suh), k * 2);
            for (0..k) |i| std.mem.writeInt(u16, su_b[2 * i ..][0..2], 0x3C00, .little);
            @memset(p.inner.svh, 0x3C00);
            const sv_b = p.rig.bytes(vRef(p.inner.m.svh), n * 2);
            for (0..n) |i| std.mem.writeInt(u16, sv_b[2 * i ..][0..2], 0x3C00, .little);
            if (p.inner.wq.len > 0) {
                p.inner.a.free(p.inner.wq);
                p.inner.wq = &.{};
            }
        }
        return true;
    }

    fn encodePass(p: *Proj, pass: anytype) !void {
        const s = p.inner.shape;
        const rows: u32 = @intCast(s.rows);
        const ob: usize = if (p.v.out == .f32) 4 else 2;
        switch (p.v.kind) {
            .dense_batch => {
                const mats = [_]ex.Matrix{ p.inner.m, p.inner.m };
                const xs = [_]ex.View{ view(p.inner.x), view(p.inner.x) };
                const ys = [_]ex.View{ view(p.inner.y), view(p.sums_sc) };
                const rs: ex.Rows = .{ .count = rows, .x_stride = s.k, .y_stride = s.n, .output = p.v.out };
                if (!try oz.encodeDenseBatch(&p.oz, pass.e, &mats, &xs, &ys, rows, rs)) {
                    try oz_small.encodeOut(&p.oz.small_pipes, pass.e, p.inner.m, view(p.inner.x), view(p.inner.y), rows, p.v.out == .f32, true);
                }
            },
            .dense => {
                const aligned = rows - (rows % 64);
                if (aligned > 0) {
                    const rs: ex.Rows = .{ .count = aligned, .x_stride = s.k, .y_stride = s.n, .output = p.v.out };
                    if (!try oz.encodeDense(&p.oz, pass.e, p.inner.m, view(p.inner.x), view(p.inner.y), aligned, rs)) {
                        try oz_small.encodeOut(&p.oz.small_pipes, pass.e, p.inner.m, view(p.inner.x), view(p.inner.y), rows, p.v.out == .f32, true);
                        return;
                    }
                }
                if (aligned < rows) {
                    const tx: ex.View = .{ .buffer = p.inner.x.buf, .offset = p.inner.x.off + @as(usize, aligned) * s.k * 2 };
                    const ty: ex.View = .{ .buffer = p.inner.y.buf, .offset = p.inner.y.off + @as(usize, aligned) * s.n * ob };
                    try oz_small.encodeOut(&p.oz.small_pipes, pass.e, p.inner.m, tx, ty, rows - aligned, p.v.out == .f32, true);
                }
            },
            .small_sums => {
                const step: u32 = switch (p.v.rows) {
                    .r1 => 1,
                    .r2 => 2,
                    else => rows,
                };
                var r0: u32 = 0;
                while (r0 < rows) : (r0 += step) {
                    const rc = @min(step, rows - r0);
                    const rx: ex.View = .{ .buffer = p.inner.x.buf, .offset = p.inner.x.off + @as(usize, r0) * s.k * 2 };
                    const rs: ex.View = .{ .buffer = p.sums_sc.buf, .offset = p.sums_sc.off + @as(usize, r0) * s.n * 4 };
                    try oz_small.encodeSums(&p.oz.small_pipes, pass.e, p.inner.m, rx, rs, rc);
                }
                pass.e.barrier();
                try oz_small.rotateOut(&p.inner.pipes, pass.e, p.inner.m, view(p.sums_sc), view(p.inner.y), rows, p.v.out == .f32);
                pass.e.barrier();
            },
            .small_rot => {
                const step: u32 = switch (p.v.rows) {
                    .r1 => 1,
                    .r2 => 2,
                    else => rows,
                };
                var r0: u32 = 0;
                while (r0 < rows) : (r0 += step) {
                    const rc = @min(step, rows - r0);
                    const rx: ex.View = .{ .buffer = p.inner.x.buf, .offset = p.inner.x.off + @as(usize, r0) * s.k * 2 };
                    const ry: ex.View = .{ .buffer = p.inner.y.buf, .offset = p.inner.y.off + @as(usize, r0) * s.n * ob };
                    try oz_small.encodeHybrid(&p.oz.small_pipes, &p.inner.pipes, pass.e, p.inner.m, rx, ry, view(p.sums_sc), rc, p.v.out == .f32, true);
                }
            },
            .small_out => {
                const step: u32 = switch (p.v.rows) {
                    .r1 => 1,
                    .r2 => 2,
                    else => rows,
                };
                var r0: u32 = 0;
                while (r0 < rows) : (r0 += step) {
                    const rc = @min(step, rows - r0);
                    const rx: ex.View = .{ .buffer = p.inner.x.buf, .offset = p.inner.x.off + @as(usize, r0) * s.k * 2 };
                    const ry: ex.View = .{ .buffer = p.inner.y.buf, .offset = p.inner.y.off + @as(usize, r0) * s.n * ob };
                    try oz_small.encodeOut(&p.oz.small_pipes, pass.e, p.inner.m, rx, ry, rc, p.v.out == .f32, true);
                }
            },
        }
    }

    pub fn run(p: *Proj) !void {
        const pass = p.rig.begin();
        p.encodePass(pass) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.inner.count();
    }

    fn ensureWq(p: *Proj) !void {
        const s = p.inner.shape;
        if (p.inner.wq.len == s.k * s.n) return;
        if (p.inner.wq.len > 0) p.inner.a.free(p.inner.wq);
        p.inner.wq = try p.inner.a.alloc(f16, s.k * s.n);
        ex.format.unpack(p.inner.m.width, .mul1, p.inner.words, s.k / 16, s.n / 16, p.inner.wq);
    }

    fn exactBytesInto(p: *Proj, out_bytes: []u8) !void {
        try p.ensureWq();
        const s = p.inner.shape;
        const a = p.inner.a;
        const x_u16 = try a.alloc(u16, s.rows * s.k);
        defer a.free(x_u16);
        @memcpy(std.mem.sliceAsBytes(x_u16), p.rig.bytes(p.inner.x, s.rows * s.k * 2));
        const su_u16 = try a.alloc(u16, s.k);
        defer a.free(su_u16);
        @memcpy(std.mem.sliceAsBytes(su_u16), p.rig.bytes(vRef(p.inner.m.suh), s.k * 2));
        const xr = try ref.rotInHalf(a, s.rows, s.k, x_u16, su_u16, false);
        defer a.free(xr);
        const sums_f32 = try a.alloc(f32, s.rows * s.n);
        defer a.free(sums_f32);
        for (0..s.rows) |r| {
            var has_nf = false;
            for (xr[r * s.k ..][0..s.k]) |h| if (!std.math.isFinite(@as(f32, @floatCast(h)))) {
                has_nf = true;
                break;
            };
            if (has_nf) {
                ref.nonFiniteSumsF32(1, s.k, s.n, xr[r * s.k ..][0..s.k], p.inner.wq, sums_f32[r * s.n ..][0..s.n]);
            } else {
                try ref.exactSumsF32(a, 1, s.k, s.n, xr[r * s.k ..][0..s.k], p.inner.wq, sums_f32[r * s.n ..][0..s.n]);
            }
        }
        ref.finalExact(s.rows, s.n, sums_f32, p.inner.svh, false, null, p.v.out == .f32, out_bytes);
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        try p.ensureWq();
        const s = p.inner.shape;
        const a = p.inner.a;
        const x_u16 = try a.alloc(u16, s.rows * s.k);
        defer a.free(x_u16);
        @memcpy(std.mem.sliceAsBytes(x_u16), p.rig.bytes(p.inner.x, s.rows * s.k * 2));
        const su_u16 = try a.alloc(u16, s.k);
        defer a.free(su_u16);
        @memcpy(std.mem.sliceAsBytes(su_u16), p.rig.bytes(vRef(p.inner.m.suh), s.k * 2));
        const xr = try ref.rotInHalf(a, s.rows, s.k, x_u16, su_u16, false);
        defer a.free(xr);
        const abs = try a.alloc(f64, s.rows * s.n);
        defer a.free(abs);
        for (0..s.rows) |r| for (0..s.n) |j| {
            var sum: f64 = 0;
            var total: f64 = 0;
            for (0..s.k) |q| {
                const term = @as(f64, @floatCast(xr[r * s.k + q])) * @as(f64, @floatCast(p.inner.wq[q * s.n + j]));
                sum += term;
                total += @abs(term);
            }
            want[r * s.n + j] = sum;
            abs[r * s.n + j] = total;
        };
        ex.format.rotate(want, s.rows, s.n, 1);
        for (0..s.rows) |r| for (0..s.n) |j| {
            const sc: f64 = @as(f16, @bitCast(p.inner.svh[j]));
            want[r * s.n + j] *= sc;
            var block: f64 = 0;
            for (j / 128 * 128..j / 128 * 128 + 128) |q| block += abs[r * s.n + q];
            mag[r * s.n + j] = @abs(sc) * block / @sqrt(128.0);
        };
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.ensureWq();
        const s = p.inner.shape;
        const a = p.inner.a;
        const x_u16 = try a.alloc(u16, s.rows * s.k);
        defer a.free(x_u16);
        @memcpy(std.mem.sliceAsBytes(x_u16), p.rig.bytes(p.inner.x, s.rows * s.k * 2));
        const su_u16 = try a.alloc(u16, s.k);
        defer a.free(su_u16);
        @memcpy(std.mem.sliceAsBytes(su_u16), p.rig.bytes(vRef(p.inner.m.suh), s.k * 2));
        const xr = try ref.rotInHalf(a, s.rows, s.k, x_u16, su_u16, false);
        defer a.free(xr);
        const terms = try a.alloc(f64, s.k);
        defer a.free(terms);
        for (0..s.rows) |r| for (0..s.n) |j| {
            for (terms, 0..) |*t, q| t.* = @as(f64, @floatCast(xr[r * s.k + q])) * @as(f64, @floatCast(p.inner.wq[q * s.n + j]));
            out[r * s.n + j] = contract.rows.sumIn(acc, order, terms);
        };
        ex.format.rotate(out, s.rows, s.n, 1);
        for (0..s.rows) |r| for (0..s.n) |j| {
            const sc: f64 = @as(f16, @bitCast(p.inner.svh[j]));
            out[r * s.n + j] *= sc;
        };
    }

    pub fn check(p: *Proj, at: g.Gate) !?[]const u8 {
        if (at == .sums or at == .limits) return p.inner.check(at);
        const s = p.inner.shape;
        const a = p.inner.a;
        const ob: usize = if (p.v.out == .f32) 4 else 2;
        const want_b = try a.alloc(u8, s.rows * s.n * ob);
        defer a.free(want_b);
        try p.exactBytesInto(want_b);
        const got_b = p.rig.bytes(p.inner.y, s.rows * s.n * ob);
        if (at == .nonfinite) {
            var saw_nf = false;
            for (0..p.count()) |i| {
                if (c.classOf(c.read(if (p.v.out == .f32) .f32 else .bf16, got_b, i)) != .finite) {
                    saw_nf = true;
                    break;
                }
            }
            if (!saw_nf) return try std.fmt.bufPrint(&p.inner.msg, "no non-finite output on {s}", .{p.name});
        }
        for (0..p.count()) |i| {
            if (p.v.out == .f32) {
                const gb = std.mem.readInt(u32, got_b[4 * i ..][0..4], .little);
                const wb = std.mem.readInt(u32, want_b[4 * i ..][0..4], .little);
                const gn = (gb & 0x7F800000) == 0x7F800000 and (gb & 0x7FFFFF) != 0;
                const wn = (wb & 0x7F800000) == 0x7F800000 and (wb & 0x7FFFFF) != 0;
                if (gn and wn) continue;
                if (gb != wb) return try std.fmt.bufPrint(&p.inner.msg, "exact rn(sum_R) f32 diff at {d} on {s}", .{ i, p.name });
            } else {
                const gb = std.mem.readInt(u16, got_b[2 * i ..][0..2], .little);
                const wb = std.mem.readInt(u16, want_b[2 * i ..][0..2], .little);
                const gn = (gb & 0x7F80) == 0x7F80 and (gb & 0x7F) != 0;
                const wn = (wb & 0x7F80) == 0x7F80 and (wb & 0x7F) != 0;
                if (gn and wn) continue;
                if (gb != wb) return try std.fmt.bufPrint(&p.inner.msg, "exact rn(sum_R) bf16 diff at {d} on {s}", .{ i, p.name });
            }
        }
        return null;
    }

    pub fn replaced(p: *Proj) ![]const u8 {
        const s = p.inner.shape;
        const ob: usize = if (p.v.out == .f32) 4 else 2;
        const out_b = p.rig.bytes(p.inner.yb, s.rows * s.n * ob);
        try p.exactBytesInto(out_b);
        return out_b;
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl == .none) null else .shapes };
    }

    pub fn output(p: *Proj) []const u8 {
        return p.rig.bytes(p.inner.y, p.inner.shape.rows * p.inner.shape.n * @as(usize, if (p.v.out == .f32) 4 else 2));
    }

    const vt = g.hooks(Proj);
};

fn wanted(only: ?[]const u8, name: []const u8) bool {
    const text = only orelse return true;
    return std.mem.indexOf(u8, name, text) != null;
}

const Op = struct { name: []const u8, v: Variant };
const ops = [_]Op{
    // Dense V2 S=6/7/8 CRT + batch + k8192 + zero-sync fixup (all 24 dense launch records)
    .{ .name = base_dense ++ "h10 bf16", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_std } },
    .{ .name = base_dense ++ "h10 f32", .v = .{ .kind = .dense, .halves = 10, .out = .f32, .rows = .dense_std } },
    .{ .name = base_dense ++ "h12 bf16", .v = .{ .kind = .dense, .halves = 12, .out = .bf16, .rows = .dense_std } },
    .{ .name = base_dense ++ "k8192 h10 bf16", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_k8192 } },
    .{ .name = base_dense ++ "fixup h10 bf16", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_fix, .lossy_input = true } },
    .{ .name = base_dense ++ "fixup k8192 h10 bf16", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_k8192, .lossy_input = true } },
    .{ .name = base_dense ++ "h10 bf16 control mul1_lut", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_std, .ctl = .mul1_lut } },
    .{ .name = base_dense ++ "h10 bf16 control lossy_guard", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_fix, .ctl = .lossy_guard, .lossy_input = true } },
    .{ .name = base_dense ++ "h10 bf16 control fixup_skip", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_fix, .ctl = .fixup_skip, .lossy_input = true } },
    .{ .name = base_dense ++ "k8192 h10 bf16 control fixup_skip_k8192", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_k8192, .ctl = .fixup_skip, .lossy_input = true } },
    .{ .name = base_dense ++ "batch h10 bf16", .v = .{ .kind = .dense_batch, .halves = 10, .out = .bf16, .rows = .dense_fix } },
    .{ .name = base_dense ++ "batch h12 f32", .v = .{ .kind = .dense_batch, .halves = 12, .out = .f32, .rows = .dense_fix } },
    .{ .name = base_dense ++ "batch fixup h10 bf16", .v = .{ .kind = .dense_batch, .halves = 10, .out = .bf16, .rows = .dense_fix, .lossy_input = true } },
    .{ .name = base_dense ++ "batch h10 bf16 control batch_fixup_skip", .v = .{ .kind = .dense_batch, .halves = 10, .out = .bf16, .rows = .dense_fix, .ctl = .fixup_skip, .lossy_input = true } },
    .{ .name = base_dense ++ "k8192 h10 bf16 control s6_limit_bypass", .v = .{ .kind = .dense, .halves = 10, .out = .bf16, .rows = .dense_k8192, .ctl = .s6_limit_bypass } },
    // Small sums r1/r2/r4 h10/h12 + tf_ozaki_small_fixup (7 small sums records)
    .{ .name = base_small ++ "sums r1 h10 bf16", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r1 } },
    .{ .name = base_small ++ "sums r2 h10 bf16", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r2 } },
    .{ .name = base_small ++ "sums r4 h10 f32", .v = .{ .kind = .small_sums, .halves = 10, .out = .f32, .rows = .r4 } },
    .{ .name = base_small ++ "sums h12 bf16", .v = .{ .kind = .small_sums, .halves = 12, .out = .bf16, .rows = .r124 } },
    .{ .name = base_small ++ "sums fixup h10 bf16", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r124, .lossy_input = true } },
    .{ .name = base_small ++ "sums r1 h10 bf16 control small_sums_lossy_guard", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r1, .ctl = .small_sums_lossy_guard, .lossy_input = true } },
    .{ .name = base_small ++ "sums r2 h10 bf16 control small_sums_mul1", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r2, .ctl = .mul1_lut } },
    .{ .name = base_small ++ "sums r2 h10 bf16 control small_sums_r2_lossy_guard", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r2, .ctl = .small_sums_r2_lossy_guard, .lossy_input = true } },
    .{ .name = base_small ++ "sums r4 h10 bf16 control small_sums_fixup_skip", .v = .{ .kind = .small_sums, .halves = 10, .out = .bf16, .rows = .r4, .ctl = .small_sums_fixup_skip, .lossy_input = true } },
    .{ .name = base_small ++ "rot_out h10 bf16", .v = .{ .kind = .small_rot, .halves = 10, .out = .bf16, .rows = .r124, .lossy_input = true } },
    .{ .name = base_small ++ "rot_out r1 h10 bf16 control small_rot_out_fixup_skip", .v = .{ .kind = .small_rot, .halves = 10, .out = .bf16, .rows = .r1, .ctl = .small_rot_out_fixup_skip, .lossy_input = true } },
    // Small fused out_r1/r2/r4 h10/h12 + tf_ozaki_small_out_fixup (7 small out records)
    .{ .name = base_small ++ "out r1 h10 bf16", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r1 } },
    .{ .name = base_small ++ "out r2 h10 bf16", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r2 } },
    .{ .name = base_small ++ "out r4 h10 f32", .v = .{ .kind = .small_out, .halves = 10, .out = .f32, .rows = .r4 } },
    .{ .name = base_small ++ "out h12 bf16", .v = .{ .kind = .small_out, .halves = 12, .out = .bf16, .rows = .r124 } },
    .{ .name = base_small ++ "out fixup h10 bf16", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r124, .lossy_input = true } },
    .{ .name = base_small ++ "out r1 h10 bf16 control small_out_lossy_guard", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r1, .ctl = .small_out_lossy_guard, .lossy_input = true } },
    .{ .name = base_small ++ "out r2 h10 bf16 control small_out_mul1", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r2, .ctl = .mul1_lut } },
    .{ .name = base_small ++ "out r4 h10 bf16 control small_out_fixup_skip", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r4, .ctl = .small_out_fixup_skip, .lossy_input = true } },
    .{ .name = base_small ++ "out r4 h10 bf16 control small_r4_hlut", .v = .{ .kind = .small_out, .halves = 10, .out = .bf16, .rows = .r4, .ctl = .hlut_corrupt } },
};

pub const Suite = struct {
    a: std.mem.Allocator,
    items: std.ArrayList(*Proj),

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .items = .empty };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        for (ops) |op| {
            if (!wanted(only, op.name)) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, op.v, op.name);
            errdefer p.deinit();
            try s.items.append(a, p);
            try kernels.append(a, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.items.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.items.deinit(s.a);
        s.a.destroy(s);
    }
};
