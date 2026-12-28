//! DeepSeek-V4.1 Ozaki-II small-batch and wide-r1 contract: 8 ops and 3 controls over 10 launches.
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
const oz_small = tf.exl3_ozaki_small;
const base_small = "dsv41 exl3 ozaki small batch ";

const kept_mul1 = "0x83DCD12Du";
const planted_mul1 = "0x83DCD12Eu";
const kept_batch_fix = "const bool skip_batch_rot_fix = (fb[0] != b.epoch);";
const planted_batch_fix = "const bool skip_batch_rot_fix = true;";
const kept_wide_guard = "const bool lc_wide = trunc(sc) != sc;";
const planted_wide_guard = "const bool lc_wide = false;";

pub const Control = enum { none, mul1, rot_fixup_skip, wide_lossy_guard };
pub const RowSet = enum { r1, r2, r4, r8, r124 };
pub const Variant = struct {
    wide_r1: bool = false,
    halves: u16,
    out: ex.Output = .bf16,
    rows: RowSet = .r124,
    ctl: Control = .none,
    lossy_input: bool = false,
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const r1_served = [_]c.Shape{ sh(1, 128, 256), sh(1, 256, 512) };
const r2_served = [_]c.Shape{ sh(2, 128, 256), sh(2, 256, 512) };
const r4_served = [_]c.Shape{ sh(3, 128, 256), sh(4, 256, 512) };
const r8_served = [_]c.Shape{ sh(5, 128, 256), sh(7, 256, 512), sh(8, 256, 512) };
const r124_served = [_]c.Shape{ sh(1, 128, 256), sh(2, 128, 256), sh(4, 256, 512) };
pub fn spec(v: Variant, name: []const u8) c.Spec {
    var s = row.spec(.{ .halves = v.halves, .book = .mul1, .out = v.out }, name);
    s.served = switch (v.rows) {
        .r1 => &r1_served,
        .r2 => &r2_served,
        .r4 => &r4_served,
        .r8 => &r8_served,
        .r124 => &r124_served,
    };
    s.tiles = switch (v.rows) {
        .r1 => .{ .{ .size = 1, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
        .r2 => .{ .{ .size = 2, .min = 2 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
        .r4, .r124 => .{ .{ .size = 4, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
        .r8 => .{ .{ .size = 8, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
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

fn replaceAny(a: std.mem.Allocator, text: []const u8, needle: []const u8, with: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, text, needle) == null) return error.ControlNotFound;
    return std.mem.replaceOwned(u8, a, text, needle, with);
}

fn buildSource(a: std.mem.Allocator, ctl: Control) ![]u8 {
    const base = try std.mem.concat(a, u8, &.{ sources.ozaki_int8, sources.ozaki_small });
    if (ctl == .none) return base;
    defer a.free(base);
    return switch (ctl) {
        .none => unreachable,
        .mul1 => replaceAny(a, base, kept_mul1, planted_mul1),
        .rot_fixup_skip => replaceAny(a, base, kept_batch_fix, planted_batch_fix),
        .wide_lossy_guard => replaceAny(a, base, kept_wide_guard, planted_wide_guard),
    };
}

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

const BatchProj = struct {
    inner: *row.Proj,
    rig: *rig_.Rig,
    small: oz_small.Pipelines,
    y_aux: rig_.Ref = undefined,
    sc: rig_.Ref = undefined,
    v: Variant,
    name: []const u8,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !BatchProj {
        const inner = try a.create(row.Proj);
        errdefer a.destroy(inner);
        inner.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = .mul1, .out = v.out }, name);
        errdefer inner.deinit();
        const src = try buildSource(a, v.ctl);
        defer a.free(src);
        var sm = try oz_small.Pipelines.loadSource(device, src);
        errdefer sm.deinit();
        return .{ .inner = inner, .rig = &inner.rig, .small = sm, .v = v, .name = name };
    }

    pub fn deinit(p: *BatchProj) void {
        const a = p.inner.a;
        p.small.deinit();
        p.inner.deinit();
        a.destroy(p.inner);
    }

    pub fn prepare(p: *BatchProj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (fill != .nonfinite and fill != .stress) {
            if (p.v.rows == .r1 and shape.rows != 1) return false;
            if (p.v.rows == .r2 and shape.rows != 2) return false;
            if (p.v.rows == .r4 and (shape.rows < 3 or shape.rows > 4)) return false;
            if (p.v.rows == .r8 and (shape.rows < 5 or shape.rows >= 64)) return false;
        }
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        const ob: usize = if (p.v.out == .f32) 4 else 2;
        p.y_aux = try p.rig.scratch(shape.rows * shape.n * ob);
        p.sc = try p.rig.scratch(8 * shape.rows * (shape.n + shape.k) * 4 + 4096);
        if (p.v.lossy_input and fill != .nonfinite and fill != .stress) {
            const k = shape.k;
            const n = shape.n;
            const x = p.rig.bytes(p.inner.x, shape.rows * k * 2);
            fillLossyRow(std.mem.bytesAsSlice(u16, x[0 .. k * 2]));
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

    pub fn run(p: *BatchProj) !void {
        const s = p.inner.shape;
        const pass = p.rig.begin();
        if (p.v.wide_r1) {
            oz_small.small_pre.encodePre(&p.small, pass.e, p.inner.m, view(p.inner.x), view(p.inner.y), view(p.sc), @intCast(s.rows), p.v.out == .f32) catch |err|
                return p.rig.cancel(pass, err);
        } else {
            const items = [_]oz_small.WaveItem{
                .{ .m = p.inner.m, .in = view(p.inner.x), .out = view(p.y_aux), .f32_out = p.v.out == .f32 },
                .{ .m = p.inner.m, .in = view(p.inner.x), .out = view(p.inner.y), .f32_out = p.v.out == .f32 },
            };
            oz_small.encodeWave(&p.small, &p.inner.pipes, pass.e, &items, @intCast(s.rows), view(p.sc), true) catch |err|
                return p.rig.cancel(pass, err);
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *BatchProj) usize {
        return p.inner.count();
    }

    fn ensureWq(p: *BatchProj) !void {
        const s = p.inner.shape;
        if (p.inner.wq.len == s.k * s.n) return;
        if (p.inner.wq.len > 0) p.inner.a.free(p.inner.wq);
        p.inner.wq = try p.inner.a.alloc(f16, s.k * s.n);
        ex.format.unpack(p.inner.m.width, .mul1, p.inner.words, s.k / 16, s.n / 16, p.inner.wq);
    }

    fn exactBytesInto(p: *BatchProj, out_bytes: []u8) !void {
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

    pub fn reference(p: *BatchProj, want: []f64, mag: []f64) !void {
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

    pub fn simulate(p: *BatchProj, acc: c.Accum, order: g.Order, out: []f64) !void {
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

    pub fn replaced(p: *BatchProj) ![]const u8 {
        const s = p.inner.shape;
        const ob: usize = if (p.v.out == .f32) 4 else 2;
        const out_b = p.rig.bytes(p.inner.yb, s.rows * s.n * ob);
        try p.exactBytesInto(out_b);
        return out_b;
    }

    pub fn check(p: *BatchProj, at: g.Gate) !?[]const u8 {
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
            return if (saw_nf) null else "non-finite input vanished";
        }
        if (!p.v.wide_r1 and !std.mem.eql(u8, p.rig.bytes(p.y_aux, s.rows * s.n * ob), want_b)) return "batch aux mismatch";
        return if (std.mem.eql(u8, got_b, want_b)) null else "exact rounding mismatch";
    }

    pub fn kernel(p: *BatchProj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl == .none) null else .shapes };
    }

    pub fn output(p: *BatchProj) []const u8 {
        const ob: usize = if (p.v.out == .f32) 4 else 2;
        return p.rig.bytes(p.inner.y, p.inner.shape.rows * p.inner.shape.n * ob);
    }

    const vt = g.hooks(BatchProj);
};

fn wanted(only: ?[]const u8, name: []const u8) bool {
    const text = only orelse return true;
    return std.mem.indexOf(u8, name, text) != null;
}

const Op = struct { name: []const u8, v: Variant };
const ops = [_]Op{
    .{ .name = base_small ++ "r1 h10 bf16", .v = .{ .halves = 10, .out = .bf16, .rows = .r1 } },
    .{ .name = base_small ++ "r2 h10 bf16", .v = .{ .halves = 10, .out = .bf16, .rows = .r2 } },
    .{ .name = base_small ++ "r4 h10 f32", .v = .{ .halves = 10, .out = .f32, .rows = .r4 } },
    .{ .name = base_small ++ "h12 bf16", .v = .{ .halves = 12, .out = .bf16, .rows = .r124 } },
    .{ .name = base_small ++ "fixup h10 bf16", .v = .{ .halves = 10, .out = .bf16, .rows = .r124, .lossy_input = true } },
    .{ .name = base_small ++ "r1 h10 control mul1", .v = .{ .halves = 10, .out = .bf16, .rows = .r1, .ctl = .mul1 } },
    .{ .name = base_small ++ "r1 h10 control rot_fixup_skip", .v = .{ .halves = 10, .out = .bf16, .rows = .r1, .ctl = .rot_fixup_skip, .lossy_input = true } },
    .{ .name = base_small ++ "wide r1 h10 bf16", .v = .{ .wide_r1 = true, .halves = 10, .out = .bf16, .rows = .r1 } },
    .{ .name = base_small ++ "wide r1 h12 f32", .v = .{ .wide_r1 = true, .halves = 12, .out = .f32, .rows = .r1 } },
    .{ .name = base_small ++ "wide r1 fixup h10 bf16", .v = .{ .wide_r1 = true, .halves = 10, .out = .bf16, .rows = .r1, .lossy_input = true } },
    .{ .name = base_small ++ "wide r1 h10 control wide_lossy_guard", .v = .{ .wide_r1 = true, .halves = 10, .out = .bf16, .rows = .r1, .ctl = .wide_lossy_guard, .lossy_input = true } },
    .{ .name = base_small ++ "pre r4 h10 bf16", .v = .{ .wide_r1 = true, .halves = 10, .out = .bf16, .rows = .r4 } },
    .{ .name = base_small ++ "pre r8 h10 f32", .v = .{ .wide_r1 = true, .halves = 10, .out = .f32, .rows = .r8 } },
    .{ .name = base_small ++ "pre r8 h12 bf16", .v = .{ .wide_r1 = true, .halves = 12, .out = .bf16, .rows = .r8 } },
    .{ .name = base_small ++ "pre r8 h8 bf16", .v = .{ .wide_r1 = true, .halves = 8, .out = .bf16, .rows = .r8 } },
    .{ .name = base_small ++ "pre r8 fixup h8 bf16", .v = .{ .wide_r1 = true, .halves = 8, .out = .bf16, .rows = .r8, .lossy_input = true } },
    .{ .name = base_small ++ "r8 h8 bf16", .v = .{ .halves = 8, .out = .bf16, .rows = .r8 } },
    .{ .name = base_small ++ "r8 h10 bf16", .v = .{ .halves = 10, .out = .bf16, .rows = .r8 } },
    .{ .name = base_small ++ "r8 h12 f32", .v = .{ .halves = 12, .out = .f32, .rows = .r8 } },
    .{ .name = base_small ++ "pre r8 h10 control wide_lossy_guard", .v = .{ .wide_r1 = true, .halves = 10, .out = .bf16, .rows = .r8, .ctl = .wide_lossy_guard, .lossy_input = true } },
};

pub const Suite = struct {
    a: std.mem.Allocator,
    items: std.ArrayList(*BatchProj),

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a, .items = .empty };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        for (ops) |op| {
            if (!wanted(only, op.name)) continue;
            const p = try a.create(BatchProj);
            errdefer a.destroy(p);
            p.* = try BatchProj.init(a, device, queue, op.v, op.name);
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
