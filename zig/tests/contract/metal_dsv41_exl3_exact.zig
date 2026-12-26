//! DeepSeek-V4.1's opt-in TF_DSV41_EXL3_EXACT kernels under the contract: the default walk's bytes, and the norms.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const row = @import("metal_dsv41_exl3_row.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const lane = tf.dsv41_metal.exl3_lane;
const xd = lane.exact_dense;
const base = "dsv41 exl3 exact ";

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// decode's dense shapes of the release at rows of each digit tile count (1-4, 5-8, 9-12, 13-16 rows)
const served = [_]c.Shape{ sh(6, 1280, 5120), sh(1, 512, 5120), sh(3, 32768, 1280), sh(11, 1024, 4096), sh(16, 5120, 8192), sh(13, 2304, 5120), sh(9, 5120, 2304), sh(16, 4096, 1280) };
const served_norms = [_]c.Shape{ sh(1, 1280, 5120), sh(1, 32768, 1280), sh(1, 5120, 8192) };
const rule = "the default walk's bytes on the same inputs: a NaN and both infinities in x reach the outputs as its do";
const rule_norms = "no float input: each norm is at least the float64 norm of the column's weights * 2^13 and within 0.3% of it";

/// One edit of a kernel source for a planted control; the text must hold `from` exactly once.
const Edit = struct { from: []const u8, to: []const u8 };
const Plant = struct { gate: g.Gate, units: ?Edit = null, walk: ?Edit = null };

/// A registration: the width, the output, the column norms alone or a whole launch, and a control's edits.
pub const Variant = struct { halves: u16, out: ex.Output = .bf16, norms: bool = false, plant: ?Plant = null };

const all_redone: Edit = .{ .from = "const float E = open ? INFINITY : cert;", .to = "const float E = INFINITY + 0.0f * cert;" };
const cert_off: Edit = .{ .from = all_redone.from, .to = "const float E = (broken || !lay) ? INFINITY : 0.0f * colW[col];" };

fn noDepth(_: c.Shape) usize {
    return 0;
}

pub fn spec(v: Variant, name: []const u8) c.Spec {
    const tiles_nk = [2]c.Tile{ .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 512, .step = 256, .min = 256 } };
    if (v.norms) return .{
        .name = name,
        // integer sums of squares in 64 bits, then one fp32 square root
        .accum = .none,
        .depth = noDepth,
        .out = .f32,
        .nan = .{ .stated = rule_norms },
        .tiles = .{ .{}, tiles_nk[0], tiles_nk[1] },
        .served = &served_norms,
    };
    var s = row.spec(.{ .halves = v.halves, .book = .mcg, .out = v.out, .split = xd.slices, .walk_rows = true }, name);
    s.replaces = "tf_exl3_matmul_row_walk (the default lane at 16 slices, each row its own launch)";
    s.tiles = .{ .{ .size = 4, .step = 1, .min = 1 }, tiles_nk[0], tiles_nk[1] };
    s.served = &served;
    s.nan = .{ .stated = rule };
    return s;
}

fn edited(a: std.mem.Allocator, text: []const u8, e: ?Edit) ![]u8 {
    const ed = e orelse return a.dupe(u8, text);
    if (std.mem.count(u8, text, ed.from) != 1) return error.ControlNotPlanted;
    return std.mem.replaceOwned(u8, a, text, ed.from, ed.to);
}

fn ref(r: rig_.Ref) @FieldType(lane.Wave, "in") {
    return .{ .buf = r.buf, .off = r.off };
}

pub const Proj = struct {
    /// main's own registration: the inputs of every gate, the walk's bytes, the float64 reference
    inner: *row.Proj,
    rig: *rig_.Rig,
    lane: xd.Lane,
    v: Variant,
    name: []const u8,
    work: rig_.Ref = undefined,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        const inner = try a.create(row.Proj);
        errdefer a.destroy(inner);
        inner.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = .mcg, .out = v.out, .split = xd.slices, .walk_rows = true }, name);
        errdefer inner.deinit();
        var l = try xd.Lane.load(device, &inner.pipes);
        errdefer l.deinit();
        if (v.plant) |pl| {
            const units = try edited(a, xd.units_text, pl.units);
            defer a.free(units);
            const walk = try edited(a, xd.walk_text, pl.walk);
            defer a.free(walk);
            const planted = try xd.Pipes.loadSource(device, units, walk);
            l.pipes.deinit();
            l.pipes = planted;
        }
        return .{ .inner = inner, .rig = &inner.rig, .lane = l, .v = v, .name = name };
    }

    pub fn deinit(p: *Proj) void {
        p.lane.deinit();
        const a = p.inner.a;
        p.inner.deinit();
        a.destroy(p.inner);
    }

    /// The copy and the norms are made here, as load makes them; a norms registration makes its norms in `run`.
    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows > xd.tier_rows or !xd.eligibleShape(shape.k, shape.n, .mcg, p.v.halves)) return false;
        p.lane.clear();
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        if (p.v.norms) {
            p.work = try p.rig.output(shape.n * 4);
            return true;
        }
        try p.lane.repack(p.inner.a, p.rig.device, &.{p.inner.m});
        p.work = try p.rig.scratch(try xd.span(shape.k, shape.n, shape.rows));
        return true;
    }

    /// The lane's own launch whatever the row count (decode's choice by speed is left out), or the norms kernel.
    pub fn run(p: *Proj) !void {
        const m = p.inner.m;
        const pass = p.rig.begin();
        if (p.v.norms) {
            p.lane.encodeNorms(pass.e, m, ref(p.work)) catch |err| return p.rig.cancel(pass, err);
        } else {
            const ent = p.lane.find(m) orelse return p.rig.cancel(pass, error.Exl3ExactCopyMissing);
            const item: lane.Wave = .{ .m = m, .in = ref(p.inner.x), .out = ref(p.inner.y), .f32_out = p.v.out == .f32 };
            p.lane.wave(&p.inner.pipes, pass.e, &.{item}, &.{ent}, @intCast(p.inner.shape.rows), ref(p.work), true) catch |err| return p.rig.cancel(pass, err);
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return if (p.v.norms) p.inner.shape.n else p.inner.count();
    }

    pub fn replaced(p: *Proj) ![]const u8 {
        return p.inner.replaced();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        if (p.v.norms) return error.OwnCheck;
        return p.inner.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.inner.simulate(acc, order, out);
    }

    /// Gate 1 of a launch: the walk's bytes with a non-finite output among them. A norms run: each column's bound.
    pub fn check(p: *Proj, at: g.Gate) !?[]const u8 {
        if (!p.v.norms) return p.inner.check(at);
        const s = p.inner.shape;
        const a = p.inner.a;
        const wq = try a.alloc(f16, s.k * s.n);
        defer a.free(wq);
        ex.format.unpack(p.inner.m.width, .mcg, p.inner.words, s.k / 16, s.n / 16, wq);
        const got = std.mem.bytesAsSlice(f32, p.rig.bytes(p.work, s.n * 4));
        for (0..s.n) |j| {
            var sum: u64 = 0;
            for (0..s.k) |q| {
                const n: i64 = @intFromFloat(@as(f64, wq[q * s.n + j]) * 8192);
                sum += @intCast(n * n);
            }
            const low = @sqrt(@as(f64, @floatFromInt(sum)));
            const v: f64 = got[j];
            if (!(v >= low and v <= low * 1.003)) return try std.fmt.bufPrint(&p.msg, "column {d}: norm {e:.8} where float64 gives {e:.8}", .{ j, v, low });
        }
        return null;
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.plant) |pl| pl.gate else null };
    }

    const vt = g.hooks(Proj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 12 }, .name = base ++ "tf_dsv41_x3x mcg 6-bit: prep, tf_dsv41_x3x_12_1 to _4, redo" },
        .{ .v = .{ .halves = 16, .out = .f32 }, .name = base ++ "tf_dsv41_x3x mcg 8-bit fp32 out: prep, tf_dsv41_x3x_16_1 to _4, redo" },
        .{ .v = .{ .halves = 12, .norms = true }, .name = base ++ "tf_dsv41_x3x_colnorm mcg 6-bit" },
        .{ .v = .{ .halves = 16, .norms = true }, .name = base ++ "tf_dsv41_x3x_colnorm mcg 8-bit" },
        .{ .v = .{ .halves = 12, .plant = .{ .gate = .nonfinite, .units = cert_off } }, .name = base ++ "control: the certificate off, so a NaN or Inf row keeps its int8 sums" },
        .{ .v = .{ .halves = 12, .plant = .{ .gate = .shapes, .units = .{ .from = "      v = (v - c) >> 8;", .to = "      v = (v - c) >> 9;" } } }, .name = base ++ "control: tf_dsv41_x3x_prep's digits of x in base 512" },
        .{ .v = .{ .halves = 16, .out = .f32, .plant = .{ .gate = .shapes, .units = .{ .from = "        v += p;", .to = "        v += p + (1l << 24);" } } }, .name = base ++ "control: the int8 sums 2^-13 too large" },
        .{ .v = .{ .halves = 12, .plant = .{ .gate = .shapes, .units = all_redone, .walk = .{ .from = "a.n + col] = high + low;", .to = "a.n + col] = high;" } } }, .name = base ++ "control: every sum redone and tf_dsv41_x3x_redo's fold without its low part" },
        .{ .v = .{ .halves = 12, .norms = true, .plant = .{ .gate = .shapes, .walk = .{ .from = "* 1.002f;", .to = "* 0.998f;" } } }, .name = base ++ "control: tf_dsv41_x3x_colnorm's norms 0.2% short" },
    };

    /// The lane loads on tensor units alone, so a GPU without them registers nothing here.
    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};

test "dsv41 exl3 suite: a failed allocation at each step of the exact lane's create, a control's text included, frees all" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        const a = failing.allocator();
        var kernels: std.ArrayList(g.Kernel) = .empty;
        defer kernels.deinit(a);
        // a launch registration and the control with two edited sources, so its failures unwind the first
        const s = Suite.create(a, device, queue, &kernels, "redo") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer s.destroy();
        try std.testing.expectEqual(@as(usize, 3), s.probes.items.len);
        try std.testing.expect(fail_index >= 6);
        break;
    }
}
