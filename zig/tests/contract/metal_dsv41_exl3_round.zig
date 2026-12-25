//! DeepSeek-V4.1's opt-in TF_DSV41_EXL3_ROUND kernels under the contract: each sum the exact sum rounded once.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const row = @import("metal_dsv41_exl3_row.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const nax = tf.exl3_nax;
const lane = tf.dsv41_metal.exl3_lane;
const xr = lane.round_dense;
const base = "dsv41 exl3 round ";

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// the release's dense shapes at decode's row counts (each digit tile size) and at three prompt row counts
const served = [_]c.Shape{ sh(6, 1280, 5120), sh(1, 512, 5120), sh(3, 32768, 1280), sh(11, 1024, 4096), sh(16, 5120, 8192), sh(13, 2304, 5120), sh(9, 5120, 2304), sh(16, 4096, 1280), sh(40, 512, 5120), sh(65, 1024, 4096), sh(256, 128, 256) };
// the release's 6 bpw dense shapes at decode's one row
const served_one = [_]c.Shape{ sh(1, 1280, 5120), sh(1, 512, 5120), sh(1, 32768, 1280), sh(1, 1024, 4096), sh(1, 5120, 8192), sh(1, 2304, 5120), sh(1, 5120, 2304), sh(1, 4096, 1280) };
const rule = "IEEE's value of the plain sum: a NaN, Inf * 0 or Infs of both signs give the NaN 0x7fc00000, Infs of one sign it";

/// One edit of a kernel source for a planted control; the text must hold `from` exactly once.
const Edit = struct { from: []const u8, to: []const u8 };
const Plant = struct { gate: g.Gate, units: ?Edit = null, wide: ?Edit = null };

/// A registration: width, output, the wide (`direct`) or one-row (`one`) kernel on every row, a control's edits.
pub const Variant = struct { halves: u16, out: ex.Output = .bf16, direct: bool = false, one: bool = false, plant: ?Plant = null };

pub fn spec(v: Variant, name: []const u8) c.Spec {
    var s = row.spec(.{ .halves = v.halves, .book = .mcg, .out = v.out }, name);
    // not main's bits: the launch is checked against the host's integer sums, rounded once (`Proj.check`)
    s.replaces = null;
    s.tiles = .{ .{ .size = 16, .step = 4, .min = 1 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 512, .step = 256, .min = 256 } };
    s.served = &served;
    if (v.one) {
        s.tiles[0] = .{};
        s.served = &served_one;
    }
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

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

pub const Proj = struct {
    /// main's own registration: every gate's inputs, main's pipelines for the rotations, the float64 reference
    inner: *row.Proj,
    rig: *rig_.Rig,
    lane: xr.Lane,
    v: Variant,
    name: []const u8,
    work: rig_.Ref = undefined,
    /// the host's sums of the last run, and main's rotate_out of them
    plane: rig_.Ref = undefined,
    want: rig_.Ref = undefined,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        const inner = try a.create(row.Proj);
        errdefer a.destroy(inner);
        inner.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = .mcg, .out = v.out }, name);
        errdefer inner.deinit();
        var l = try xr.Lane.load(device, &inner.pipes);
        errdefer l.deinit();
        if (v.plant) |pl| {
            const units = try edited(a, xr.units_text, pl.units);
            defer a.free(units);
            const wide = try edited(a, xr.wide_text, pl.wide);
            defer a.free(wide);
            const planted = try xr.Pipes.loadSource(device, units, wide);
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

    fn es(p: *const Proj) usize {
        return if (p.v.out == .f32) 4 else 2;
    }

    /// The copy is made here, as load makes it; the last one goes first (a copy is known by its trellis's address).
    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows > xr.max_rows or !xr.eligibleShape(shape.k, shape.n, .mcg, p.v.halves)) return false;
        p.lane.copies.clear();
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        if (p.v.one and !xr.rowTakes(p.inner.m, 1)) return false;
        if (try p.lane.repack(p.inner.a, p.rig.device, &.{p.inner.m}) != 1) return error.Exl3RoundCopyMissing;
        p.work = try p.rig.scratch(try xr.span(shape.k, shape.n, shape.rows));
        p.plane = try p.rig.scratch(shape.rows * shape.n * 4);
        p.want = try p.rig.scratch(shape.rows * shape.n * p.es());
        return true;
    }

    fn rows(p: *const Proj) ex.Rows {
        const s = p.inner.shape;
        return .{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = p.v.out };
    }

    /// The lane's launch as decode and a prompt issue it; `direct`: main's rotations around the wide kernel.
    pub fn run(p: *Proj) !void {
        const m = p.inner.m;
        const n: u32 = @intCast(p.inner.shape.rows);
        const ent = p.lane.find(m) orelse return error.Exl3RoundCopyMissing;
        const pass = p.rig.begin();
        if (p.v.direct) {
            nax.encodeRotateIn(&p.inner.pipes, pass.e, m, view(p.inner.x), view(p.work), p.rows()) catch |err| return p.rig.cancel(pass, err);
            pass.e.barrier();
            const v = p.lane.sumsOf(pass.e, m, ent, n, ref(p.work), .direct) catch |err| return p.rig.cancel(pass, err);
            nax.encodeRotateOut(&p.inner.pipes, pass.e, m, .{ .buffer = p.work.buf, .offset = p.work.off + v.sums }, view(p.inner.y), p.rows()) catch |err| return p.rig.cancel(pass, err);
        } else {
            const item: lane.Wave = .{ .m = m, .in = ref(p.inner.x), .out = ref(p.inner.y), .f32_out = p.v.out == .f32 };
            // the one-row kernel rotates in its own memory: main's rotate_in leaves the rows for `check`
            if (p.v.one or xr.rowTakes(m, n)) {
                nax.encodeRotateIn(&p.inner.pipes, pass.e, m, view(p.inner.x), view(p.work), p.rows()) catch |err| return p.rig.cancel(pass, err);
                pass.e.barrier();
            }
            if (p.v.one) {
                // each row of the shape is a launch of its own, as decode issues it; then main's rotate_out of all
                var v = xr.Slices.of(m.k, m.n, n) catch |err| return p.rig.cancel(pass, err);
                const all = v.sums;
                for (0..n) |r| {
                    const one: lane.Wave = .{ .m = m, .in = .{ .buf = p.inner.x.buf, .off = p.inner.x.off + r * m.k * 2 }, .out = item.out };
                    v.sums = all + r * m.n * 4;
                    p.lane.row(pass.e, one, ref(p.work), v, false) catch |err| return p.rig.cancel(pass, err);
                }
                pass.e.barrier();
                nax.encodeRotateOut(&p.inner.pipes, pass.e, m, .{ .buffer = p.work.buf, .offset = p.work.off + all }, view(p.inner.y), p.rows()) catch |err| return p.rig.cancel(pass, err);
                return p.rig.finish(pass);
            }
            p.lane.wave(&p.inner.pipes, pass.e, &.{item}, &.{ent}, n, ref(p.work), true) catch |err| return p.rig.cancel(pass, err);
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Proj) usize {
        return p.inner.count();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        return p.inner.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.inner.simulate(acc, order, out);
    }

    /// Each sum's fp32 bits against the host's, then the bytes against main's rotate_out of those sums.
    pub fn check(p: *Proj, at: g.Gate) !?[]const u8 {
        const s = p.inner.shape;
        const a = p.inner.a;
        const wf = try a.alloc(f16, s.k * s.n);
        defer a.free(wf);
        const w = try a.alloc(i16, s.k * s.n);
        defer a.free(w);
        xr.check.integers(p.inner.m.width, p.inner.words, s.k, s.n, wf, w);
        const v = try xr.Slices.of(s.k, s.n, s.rows);
        const x = std.mem.bytesAsSlice(u16, p.rig.bytes(p.work, s.rows * s.k * 2));
        const got = std.mem.bytesAsSlice(u32, p.rig.bytes(.{ .buf = p.work.buf, .off = p.work.off + v.sums }, s.rows * s.n * 4));
        const sums = std.mem.bytesAsSlice(u32, p.rig.bytes(p.plane, s.rows * s.n * 4));
        var wrong: usize = 0;
        var first: usize = 0;
        for (0..s.rows) |r| for (0..s.n) |j| {
            const i = r * s.n + j;
            sums[i] = xr.check.rounded(@alignCast(x[r * s.k ..][0..s.k]), w, s.n, j);
            if (got[i] != sums[i]) {
                if (wrong == 0) first = i;
                wrong += 1;
            }
        };
        if (wrong > 0) return try std.fmt.bufPrint(&p.msg, "{d} of {d} sums are not the exact sum rounded once; first at row {d} column {d}: {x:0>8} where the host gives {x:0>8}", .{ wrong, got.len, first / s.n, first % s.n, got[first], sums[first] });
        const pass = p.rig.begin();
        nax.encodeRotateOut(&p.inner.pipes, pass.e, p.inner.m, view(p.plane), view(p.want), p.rows()) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
        const out = try p.rig.outputBytes();
        const want = p.rig.bytes(p.want, out.len);
        if (std.mem.indexOfDiff(u8, out, want)) |i| return try std.fmt.bufPrint(&p.msg, "byte {d} of {d} differs from main's rotate_out of the host's sums", .{ i, out.len });
        if (at != .nonfinite) return null;
        const elem = spec(p.v, p.name).out;
        for (0..p.count()) |i| if (c.classOf(c.read(elem, out, i)) != .finite) return null;
        return try std.fmt.bufPrint(&p.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.plant) |pl| pl.gate else null };
    }

    const vt = g.hooks(Proj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const round_down: Edit = .{ .from = "if (rem > hb || (rem == hb && (keep & 1ul))) ++keep;\n  const float r = float(uint(keep)) * tf_dsv41_x3x_pow2", .to = "const float r = float(uint(keep)) * tf_dsv41_x3x_pow2" };
    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 12 }, .name = base ++ "tf_dsv41_x3r mcg 6-bit: clear, prep, tf_dsv41_x3r_12_1 to _4, wide" },
        .{ .v = .{ .halves = 16, .out = .f32 }, .name = base ++ "tf_dsv41_x3r mcg 8-bit fp32 out: clear, prep, tf_dsv41_x3r_16_1 to _4, wide" },
        .{ .v = .{ .halves = 12, .out = .f32, .direct = true }, .name = base ++ "tf_dsv41_x3r_wide mcg 6-bit fp32 out, every row" },
        .{ .v = .{ .halves = 16, .direct = true }, .name = base ++ "tf_dsv41_x3r_wide mcg 8-bit, every row" },
        .{ .v = .{ .halves = 12, .one = true }, .name = base ++ "tf_dsv41_x3r_row mcg 6-bit, one row" },
        .{ .v = .{ .halves = 12, .out = .f32, .one = true, .plant = .{ .gate = .shapes, .wide = .{ .from = "TF_DSV41_X3R_MAC(s1, x3, 7);", .to = "" } } }, .name = base ++ "control: tf_dsv41_x3r_row without one product in sixteen" },
        .{ .v = .{ .halves = 12, .one = true, .plant = .{ .gate = .nonfinite, .wide = .{ .from = "& 31u) >= 22u); }", .to = "& 31u) >= 99u); }" } } }, .name = base ++ "control: tf_dsv41_x3r_row flags no row, so a NaN or Inf row keeps its int64 sums" },
        .{ .v = .{ .halves = 12, .plant = .{ .gate = .shapes, .units = round_down } }, .name = base ++ "control: the tensor kernels' sums rounded toward zero" },
        .{ .v = .{ .halves = 16, .out = .f32, .plant = .{ .gate = .shapes, .units = .{ .from = "      v = (v - c) >> 8;\n      }\n    }\n    #pragma clang loop unroll(full)\n    for (uint d = 0u; d < 4u; ++d) {\n      const ulong at", .to = "      v = (v - c) >> 9;\n      }\n    }\n    #pragma clang loop unroll(full)\n    for (uint d = 0u; d < 4u; ++d) {\n      const ulong at" } } }, .name = base ++ "control: tf_dsv41_x3r_prep's digits of x in base 512" },
        .{ .v = .{ .halves = 12, .plant = .{ .gate = .nonfinite, .units = .{ .from = "      bad |= uint(e >= 22u || xi > 0x7F7F7F7Fu);\n", .to = "" } } }, .name = base ++ "control: no row flagged, so a NaN or Inf row keeps its int8 sums" },
        .{ .v = .{ .halves = 12, .plant = .{ .gate = .nonfinite, .wide = .{ .from = "y = as_type<float>(0x7FC00000u);\n  else if (f & 2u)", .to = "y = 0.0f;\n  else if (f & 2u)" } } }, .name = base ++ "control: tf_dsv41_x3r_wide gives a NaN row zeros" },
        .{ .v = .{ .halves = 12, .out = .f32, .direct = true, .plant = .{ .gate = .shapes, .wide = .{ .from = "sl += (X & 0xFFFFFl) * n;", .to = "" } } }, .name = base ++ "control: tf_dsv41_x3r_wide without its low limb" },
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

test "dsv41 exl3 suite: a failed allocation at each step of the round lane's create, a control's text included, frees all" {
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
        // the control with an edited wide source: a failure after its lane loaded unwinds lane and rig
        const s = Suite.create(a, device, queue, &kernels, "low limb") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer s.destroy();
        try std.testing.expectEqual(@as(usize, 1), s.probes.items.len);
        try std.testing.expect(fail_index >= 3);
        break;
    }
}
