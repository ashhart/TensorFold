//! Grouped EXL3 MoE on Metal 4 tensor units: parity with the fast routed lane within derived bounds, mixed widths.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const d = @import("exl3_derived_bounds.zig");
const ref = @import("exl3_tensorops_moe_ref.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const fast = tf.exl3_fast;
const lane = tf.dsv41_metal.exl3_lane;
const moe = tf.exl3_tensorops_moe;
const fmt = ex.format;
const base = "dsv41 exl3 tensorops moe ";
const experts = 16;
const picks = 6;
const control_from = "0x83DCD12Du";
const control_to = "0x83DCD12Eu";

const Kind = enum { gate, up, down };
const Mode = enum { low, high, books, control, tail };
const Variant = struct { mode: Mode = .low };

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const served = [_]c.Shape{sh(16, 256, 512)};
const why = "fp32 tensor sums of fp16 terms through the fused MoE epilogues, which share the fast routed kernels' act_quant grid";

fn depth(s: c.Shape) usize {
    return s.k + 32;
}

/// Gate 3 holds the lane to float64 where its rounding can reach, within derived bounds of the fast kernels elsewhere.
pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        // the reference is the fast kernels' own bf16 output: one rounding to the output's type before the last one
        .mids = 1,
        .out = .bf16,
        .nan = .{ .stated = "the routed and shared outputs match the fast kernels, NaN for NaN" },
        .tiles = .{ .{}, .{}, .{} },
        .served = &served,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = why },
    };
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn dim(kind: Kind, hidden: usize, width: usize) struct { k: usize, n: usize } {
    return if (kind == .down) .{ .k = width, .n = hidden } else .{ .k = hidden, .n = width };
}

fn halvesFor(mode: Mode, kind: Kind, e: usize) u16 {
    const kk = @backingInt(kind);
    return switch (mode) {
        .low => if ((e + kk) % 2 == 0) 4 else 6,
        .high => switch ((e + kk) % 3) {
            0 => 8,
            1 => 10,
            else => 12,
        },
        .books, .control, .tail => switch ((e + kk) % 5) {
            0 => 4,
            1 => 6,
            2 => 8,
            3 => 10,
            else => 12,
        },
    };
}

fn bookFor(mode: Mode, kind: Kind, e: usize) fmt.Codebook {
    if (mode != .books) return .mul1;
    return switch ((e + @backingInt(kind)) % 3) {
        0 => .mul1,
        1 => .mcg,
        else => .inst3,
    };
}

const Diff = struct { max_abs: f64, rel: f64, nonfinite: usize, bad: usize, exact: usize, moved: usize = 0 };

const Uploaded = struct {
    descs: rig_.Ref,
    refs: [3][experts][4]rig_.Ref,
};

pub const Proj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    rrig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: lane.Pipes,
    shape: c.Shape = undefined,
    msg: [192]u8 = undefined,
    words: [3][experts][]i16 = undefined,
    su: [3][experts][]f16 = undefined,
    sv: [3][experts][]f16 = undefined,
    bias: [3][experts][]f16 = undefined,
    backing: std.ArrayList(mtl.Buffer) = .empty,
    ref_backing: std.ArrayList(mtl.Buffer) = .empty,
    gpu_refs: [3][experts][4]rig_.Ref = undefined,
    ref_gpu_refs: [3][experts][4]rig_.Ref = undefined,
    descs: rig_.Ref = undefined,
    ref_descs: rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    picks_ref: rig_.Ref = undefined,
    wts_ref: rig_.Ref = undefined,
    shared: rig_.Ref = undefined,
    act: rig_.Ref = undefined,
    eout: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    r_x: rig_.Ref = undefined,
    r_picks: rig_.Ref = undefined,
    r_wts: rig_.Ref = undefined,
    r_shared: rig_.Ref = undefined,
    r_scratch: rig_.Ref = undefined,
    r_y: rig_.Ref = undefined,
    x_h: []u16 = &.{},
    ids_h: []u32 = &.{},
    wts_h: []f32 = &.{},
    shared_h: []u16 = &.{},
    last: ref.Diff = .{ .max_abs = 0, .rel = 0, .nonfinite = 0, .bad = 0, .exact = 0 },
    halves: [3][experts]u16 = @splat(@splat(0)),
    books: [3][experts]fmt.Codebook = @splat(@splat(.mul1)),
    wq: [3][experts][]f16 = @splat(@splat(&.{})),
    tab: [3]ref.Table = undefined,
    rep: ref.Report = .{},
    xrot_t: []f16 = &.{},

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .rrig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        for (0..3) |k| for (0..experts) |e| {
            p.words[k][e] = &.{};
            p.su[k][e] = &.{};
            p.sv[k][e] = &.{};
            p.bias[k][e] = &.{};
        };
        p.pipes = try lane.Pipes.loadWith(device, .{ .fast_moe = true, .prefill_tensorops = true });
        errdefer p.pipes.deinit();
        if (v.mode == .control) {
            const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_tensorops_moe, control_from, control_to);
            defer a.free(text);
            if (std.mem.eql(u8, text, sources.core_exl3_tensorops_moe)) return error.ControlNotPlanted;
            p.pipes.tensorops_moe.?.deinit();
            p.pipes.tensorops_moe = try moe.Pipelines.loadSource(device, text);
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        p.drop();
        p.backing.deinit(p.a);
        p.ref_backing.deinit(p.a);
        p.pipes.deinit();
        p.rig.deinit();
        p.rrig.deinit();
    }

    fn drop(p: *Proj) void {
        for (0..3) |k| for (0..experts) |e| {
            p.a.free(p.words[k][e]);
            p.a.free(p.su[k][e]);
            p.a.free(p.sv[k][e]);
            p.a.free(p.bias[k][e]);
            p.words[k][e] = &.{};
            p.su[k][e] = &.{};
            p.sv[k][e] = &.{};
            p.bias[k][e] = &.{};
        };
        p.a.free(p.x_h);
        p.a.free(p.ids_h);
        p.a.free(p.wts_h);
        p.a.free(p.shared_h);
        p.x_h = &.{};
        p.ids_h = &.{};
        p.wts_h = &.{};
        p.shared_h = &.{};
        for (&p.wq) |*kind| for (kind) |*w| {
            p.a.free(w.*);
            w.* = &.{};
        };
        p.a.free(p.xrot_t);
        p.xrot_t = &.{};
        p.backing.clearRetainingCapacity();
        p.ref_backing.clearRetainingCapacity();
        p.rig.reset();
        p.rrig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.name), .ctx = p, .vt = &vt, .control = if (p.v.mode == .control) .shapes else null };
    }

    const vt = g.hooks(Proj);

    pub fn matrix(p: *const Proj, r: *const [3][experts][4]rig_.Ref, kind: Kind, e: usize) ex.Matrix {
        const dm = dim(kind, p.shape.k, p.shape.n);
        const m = r[@backingInt(kind)][e];
        return .{
            .trellis = view(m[0]),
            .suh = view(m[1]),
            .svh = view(m[2]),
            .bias = if (p.bias[@backingInt(kind)][e].len != 0) view(m[3]) else null,
            .k = dm.k,
            .n = dm.n,
            .width = .{ .halves = halvesFor(p.v.mode, kind, e) },
            .codebook = bookFor(p.v.mode, kind, e),
        };
    }

    fn upload(p: *Proj, r: *rig_.Rig, backing: *std.ArrayList(mtl.Buffer)) !Uploaded {
        var refs: [3][experts][4]rig_.Ref = undefined;
        var desc: [3 * experts]ex.ExpertDescriptor = undefined;
        for (0..3) |kk| {
            const kind: Kind = @fromBackingInt(@intCast(kk));
            for (0..experts) |e| {
                const w = try r.input(std.mem.sliceAsBytes(p.words[kk][e]));
                const su = try r.input(std.mem.sliceAsBytes(p.su[kk][e]));
                const sv = try r.input(std.mem.sliceAsBytes(p.sv[kk][e]));
                refs[kk][e][0] = w;
                refs[kk][e][1] = su;
                refs[kk][e][2] = sv;
                refs[kk][e][3] = if (p.bias[kk][e].len != 0) try r.input(std.mem.sliceAsBytes(p.bias[kk][e])) else w;
                for ([_]rig_.Ref{ w, su, sv, refs[kk][e][3] }) |x| try backing.append(p.a, x.buf);
                desc[kk * experts + e] = try ex.descriptor(p.matrix(&refs, kind, e));
            }
        }
        return .{ .descs = try r.input(std.mem.sliceAsBytes(&desc)), .refs = refs };
    }

    pub fn descView(p: *const Proj, base_ref: rig_.Ref, kind: usize) ex.View {
        _ = p;
        return .{ .buffer = base_ref.buf, .offset = base_ref.off + kind * experts * @sizeOf(ex.ExpertDescriptor) };
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 2049 or shape.k == 0 or shape.n == 0) return false;
        if (shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const slots = shape.rows * picks;
        p.x_h = try p.a.alloc(u16, shape.rows * shape.k);
        p.ids_h = try p.a.alloc(u32, slots);
        p.wts_h = try p.a.alloc(f32, slots);
        p.shared_h = try p.a.alloc(u16, shape.rows * shape.k);
        for (0..3) |kk| {
            const kind: Kind = @fromBackingInt(@intCast(kk));
            const dm = dim(kind, shape.k, shape.n);
            for (0..experts) |e| {
                const width = fmt.Width{ .halves = halvesFor(p.v.mode, kind, e) };
                p.words[kk][e] = try p.a.alloc(i16, (dm.k / 16) * (dm.n / 16) * width.tileWords());
                p.su[kk][e] = try p.a.alloc(f16, dm.k);
                p.sv[kk][e] = try p.a.alloc(f16, dm.n);
                if ((e + kk) % 4 == 0) p.bias[kk][e] = try p.a.alloc(f16, dm.n);
                if (fill == .stress) {
                    @memset(p.words[kk][e], 0);
                    @memset(p.su[kk][e], 1);
                    @memset(p.sv[kk][e], 1);
                    @memset(p.bias[kk][e], 0);
                } else {
                    for (p.words[kk][e]) |*w| w.* = rng.int(i16);
                    for (p.su[kk][e]) |*s| s.* = @floatCast(rng.float(f32) * 2 - 1);
                    for (p.sv[kk][e]) |*s| s.* = @floatCast(rng.float(f32) * 2 - 1);
                    for (p.bias[kk][e]) |*s| s.* = @floatCast(rng.float(f32) * 2 - 1);
                }
            }
        }
        for (p.x_h) |*v| v.* = c.toBf16(if (fill == .stress) 0.25 else rng.float(f32) * 2 - 1);
        for (p.shared_h) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        const used: u32 = if (p.v.mode == .low) experts - 2 else experts;
        for (0..slots) |i| {
            const row = i / picks;
            const pick = i % picks;
            p.ids_h[i] = @intCast((row * 5 + pick * 3 + row / 4) % used);
            p.wts_h[i] = 0.1 + 0.8 * rng.float(f32);
        }
        if (fill == .nonfinite and shape.rows >= 4) {
            p.x_h[shape.k + 3] = 0x7fc0;
            p.x_h[2 * shape.k + 5] = 0x7f80;
            p.x_h[3 * shape.k + 9] = 0xff80;
        }
        const mine = try p.upload(&p.rig, &p.backing);
        const theirs = try p.upload(&p.rrig, &p.ref_backing);
        p.descs = mine.descs;
        p.gpu_refs = mine.refs;
        p.ref_descs = theirs.descs;
        p.ref_gpu_refs = theirs.refs;
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.x_h));
        p.picks_ref = try p.rig.input(std.mem.sliceAsBytes(p.ids_h));
        p.wts_ref = try p.rig.input(std.mem.sliceAsBytes(p.wts_h));
        p.shared = try p.rig.input(std.mem.sliceAsBytes(p.shared_h));
        p.act = try p.rig.scratch(slots * shape.n * 2);
        p.eout = try p.rig.scratch(@max(2 * slots * shape.n, slots * shape.k) * 2);
        p.y = try p.rig.output(shape.rows * shape.k * 2);
        p.r_x = try p.rrig.input(std.mem.sliceAsBytes(p.x_h));
        p.r_picks = try p.rrig.input(std.mem.sliceAsBytes(p.ids_h));
        p.r_wts = try p.rrig.input(std.mem.sliceAsBytes(p.wts_h));
        p.r_shared = try p.rrig.input(std.mem.sliceAsBytes(p.shared_h));
        p.r_scratch = try p.rrig.scratch(try fast.moeScratchBytes(shape.k, shape.n, slots));
        p.r_y = try p.rrig.output(shape.rows * shape.k * 2);
        p.rep = .{};
        for (0..3) |kk| {
            const kind: Kind = @fromBackingInt(@intCast(kk));
            const dm = dim(kind, shape.k, shape.n);
            for (0..experts) |e| {
                p.halves[kk][e] = halvesFor(p.v.mode, kind, e);
                p.books[kk][e] = bookFor(p.v.mode, kind, e);
            }
            p.tab[kk] = .{ .a = p.a, .k = dm.k, .n = dm.n, .words = &p.words[kk], .su = &p.su[kk], .sv = &p.sv[kk], .bias = &p.bias[kk], .halves = &p.halves[kk], .books = &p.books[kk], .wq = &p.wq[kk] };
        }
        p.xrot_t = try p.a.alloc(f16, slots * shape.n);
        try p.runFast();
        return true;
    }

    fn runFast(p: *Proj) !void {
        if (p.v.mode == .tail) return;
        const pass = p.rrig.begin();
        for (p.ref_backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
        const fp = if (p.pipes.fast) |*q| q else return error.FastPipelinesMissing;
        const t: lane.ExpertTables = .{
            .gate = .{ .buf = p.ref_descs.buf, .off = p.ref_descs.off },
            .up = .{ .buf = p.ref_descs.buf, .off = p.ref_descs.off + experts * @sizeOf(ex.ExpertDescriptor) },
            .down = .{ .buf = p.ref_descs.buf, .off = p.ref_descs.off + 2 * experts * @sizeOf(ex.ExpertDescriptor) },
            .count = @as(u32, experts),
        };
        try lane.expertsFast(fp, pass.e, .{ .buf = p.r_x.buf, .off = p.r_x.off }, t, .{ .buf = p.r_picks.buf, .off = p.r_picks.off }, .{ .buf = p.r_wts.buf, .off = p.r_wts.off }, .{ .buf = p.r_shared.buf, .off = p.r_shared.off }, .{ .buf = p.r_y.buf, .off = p.r_y.off }, .{ .buf = p.r_scratch.buf, .off = p.r_scratch.off }, @intCast(p.shape.rows), @intCast(p.shape.k), @intCast(p.shape.n), picks, 10.0, true);
        try p.rrig.finish(pass);
    }

    fn tables(p: *const Proj) lane.ExpertTables {
        const one = experts * @sizeOf(ex.ExpertDescriptor);
        return .{ .gate = .{ .buf = p.descs.buf, .off = p.descs.off }, .up = .{ .buf = p.descs.buf, .off = p.descs.off + one }, .down = .{ .buf = p.descs.buf, .off = p.descs.off + 2 * one }, .count = experts };
    }

    fn tensorCall(p: *Proj, e: mtl.ComputeEncoder, rows: u32, hidden: u32, width: u32) !bool {
        return lane.expertsTensorOps(&p.pipes, e, .{ .buf = p.x.buf, .off = p.x.off }, p.tables(), .{ .buf = p.picks_ref.buf, .off = p.picks_ref.off }, .{ .buf = p.wts_ref.buf, .off = p.wts_ref.off }, .{ .buf = p.shared.buf, .off = p.shared.off }, .{ .buf = p.y.buf, .off = p.y.off }, .{ .buf = p.act.buf, .off = p.act.off }, .{ .buf = p.eout.buf, .off = p.eout.off }, rows, hidden, width, picks, 10.0, true);
    }

    pub fn run(p: *Proj) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        for (p.backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
        if (s.rows < 16) {
            const mp = p.pipes.tensorops_moe orelse return error.TensorOpsMoEMissing;
            try moe.encodeLaunch(&mp, pass.e, p.descView(p.descs, 0), p.descView(p.descs, 1), p.descView(p.descs, 2), view(p.picks_ref), view(p.wts_ref), view(p.shared), view(p.x), view(p.act), view(p.eout), view(p.y), .{
                .rows = @intCast(s.rows),
                .experts = experts,
                .picks = picks,
                .hidden = @intCast(s.k),
                .width = @intCast(s.n),
                .limit = 10.0,
                .has_shared = true,
            });
        } else if (!try p.tensorCall(pass.e, @intCast(s.rows), @intCast(s.k), @intCast(s.n))) return error.TensorPathRefused;
        try p.rig.finish(pass);
        try p.runFast();
    }

    pub fn count(p: *Proj) usize {
        return p.shape.rows * p.shape.k;
    }

    fn compare(p: *Proj) !ref.Diff {
        const diff = ref.diffBytes(try p.rig.outputBytes(), try p.rrig.outputBytes(), p.count());
        p.last = diff;
        return diff;
    }

    /// Gate 1: the fast kernels' non-finite classes exactly, some output non-finite; finite rounding is gate 3's.
    pub fn check(p: *Proj, gate: g.Gate) !?[]const u8 {
        if (gate == .nonfinite) {
            const diff = try p.compare();
            if (ref.classMiss(diff)) |reason| return try std.fmt.bufPrint(&p.msg, "{s}: {d} outputs", .{ reason, diff.bad });
            if (diff.nonfinite == 0) return "no output is non-finite: the planted values prove nothing";
            return null;
        }
        if (gate != .shapes) return null;
        return ref.diagnose(p, null);
    }

    /// The fast kernels' bytes, for gate 4's bound on the stress inputs.
    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        const ref_bytes = try p.rrig.outputBytes();
        for (want, mag, 0..) |*w, *m, i| {
            w.* = c.read(.bf16, ref_bytes, i);
            m.* = @max(1.0, @abs(w.*));
        }
    }

    pub fn simulate(p: *Proj, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try p.a.alloc(f64, out.len);
        defer p.a.free(mag);
        return p.reference(out, mag);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .mode = .low }, .name = base ++ "h4/h6 mixed and empty experts" },
        .{ .v = .{ .mode = .high }, .name = base ++ "h8/h10/h12 mixed experts" },
        .{ .v = .{ .mode = .books }, .name = base ++ "mul1, mcg and inst3 codebooks" },
        .{ .v = .{ .mode = .control }, .name = base ++ "control: the mul1 multiplier's last hex digit" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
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

test "dsv41 exl3 suite: tensorops moe matches the fast routed lane at 17, 33 and 65 rows" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var p = try Proj.init(a, device, queue, .{ .mode = .books }, "moe parity");
    defer p.deinit();
    const count = 65 * 512;
    const want = try a.alloc(f64, count);
    defer a.free(want);
    const allow = try a.alloc(f64, count);
    defer a.free(allow);
    for ([_]usize{ 17, 33, 65 }) |rows| {
        try std.testing.expect(try p.prepare(sh(rows, 256, 512), .random, 0x9000 + rows));
        try p.run();
        const diff = try p.compare();
        try std.testing.expectEqual(@as(usize, 0), diff.nonfinite + diff.bad);
        const n = rows * 512;
        var keep = ref.Keep{ .want = want[0..n], .allow = allow[0..n] };
        if (try ref.diagnose(&p, &keep)) |miss| {
            std.debug.print("tensorops moe at {d} rows: {s}\n", .{ rows, miss });
            return error.TensoropsMoeOutsideDerivedBounds;
        }
        std.debug.print("tensorops moe vs fast routed at {d} rows: max_abs {e:.3} rel {e:.3}, {d} bf16 ulps, worst {d:.3} of the derived bound; gate and up worst {d:.3} of the float64 bound; act_quant {d} blocks beyond proof, worst {d:.3} of a grid step; {d} of {d} rotated down inputs differ\n", .{ rows, p.rep.max_abs, p.rep.rel, p.rep.ulps, p.rep.ratio, p.rep.gate, p.rep.act_unproven, p.rep.act, p.rep.rotated_moved, rows * picks * 256 });
        // at 17 rows, one real output stepped past its allowance must be refused
        if (rows == 17) try d.planted(a, try p.rig.outputBytes(), .bf16, want[0..n], allow[0..n], p.rep.at);
    }
}

test "dsv41 exl3 suite: tensorops moe counters advance on a call and fall back below 16 rows" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var p = try Proj.init(a, device, queue, .{ .mode = .low }, "moe counters");
    defer p.deinit();
    moe.resetStats();
    try std.testing.expect(try p.prepare(sh(17, 256, 512), .random, 7));
    const pass = p.rig.begin();
    try std.testing.expect(try p.tensorCall(pass.e, 17, 512, 256));
    try p.rig.finish(pass);
    try std.testing.expectEqual(@as(u64, 1), moe.stats().tensorops);
    const small = p.rig.begin();
    try std.testing.expect(!try p.tensorCall(small.e, 8, 512, 256));
    try p.rig.finish(small);
    try std.testing.expectEqual(@as(u64, 1), moe.stats().fallback);
    // an h16 expert has no bucket: the call falls back whole, with no launch at all
    const descs: [*]ex.ExpertDescriptor = @ptrCast(@alignCast(p.descs.buf.contents() + p.descs.off));
    const kept = descs[0].halves;
    descs[0].halves = 16;
    moe.resetStats();
    const wide = p.rig.begin();
    try std.testing.expect(!try p.tensorCall(wide.e, 17, 512, 256));
    try p.rig.finish(wide);
    descs[0].halves = kept;
    try std.testing.expectEqual(moe.Stats{ .tensorops = 0, .fallback = 1 }, moe.stats());
    const again = p.rig.begin();
    try std.testing.expect(try p.tensorCall(again.e, 17, 512, 256));
    try p.rig.finish(again);
}

test "dsv41 exl3 suite: the switch off loads no MoE pipelines and takes the bytes a default load takes" {
    const device = try mtl.Device.init();
    defer device.deinit();
    moe.resetStats();
    const base_bytes = device.allocated();
    var off = try lane.Pipes.loadWith(device, .{});
    const took = device.allocated() - base_bytes;
    try std.testing.expect(off.tensorops == null);
    try std.testing.expect(off.tensorops_moe == null);
    off.deinit();
    try std.testing.expectEqual(.{ base_bytes, moe.Stats{} }, .{ device.allocated(), moe.stats() });
    var again = try lane.Pipes.loadWith(device, .{});
    try std.testing.expect(again.tensorops == null);
    try std.testing.expect(again.tensorops_moe == null);
    again.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    var on = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = true });
    defer on.deinit();
    try std.testing.expect(on.tensorops_moe != null);
    try std.testing.expect(device.allocated() - base_bytes >= took + moe.x_rot_bytes + moe.plan_bytes);
}

test "dsv41 exl3 suite: shared gateUp gives the SwiGLU and act_quant within their derived bounds of the exact bytes in place" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var p = try Proj.init(a, device, queue, .{ .mode = .low }, "shared gateUp");
    defer p.deinit();
    try std.testing.expect(try p.prepare(sh(17, 256, 512), .random, 19));
    const count = 17 * 256;
    const want = try a.alloc(f64, count);
    defer a.free(want);
    const allow = try a.alloc(f64, count);
    defer a.free(allow);
    const quantized = try a.alloc(f64, count);
    defer a.free(quantized);
    const qallow = try a.alloc(f64, count);
    defer a.free(qallow);
    var keep = ref.Keep{ .want = want, .allow = allow, .quantized = quantized, .qallow = qallow };
    var rep = ref.GateUp{};
    if (try ref.sharedGateUp(&p, &rep, &keep)) |miss| {
        std.debug.print("shared gateUp: {s}\n", .{miss});
        return error.SharedGateUpOutsideDerivedBounds;
    }
    std.debug.print("shared gateUp vs exact: gate and up worst {d:.3} of the float64 bound; SwiGLU max_abs {e:.3} rel {e:.3}, {d} bf16 ulps, worst {d:.3} of its derived bound; act_quant {d} blocks differ in their SwiGLU bytes, worst {d:.3} of a grid step; nonfinite {d} exact, {d} tensor\n", .{ rep.gate, rep.max_abs, rep.rel, rep.ulps, rep.ratio, rep.moved, rep.step, rep.nonfinite[0], rep.nonfinite[1] });
    // one real SwiGLU output stepped past its allowance must be refused
    try d.planted(a, keep.y_bytes, .bf16, want, allow, rep.at);
    // so must one act_quant code in any block whose SwiGLU bytes already agree, where nothing may differ
    var planted_act = false;
    for (qallow, 0..) |step, i| if (step == 0) {
        try d.planted(a, keep.act_bytes, .bf16, quantized, qallow, i);
        planted_act = true;
        break;
    };
    try std.testing.expect(planted_act);
}

test "dsv41 exl3 suite: tensorops moe chunks 2049 rows into two launches without a fallback on the tail" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Proj.init(std.testing.allocator, device, queue, .{ .mode = .tail }, "moe tail");
    defer p.deinit();
    try std.testing.expect(try p.prepare(sh(2049, 256, 512), .random, 0x2049));
    moe.resetStats();
    const pass = p.rig.begin();
    try std.testing.expect(try p.tensorCall(pass.e, 2049, 512, 256));
    try p.rig.finish(pass);
    try std.testing.expectEqual(moe.Stats{ .tensorops = 2, .fallback = 0 }, moe.stats());
}
