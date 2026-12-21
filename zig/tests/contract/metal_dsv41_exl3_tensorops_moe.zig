//! Grouped EXL3 MoE on Metal 4 tensor units: end-to-end parity with the fast routed lane, mixed widths, controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const exact_bytes = @import("exl3_exact_bytes.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const fast = tf.exl3_fast;
const lane = tf.dsv41_metal.exl3_lane;
const moe = tf.exl3_tensorops_moe;
const fmt = ex.format;
const base = "dsv41 exl3 tensorops moe ";
const cases = @import("exl3_moe_cases.zig");
const Shared = @import("exl3_moe_shared.zig").Shared;
const experts = cases.experts;
const picks = cases.picks;
const control_from = "0x83DCD12Du";
const control_to = "0x83DCD12Eu";

const Kind = cases.Kind;
const Variant = cases.Variant;
const sh = cases.sh;
const halvesFor = cases.halvesFor;

const why = "fused bf16 epilogues can hide reduced sums; the projection registrations carry independent accumulator stress";

fn depth(s: c.Shape) usize {
    return s.k + 32;
}

pub fn spec(v: Variant, name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .bf16,
        .nan = .{ .stated = "the routed and shared outputs match the fast kernels, NaN for NaN" },
        .replaces = "the fast routed EXL3 MoE kernels on the same inputs",
        .tiles = .{ .{ .size = if (v.bm32) 96 else 16, .min = 16 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = if (v.mode == .shared or v.mode == .guard_control) &cases.shared else if (v.bm32) &cases.wide else &cases.served,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = why },
    };
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

/// Why `d` is not the fast kernels' result: a non-finite class or any finite output's bytes differ.
pub fn inexact(d: Diff) ?[]const u8 {
    if (d.bad != 0) return "non-finite classes differ from the fast kernels";
    if (d.moved != 0) return "finite outputs differ from the fast kernels' bytes";
    return null;
}

pub fn diffBytes(got: []const u8, want: []const u8, n: usize) Diff {
    var d: Diff = .{ .max_abs = 0, .rel = 0, .nonfinite = 0, .bad = 0, .exact = 0 };
    var max_ref: f64 = 0;
    for (0..n) |i| {
        const gv = c.read(.bf16, got, i);
        const wv = c.read(.bf16, want, i);
        if (std.math.isNan(gv) and std.math.isNan(wv)) {
            d.nonfinite += 1;
            d.exact += 1;
            continue;
        }
        if (!std.math.isFinite(gv) or !std.math.isFinite(wv)) {
            d.nonfinite += 1;
            if (gv != wv) d.bad += 1;
            continue;
        }
        const delta = @abs(gv - wv);
        if (std.mem.eql(u8, got[2 * i ..][0..2], want[2 * i ..][0..2])) d.exact += 1 else d.moved += 1;
        d.max_abs = @max(d.max_abs, delta);
        max_ref = @max(max_ref, @abs(wv));
    }
    d.rel = d.max_abs / @max(max_ref, 1e-20);
    return d;
}

fn dim(kind: Kind, hidden: usize, width: usize) struct { k: usize, n: usize } {
    return if (kind == .down) .{ .k = width, .n = hidden } else .{ .k = hidden, .n = width };
}

pub fn bookFor(mode: cases.Mode, kind: Kind, e: usize) fmt.Codebook {
    if (mode != .books and mode != .h5) return .mul1;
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
    shared_scratch: ?Shared = null,
    scratch_capacity: moe.Scratch = undefined,
    last: Diff = .{ .max_abs = 0, .rel = 0, .nonfinite = 0, .bad = 0, .exact = 0 },

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        var p: Proj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .rrig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        for (0..3) |k| for (0..experts) |e| {
            p.words[k][e] = &.{};
            p.su[k][e] = &.{};
            p.sv[k][e] = &.{};
            p.bias[k][e] = &.{};
        };
        p.pipes = try lane.Pipes.loadWith(device, .{ .fast_moe = true, .prefill_tensorops = .turbo });
        errdefer p.pipes.deinit();
        if (v.mode == .control) {
            const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_tensorops_moe, control_from, control_to);
            defer a.free(text);
            if (std.mem.eql(u8, text, sources.core_exl3_tensorops_moe)) return error.ControlNotPlanted;
            const planted = try moe.Pipelines.loadSource(device, text);
            p.pipes.tensorops_moe.?.deinit();
            p.pipes.tensorops_moe = planted;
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
        if (p.shared_scratch) |*s| s.deinit(p.a);
        p.shared_scratch = null;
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
        p.backing.clearRetainingCapacity();
        p.ref_backing.clearRetainingCapacity();
        p.rig.reset();
        p.rrig.reset();
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.mode == .control) .shapes else if (p.v.mode == .guard_control) .repeat else null };
    }

    const vt = blk: {
        var hooks = g.hooks(Proj);
        hooks.intact = intact;
        break :blk hooks;
    };

    fn intact(ctx: *anyopaque) !bool {
        const p: *Proj = @ptrCast(@alignCast(ctx));
        if (p.shared_scratch) |*s| if (!s.intact()) return false;
        return p.rig.intact();
    }

    fn matrix(p: *const Proj, r: *const [3][experts][4]rig_.Ref, kind: Kind, e: usize) ex.Matrix {
        const d = dim(kind, p.shape.k, p.shape.n);
        const m = r[@backingInt(kind)][e];
        return .{
            .trellis = view(m[0]),
            .suh = view(m[1]),
            .svh = view(m[2]),
            .bias = if (p.bias[@backingInt(kind)][e].len != 0) view(m[3]) else null,
            .k = d.k,
            .n = d.n,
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
                const bytes = std.mem.sliceAsBytes(p.words[kk][e]);
                const padded = try p.a.alloc(u8, bytes.len + 2);
                defer p.a.free(padded);
                const shift: usize = if (p.v.unaligned) 2 else 0;
                @memset(padded, 0);
                @memcpy(padded[shift..][0..bytes.len], bytes);
                var w = try r.input(padded);
                w.off += shift;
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

    fn descView(p: *const Proj, base_ref: rig_.Ref, kind: usize) ex.View {
        _ = p;
        return .{ .buffer = base_ref.buf, .offset = base_ref.off + kind * experts * @sizeOf(ex.ExpertDescriptor) };
    }

    pub fn prepare(p: *Proj, requested: c.Shape, fill: g.Fill, seed: u64) !bool {
        var shape = requested;
        if (p.v.bm32) shape.rows = @max(65, shape.rows);
        if (p.v.mode == .shared or p.v.mode == .guard_control) shape.rows = @max(3072, shape.rows);
        if (shape.rows == 0 or shape.rows > 4097 or shape.k == 0 or shape.n == 0) return false;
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
            const d = dim(kind, shape.k, shape.n);
            for (0..experts) |e| {
                const width = fmt.Width{ .halves = halvesFor(p.v.mode, kind, e) };
                p.words[kk][e] = try p.a.alloc(i16, (d.k / 16) * (d.n / 16) * width.tileWords());
                p.su[kk][e] = try p.a.alloc(f16, d.k);
                p.sv[kk][e] = try p.a.alloc(f16, d.n);
                if ((e + kk) % 4 == 0) p.bias[kk][e] = try p.a.alloc(f16, d.n);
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
        p.scratch_capacity = .{ .act_bytes = slots * shape.n * 2, .eout_bytes = @max(2 * slots * shape.n, slots * shape.k) * 2 };
        if (p.v.mode == .shared or p.v.mode == .guard_control) {
            p.shared_scratch = try Shared.init(p.a, p.rig.device, @intCast(shape.rows), @intCast(shape.k), @intCast(shape.n));
            const sc = &p.shared_scratch.?.scratch;
            p.act = .{ .buf = sc.buf, .off = sc.act.off };
            p.eout = .{ .buf = sc.buf, .off = sc.eout.off };
            p.scratch_capacity = sc.moe_scratch;
        }
        p.y = try p.rig.output(shape.rows * shape.k * 2);
        p.r_x = try p.rrig.input(std.mem.sliceAsBytes(p.x_h));
        p.r_picks = try p.rrig.input(std.mem.sliceAsBytes(p.ids_h));
        p.r_wts = try p.rrig.input(std.mem.sliceAsBytes(p.wts_h));
        p.r_shared = try p.rrig.input(std.mem.sliceAsBytes(p.shared_h));
        p.r_scratch = try p.rrig.scratch(try fast.moeScratchBytes(shape.k, shape.n, slots));
        p.r_y = try p.rrig.output(shape.rows * shape.k * 2);
        try p.runFast();
        return true;
    }

    fn runFast(p: *Proj) !void {
        const fp = if (p.pipes.fast) |*q| q else return error.FastPipelinesMissing;
        const pass = p.rrig.begin();
        for (p.ref_backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
        const t: lane.ExpertTables = .{
            .gate = .{ .buf = p.ref_descs.buf, .off = p.ref_descs.off },
            .up = .{ .buf = p.ref_descs.buf, .off = p.ref_descs.off + experts * @sizeOf(ex.ExpertDescriptor) },
            .down = .{ .buf = p.ref_descs.buf, .off = p.ref_descs.off + 2 * experts * @sizeOf(ex.ExpertDescriptor) },
            .count = @as(u32, experts),
        };
        lane.expertsFast(fp, pass.e, .{ .buf = p.r_x.buf, .off = p.r_x.off }, t, .{ .buf = p.r_picks.buf, .off = p.r_picks.off }, .{ .buf = p.r_wts.buf, .off = p.r_wts.off }, .{ .buf = p.r_shared.buf, .off = p.r_shared.off }, .{ .buf = p.r_y.buf, .off = p.r_y.off }, .{ .buf = p.r_scratch.buf, .off = p.r_scratch.off }, @intCast(p.shape.rows), @intCast(p.shape.k), @intCast(p.shape.n), picks, 10.0, true) catch |err| return p.rrig.cancel(pass, err);
        try p.rrig.finish(pass);
    }

    fn tables(p: *const Proj) lane.ExpertTables {
        const one = experts * @sizeOf(ex.ExpertDescriptor);
        return .{ .gate = .{ .buf = p.descs.buf, .off = p.descs.off }, .up = .{ .buf = p.descs.buf, .off = p.descs.off + one }, .down = .{ .buf = p.descs.buf, .off = p.descs.off + 2 * one }, .count = experts };
    }

    fn tensorCall(p: *Proj, e: mtl.ComputeEncoder, rows: u32, hidden: u32, width: u32) !bool {
        return lane.expertsTensorOps(&p.pipes, e, .{ .buf = p.x.buf, .off = p.x.off }, p.tables(), .{ .buf = p.picks_ref.buf, .off = p.picks_ref.off }, .{ .buf = p.wts_ref.buf, .off = p.wts_ref.off }, .{ .buf = p.shared.buf, .off = p.shared.off }, .{ .buf = p.y.buf, .off = p.y.off }, .{ .buf = p.act.buf, .off = p.act.off }, .{ .buf = p.eout.buf, .off = p.eout.off }, p.scratch_capacity, rows, hidden, width, picks, 10.0, true);
    }

    pub fn run(p: *Proj) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        for (p.backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
        if (s.rows < 16) {
            const mp = p.pipes.tensorops_moe orelse return p.rig.cancel(pass, error.TensorOpsMoEMissing);
            moe.encodeLaunch(&mp, pass.e, p.descView(p.descs, 0), p.descView(p.descs, 1), p.descView(p.descs, 2), view(p.picks_ref), view(p.wts_ref), view(p.shared), view(p.x), view(p.act), view(p.eout), view(p.y), .{
                .scratch = p.scratch_capacity,
                .rows = @intCast(s.rows),
                .experts = experts,
                .picks = picks,
                .hidden = @intCast(s.k),
                .width = @intCast(s.n),
                .limit = 10.0,
                .has_shared = true,
            }) catch |err| return p.rig.cancel(pass, err);
        } else if (!(p.tensorCall(pass.e, @intCast(s.rows), @intCast(s.k), @intCast(s.n)) catch |err| return p.rig.cancel(pass, err))) return p.rig.cancel(pass, error.TensorPathRefused);
        try p.rig.finish(pass);
        if (p.v.mode == .guard_control) p.shared_scratch.?.scratch.buf.contents()[p.shared_scratch.?.scratch.meta.off] ^= 1;
        try p.runFast();
    }

    pub fn count(p: *Proj) usize {
        return p.shape.rows * p.shape.k;
    }

    fn compare(p: *Proj) !Diff {
        const n = p.count();
        const d = diffBytes(try p.rig.outputBytes(), try p.rrig.outputBytes(), n);
        p.last = d;
        return d;
    }

    pub fn check(p: *Proj, gate: g.Gate) !?[]const u8 {
        if (p.shared_scratch) |*s| if (!s.intact()) return "shared prompt metadata or neighboring canaries changed";
        const d = try p.compare();
        if (inexact(d)) |reason| return try std.fmt.bufPrint(&p.msg, "{s}: {d} differ, worst max_abs {e:.3}", .{ reason, d.moved, d.max_abs });
        if (gate == .nonfinite and d.nonfinite == 0) return "no output is non-finite: the planted values prove nothing";
        return null;
    }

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

    pub fn replaced(p: *Proj) ![]const u8 {
        if (p.shared_scratch) |*s| if (!s.intact()) return error.PromptScratchChanged;
        return p.rrig.outputBytes();
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,
    projections: ?*@import("metal_dsv41_exl3_moe_projection.zig").Suite = null,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        inline for (cases.list) |entry| {
            const name = base ++ entry.name;
            if (only == null or std.mem.indexOf(u8, name, only.?) != null) {
                const p = try a.create(Proj);
                errdefer a.destroy(p);
                p.* = try Proj.init(a, device, queue, entry.v, name);
                errdefer p.deinit();
                try contract.register(a, &s.probes, kernels, p, p.kernel());
            }
        }
        s.projections = try @import("metal_dsv41_exl3_moe_projection.zig").Suite.create(a, device, queue, kernels, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.projections) |q| q.destroy();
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
    var worst: Diff = .{ .max_abs = 0, .rel = 0, .nonfinite = 0, .bad = 0, .exact = 0 };
    for ([_]usize{ 17, 33, 65 }) |rows| {
        try std.testing.expect(try p.prepare(sh(rows, 256, 512), .random, 0x9000 + rows));
        try p.run();
        const d = try p.compare();
        try exact_bytes.require(a, try p.rig.outputBytes(), try p.rrig.outputBytes());
        worst.max_abs = @max(worst.max_abs, d.max_abs);
        worst.rel = @max(worst.rel, d.rel);
        worst.nonfinite += d.nonfinite;
        worst.bad += d.bad;
        worst.exact += d.exact;
        worst.moved += d.moved;
    }
    std.debug.print("tensorops moe vs fast routed: worst max_abs {e:.3} rel {e:.3}, {d} nonfinite, {d} class mismatches, {d} bit-equal\n", .{ worst.max_abs, worst.rel, worst.nonfinite, worst.bad, worst.exact });
    try std.testing.expectEqual(@as(usize, 0), worst.nonfinite);
    try std.testing.expectEqual(@as(usize, 0), worst.bad);
    try std.testing.expectEqual(@as(usize, 0), worst.moved);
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
    try std.testing.expect(off.tensorops == null and off.tensorops_moe == null);
    off.deinit();
    // a device's first pipelines leave bytes once, so a load that leaves any is checked again from where it left them
    const left = device.allocated();
    var again = try lane.Pipes.loadWith(device, .{});
    try std.testing.expect(again.tensorops == null and again.tensorops_moe == null);
    again.deinit();
    try std.testing.expectEqual(.{ left, moe.Stats{} }, .{ if (left == base_bytes) left else device.allocated(), moe.stats() });
    if (!device.tensorUnits()) return error.SkipZigTest;
    var on = try lane.Pipes.loadWith(device, .{ .prefill_tensorops = .turbo });
    defer on.deinit();
    try std.testing.expect(on.tensorops_moe != null);
    try std.testing.expect(device.allocated() - base_bytes >= took + moe.x_rot_bytes + moe.plan_bytes);
}

test "dsv41 exl3 suite: shared gateUp gives the exact SwiGLU and act_quant bytes in place" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    var p = try Proj.init(a, device, queue, .{ .mode = .low }, "shared gateUp");
    defer p.deinit();
    try std.testing.expect(try p.prepare(sh(17, 256, 512), .random, 19));
    const w1 = p.matrix(&p.gpu_refs, .gate, 0);
    const w3 = p.matrix(&p.gpu_refs, .up, 0);
    const rows: u32 = 17;
    const width: u32 = 256;
    const y = try p.rig.scratch(rows * width * 2);
    const yq = try p.rig.scratch(rows * width * 2);
    const ry = try p.rig.scratch(rows * width * 2);
    const ryq = try p.rig.scratch(rows * width * 2);
    const scratch = try p.rig.scratch(try ex.gate_up.scratchBytes(w1.k, w1.n, rows));
    const pass = p.rig.begin();
    for (p.backing.items) |b| pass.e.useResource(b, mtl.ResourceUsage.read);
    try lane.gateUp(&p.pipes, pass.e, w1, w3, .{ .buf = p.x.buf, .off = p.x.off }, .{ .buf = y.buf, .off = y.off }, .{ .buf = yq.buf, .off = yq.off }, rows, 10.0, .{ .buf = scratch.buf, .off = scratch.off });
    try ex.gate_up.encode(&p.pipes.proj, &p.pipes.gate_up, pass.e, w1, w3, view(p.x), view(ry), view(ryq), view(scratch), .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n }, 10.0);
    try p.rig.finish(pass);
    const n = rows * width;
    const a1 = diffBytes(p.rig.bytes(y, n * 2), p.rig.bytes(ry, n * 2), n);
    const a2 = diffBytes(p.rig.bytes(yq, n * 2), p.rig.bytes(ryq, n * 2), n);
    std.debug.print("shared gateUp vs exact: y max_abs {e:.3} rel {e:.3}, yq max_abs {e:.3} rel {e:.3}, nonfinite {d}/{d}\n", .{ a1.max_abs, a1.rel, a2.max_abs, a2.rel, a1.nonfinite, a2.nonfinite });
    try std.testing.expectEqual(@as(usize, 0), a1.nonfinite + a2.nonfinite);
    try exact_bytes.require(a, p.rig.bytes(y, n * 2), p.rig.bytes(ry, n * 2));
    try exact_bytes.require(a, p.rig.bytes(yq, n * 2), p.rig.bytes(ryq, n * 2));
}

test "dsv41 exl3 suite: tensorops moe chunks 4097 rows into two launches without a fallback on the tail" {
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var p = try Proj.init(std.testing.allocator, device, queue, .{ .mode = .tail }, "moe tail");
    defer p.deinit();
    try std.testing.expect(try p.prepare(sh(4097, 256, 512), .random, 0x4097));
    moe.resetStats();
    const pass = p.rig.begin();
    try std.testing.expect(try p.tensorCall(pass.e, 4097, 512, 256));
    try p.rig.finish(pass);
    try std.testing.expectEqual(moe.Stats{ .tensorops = 2, .fallback = 0 }, moe.stats());
    try p.runFast();
    try exact_bytes.require(p.a, try p.rig.outputBytes(), try p.rrig.outputBytes());
}
