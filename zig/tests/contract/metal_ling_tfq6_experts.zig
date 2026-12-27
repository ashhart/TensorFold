//! The TFQ6 routed-expert decoders Ling launches: the shared ones at every rate, and its own at 2.5 bits.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const controls = @import("metal_ling_tfq6_controls.zig");
const ref = @import("metal_ling_tfq6_experts_ref.zig");
const first_rate = @import("metal_ling_tfq6_ref.zig").first_rate;

const c = contract.spec;
const g = contract.gates;
const Which = controls.Expert;
const Ref = rig_.Ref;

/// Tfq6MoeArgs in deepseek_v41/tfq6_common.metal.
const MoeArgs = extern struct { hidden: u32, inter: u32, topk: u32 = 8, pairs: u32, ks_gu: u32 = 1, ks_dn: u32 = 1, limit: f32 = 0, pad0: u32 = 0 };
comptime {
    if (@sizeOf(MoeArgs) != 32) @compileError("TFQ6 launch ABI changed");
}

const forms = controls.expert_forms;
const sets = ref.sets;

/// Simdgroups of a threadgroup.
fn parts(w: Which) usize {
    return switch (w) {
        .gate_up, .window_gate_up => 8,
        .down => 6,
        .window_down => 5,
    };
}

/// Ling's own decoders replace the shared one they stand for, at the rate of its pack and one input width.
fn stands(w: Which) ?Which {
    return switch (w) {
        .window_gate_up => .gate_up,
        .window_down => .down,
        else => null,
    };
}

/// Not read: `reference` counts each output's roundings itself, and `bounds` hands its bound on.
fn depth(_: c.Shape) usize {
    return 0;
}

/// rows, n, k: pairs, outputs a pair and inputs a sum. Gate and up are two outputs of one launch.
pub fn spec(w: Which) c.Spec {
    const block: c.Tile = .{ .size = 256, .step = 128, .min = 128 };
    return .{
        .name = switch (w) {
            inline else => |x| "metal ling tfq6 " ++ comptime controls.expertFunction(x),
        },
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        .replaces = if (stands(w)) |x| controls.expertFunction(x) else null,
        .sums = .{ .exact = false },
        .tiles = .{ .{ .size = 5 }, block, if (stands(w) == null) .{ .size = 1024, .step = 128, .min = 128 } else .{} },
        .served = switch (w) {
            .window_gate_up => &.{.{ .rows = ref.all_runs, .n = 256, .k = 4096 }},
            .gate_up => &.{ .{ .rows = ref.all_runs, .n = 256, .k = 1024 }, .{ .rows = 8, .n = 128, .k = 4096 } },
            .down, .window_down => &.{ .{ .rows = ref.all_runs, .n = 256, .k = 1280 }, .{ .rows = 8, .n = 4096, .k = 1280 } },
        },
    };
}

/// One rate's buffers, and each set of launches' output; `base` is the replaced decoder's.
const Bound = struct { words: Ref, scales: Ref, descs: Ref, x: [2]Ref, out: [sets.len]Ref, base: [sets.len]Ref };

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    control: bool,
    /// The shared decoder's forms, and Ling's own when it is the one tested.
    pipes: [forms.len]mtl.Pipeline,
    window: ?mtl.Pipeline = null,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    fill: g.Fill = .random,
    in: [ref.rates]ref.Experts = undefined,
    baseline: std.ArrayList(u8) = .empty,
    bound: [ref.rates]Bound = undefined,
    slots: [sets.len]Ref = undefined,
    nslots: [sets.len]Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, control: bool) !Probe {
        const text = try controls.expertText(a, which, control);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Probe = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .which = which, .control = control, .pipes = undefined, .arena = .init(a) };
        var built: usize = 0;
        errdefer for (p.pipes[0..built]) |x| x.deinit();
        for (&p.pipes, forms) |*pipe, form| {
            var buf: [48]u8 = undefined;
            pipe.* = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "{s}_{s}", .{ controls.expertFunction(stands(which) orelse which), form }), false);
            built += 1;
        }
        if (stands(which) != null) p.window = try mtl.Pipeline.init(device, lib, controls.expertFunction(which), false);
        return p;
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.arena.deinit();
        p.baseline.deinit(p.a);
        for (p.pipes) |x| x.deinit();
        if (p.window) |x| x.deinit();
    }

    const own = g.hooks(Probe);
    /// Only a replacement has a baseline.
    const vt = blk: {
        var v = own;
        v.replaced = null;
        break :blk v;
    };

    pub fn kernel(p: *Probe) g.Kernel {
        var k: g.Kernel = .{ .spec = spec(p.which), .ctx = p, .vt = if (p.window != null) &own else &vt };
        if (p.control) {
            k.spec.name = controls.expertControlName(p.which);
            k.control = if (p.window != null) .shapes else .sums;
        }
        return k;
    }

    fn sides(p: *const Probe) usize {
        return if (p.which == .gate_up or p.which == .window_gate_up) 2 else 1;
    }

    /// The rates it takes, as places in the list of them.
    fn span(p: *const Probe) [2]usize {
        return if (p.window != null) .{ 5 - first_rate, 1 } else .{ 0, ref.rates };
    }

    /// Output values of one rate and one set of launches.
    fn one(p: *const Probe) usize {
        return p.sides() * p.shape.rows * p.shape.n;
    }

    fn give(p: *Probe, values: anytype) !Ref {
        return p.rig.input(std.mem.sliceAsBytes(values));
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        _ = p.arena.reset(.free_all);
        const a = p.arena.allocator();
        p.shape = s;
        p.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const table = try a.alloc(u32, s.rows * 3);
        for (sets, &p.slots, &p.nslots) |set, *slots, *nslots| {
            const n = [1]u32{ref.slots(s.rows, set.most, table)};
            slots.* = try p.give(table);
            nslots.* = try p.give(&n);
        }
        const from, const rates = p.span();
        for (p.in[0..rates], p.bound[0..rates], first_rate + from..) |*x, *b, rate| {
            x.* = try .init(a, s, p.sides(), @intCast(rate), fill, prng.random());
            b.* = .{
                .words = try p.give(try x.joined(a, "words")),
                .scales = try p.give(try x.joined(a, "scales")),
                .descs = try p.give(&x.descs),
                .x = .{ try p.give(x.x[0]), try p.give(x.x[1]) },
                .out = undefined,
                .base = undefined,
            };
            for (&b.out) |*o| o.* = try p.rig.output(p.one() * 4);
            if (p.window != null) for (&b.base) |*o| {
                o.* = try p.rig.scratch(p.one() * 4);
            };
        }
        return true;
    }

    fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
        for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    }

    /// One launch of a set: `form` of the shared decoder, or Ling's own when null.
    fn launch(p: *Probe, e: mtl.ComputeEncoder, b: *const Bound, set: usize, form: ?usize, out: Ref) void {
        const s = p.shape;
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        e.setPipeline(if (form) |i| p.pipes[i] else p.window.?);
        const threads = mtl.Size.of(32 * parts(if (form != null) stands(p.which) orelse p.which else p.which), 1, 1);
        const tiles = s.n / @as(usize, if (form != null) 16 else 32);
        const shared = [5]Ref{ b.words, b.scales, b.descs, p.slots[set], p.nslots[set] };
        if (p.sides() == 2) {
            bind(e, &(shared ++ [_]Ref{ b.x[0], b.x[1], out }));
            e.setValue(MoeArgs{ .hidden = k, .inter = n, .pairs = @intCast(s.rows) }, 8);
            e.dispatchGroups(mtl.Size.of(tiles, 1, 2 * s.rows), threads);
        } else {
            bind(e, &(shared ++ [_]Ref{ b.x[0], out }));
            e.setValue(MoeArgs{ .hidden = n, .inter = k, .pairs = @intCast(s.rows) }, 7);
            e.dispatchGroups(mtl.Size.of(tiles, 1, s.rows), threads);
        }
    }

    /// The shared decoder over every set: slots of one pair go to m1 in each, as in the engine.
    fn forShared(p: *Probe, e: mtl.ComputeEncoder, b: *const Bound, out: *const [sets.len]Ref) void {
        for (sets, out, 0..) |x, o, set| for ([_]usize{ 0, x.form }, 0..) |form, i| {
            if (i == 0 or set != 0) p.launch(e, b, set, form, o);
        };
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        for (p.bound[0..p.span()[1]]) |*b| {
            if (p.window == null) p.forShared(pass.e, b, &b.out) else for (b.out, 0..) |o, set| p.launch(pass.e, b, set, null, o);
        }
        try p.rig.finish(pass);
        // a pair's bits may not depend on the pairs beside it; a NaN's own bits are free, and a planted fault may
        if (p.fill != .nonfinite and !(p.control and p.window != null)) for (p.bound[0..p.span()[1]]) |b| for (b.out[1..]) |o| {
            if (!std.mem.eql(u8, p.rig.bytes(b.out[0], p.one() * 4), p.rig.bytes(o, p.one() * 4))) return error.PairsDependOnTheirSlot;
        };
    }

    /// The shared decoder's bytes on the same slots, held to the float64 products too.
    pub fn replaced(p: *Probe) ![]const u8 {
        const pass = p.rig.begin();
        p.forShared(pass.e, &p.bound[0], &p.bound[0].base);
        try p.rig.finish(pass);
        p.baseline.clearRetainingCapacity();
        for (p.bound[0].base) |b| try p.baseline.appendSlice(p.a, p.rig.bytes(b, p.one() * 4));
        const n = p.count();
        const buf = try p.a.alloc(f64, 2 * n);
        defer p.a.free(buf);
        try p.reference(buf[0..n], buf[n..]);
        for (buf[0..n], buf[n..], 0..) |want, allow, i| {
            if (!(@abs(c.read(.f32, p.baseline.items, i) - want) <= allow)) return error.SharedDecoderLeavesFloat64;
        }
        return p.baseline.items;
    }

    pub fn count(p: *Probe) usize {
        return p.span()[1] * sets.len * p.one();
    }

    fn eval(p: *Probe, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) !void {
        const n = p.one();
        for (p.in[0..p.span()[1]], 0..) |*x, i| {
            const at = i * sets.len * n;
            try x.eval(p.a, acc, order, want[at..][0..n], if (allow) |l| l[at..][0..n] else null);
            for (1..sets.len) |set| {
                @memcpy(want[at + set * n ..][0..n], want[at..][0..n]);
                if (allow) |l| @memcpy(l[at + set * n ..][0..n], l[at..][0..n]);
            }
        }
    }

    /// `mag` carries each output's whole derived bound, which `bounds` hands on.
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(.none, .sequential, want, mag);
    }

    pub fn bounds(_: *Probe, _: []const f64, mag: []const f64, allow: []f64) !void {
        @memcpy(allow, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn collect(s: *Suite, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        for ([_]bool{ false, true }) |control| for (std.enums.values(Which)) |w| {
            const name = if (control) controls.expertControlName(w) else spec(w).name;
            if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) continue;
            const p = try s.a.create(Probe);
            errdefer s.a.destroy(p);
            p.* = try Probe.init(s.a, s.device, s.queue, w, control);
            errdefer p.deinit();
            try contract.register(s.a, &s.probes, &kernels, p, p.kernel());
        };
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
