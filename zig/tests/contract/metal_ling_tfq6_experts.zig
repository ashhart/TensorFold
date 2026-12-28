//! The TFQ6 routed-expert decoders Ling launches, at every rate: against float64 and rows alone.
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

fn parts(w: Which) usize {
    return if (w == .gate_up) 8 else 6;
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
        .sums = .{ .exact = false },
        .tiles = .{ .{ .size = 5 }, block, .{ .size = 1024, .step = 128, .min = 128 } },
        .served = switch (w) {
            .gate_up => &.{ .{ .rows = ref.all_runs, .n = 256, .k = 1024 }, .{ .rows = 8, .n = 128, .k = 4096 } },
            .down => &.{ .{ .rows = ref.all_runs, .n = 256, .k = 1280 }, .{ .rows = 8, .n = 4096, .k = 1280 } },
        },
    };
}

/// One rate's buffers, and the slots, their number and the output of each set of launches.
const Bound = struct { words: Ref, scales: Ref, descs: Ref, x: [2]Ref, out: [sets.len]Ref };

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    control: bool,
    pipes: [forms.len]mtl.Pipeline,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    fill: g.Fill = .random,
    in: [ref.rates]ref.Experts = undefined,
    bound: [ref.rates]Bound = undefined,
    slots: [sets.len]Ref = undefined,
    nslots: [sets.len]Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, control: bool) !Probe {
        const text = try controls.expertText(a, control);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Probe = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .which = which, .control = control, .pipes = undefined, .arena = .init(a) };
        var built: usize = 0;
        errdefer for (p.pipes[0..built]) |x| x.deinit();
        for (&p.pipes, forms) |*pipe, form| {
            var buf: [48]u8 = undefined;
            pipe.* = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "{s}_{s}", .{ controls.expertFunction(which), form }), false);
            built += 1;
        }
        return p;
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.arena.deinit();
        for (p.pipes) |x| x.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe) g.Kernel {
        var k: g.Kernel = .{ .spec = spec(p.which), .ctx = p, .vt = &vt };
        if (p.control) {
            k.spec.name = controls.expertControlName(p.which);
            k.control = .sums;
        }
        return k;
    }

    fn sides(p: *const Probe) usize {
        return if (p.which == .gate_up) 2 else 1;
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
        for (&p.in, &p.bound, first_rate..) |*x, *b, rate| {
            x.* = try .init(a, s, p.sides(), @intCast(rate), fill, prng.random());
            b.* = .{
                .words = try p.give(try x.joined(a, "words")),
                .scales = try p.give(try x.joined(a, "scales")),
                .descs = try p.give(&x.descs),
                .x = .{ try p.give(x.x[0]), try p.give(x.x[1]) },
                .out = undefined,
            };
            for (&b.out) |*o| o.* = try p.rig.output(p.one() * 4);
        }
        return true;
    }

    fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
        for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    }

    pub fn run(p: *Probe) !void {
        const s = p.shape;
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        const pass = p.rig.begin();
        const e = pass.e;
        const threads = mtl.Size.of(32 * parts(p.which), 1, 1);
        for (&p.bound) |b| for (sets, 0..) |x, set| for ([_]usize{ 0, x.form }, 0..) |form, i| {
            // slots of one pair go to m1 in every set, as in the engine
            if (i == 1 and set == 0) continue;
            e.setPipeline(p.pipes[form]);
            const shared = [5]Ref{ b.words, b.scales, b.descs, p.slots[set], p.nslots[set] };
            if (p.which == .gate_up) {
                bind(e, &(shared ++ [_]Ref{ b.x[0], b.x[1], b.out[set] }));
                e.setValue(MoeArgs{ .hidden = k, .inter = n, .pairs = @intCast(s.rows) }, 8);
                e.dispatchGroups(mtl.Size.of(s.n / 16, 1, 2 * s.rows), threads);
            } else {
                bind(e, &(shared ++ [_]Ref{ b.x[0], b.out[set] }));
                e.setValue(MoeArgs{ .hidden = n, .inter = k, .pairs = @intCast(s.rows) }, 7);
                e.dispatchGroups(mtl.Size.of(s.n / 16, 1, s.rows), threads);
            }
        };
        try p.rig.finish(pass);
        // a pair's bits may not depend on the pairs beside it; a NaN's own bits are free
        if (p.fill != .nonfinite) for (&p.bound) |b| for (b.out[1..]) |o| {
            if (!std.mem.eql(u8, p.rig.bytes(b.out[0], p.one() * 4), p.rig.bytes(o, p.one() * 4))) return error.PairsDependOnTheirSlot;
        };
    }

    pub fn count(p: *Probe) usize {
        return ref.rates * sets.len * p.one();
    }

    fn eval(p: *Probe, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) !void {
        const n = p.one();
        for (&p.in, 0..) |*x, i| {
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
