//! Ling's TFQ6 kernels under the contract: dense decoders at every rate, and the experts' plan, SwiGLU and sum.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const controls = @import("metal_ling_tfq6_controls.zig");
const ref = @import("metal_ling_tfq6_ref.zig");

const c = contract.spec;
const g = contract.gates;
const Which = controls.Which;
const Ref = rig_.Ref;

/// Tfq6Params in tfq6/tfq6.metal.
const DenseArgs = extern struct { rows: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, ldx: u32, ldo: u32, rate_x2: u32 = 0, has_su: u32 = 0, has_sv: u32 = 1, is_mixed: u32 = 0, add_res: u32 = 0, n_experts: u32 = 1, row_off: u32 = 0, k_off: u32 = 0, pad0: u32 = 0 };
/// Tfq6MoeArgs in deepseek_v41/tfq6_common.metal.
const MoeArgs = extern struct { hidden: u32 = 4096, inter: u32, topk: u32 = 8, pairs: u32, ks_gu: u32 = 1, ks_dn: u32 = 1, limit: f32, pad0: u32 = 0 };
const SumArgs = extern struct { hidden: u32, topk: u32, has_shared: u32, rows: u32 };
comptime {
    if (@sizeOf(DenseArgs) != 64 or @sizeOf(MoeArgs) != 32) @compileError("TFQ6 launch ABI changed");
}

const one_row = "tfq6_decode_m1_a16_bf16";
const plan_rule = "ids are integers, so no NaN reaches it; a NaN row's empty picks repeat expert 0, which then takes several slots";
const swiglu_rule = "Metal's min, max and clamp take the number over a NaN: with a limit a NaN SiLU is the limit; a block still NaN or infinite at the end is stored as -65504 or its infinity's sign of 65504";

/// Not read: `reference` counts each output's roundings itself, and `bounds` hands its bound on.
fn depth(_: c.Shape) usize {
    return 0;
}

/// rows, n, k: input rows, outputs a row, inputs a sum; the SwiGLU's rows are pairs, the plan's k is experts.
pub fn spec(w: Which) c.Spec {
    const block: c.Tile = .{ .size = 128, .step = 64, .min = 64 };
    var s: c.Spec = switch (w) {
        .rows => .{ .name = "", .accum = .f32, .depth = depth, .out = .bf16, .replaces = one_row, .sums = .{ .exact = false }, .tiles = .{ .{ .size = 8 }, block, .{ .size = 128, .step = 128, .min = 128 } }, .served = &.{ .{ .rows = 8, .n = 576, .k = 512 }, .{ .rows = 2, .n = 128, .k = 4096 }, .{ .rows = 33, .n = 576, .k = 1024 } } },
        .split => .{ .name = "", .accum = .f32, .depth = depth, .out = .bf16, .replaces = one_row, .sums = .{ .exact = false }, .tiles = .{ .{ .size = 8 }, block, .{ .size = 1024, .step = 128, .min = 128 } }, .served = &.{ .{ .rows = 8, .n = 576, .k = 512 }, .{ .rows = 8, .n = 128, .k = 4096 }, .{ .rows = 6, .n = 128, .k = 8192 } } },
        .split_out => .{ .name = "", .accum = .f32, .depth = depth, .out = .bf16, .tiles = .{ .{}, block, .{} }, .served = &.{ .{ .rows = 8, .n = 576, .k = 128 }, .{ .rows = 1, .n = 1536, .k = 128 } } },
        .plan => .{ .name = "", .accum = .none, .depth = depth, .out = .raw, .nan = .{ .stated = plan_rule }, .tiles = .{ .{ .size = 32 }, .{}, .{ .size = 256, .step = 128, .min = 128 } }, .served = &.{ .{ .rows = 8, .n = 8, .k = 512 }, .{ .rows = 1, .n = 8, .k = 512 }, .{ .rows = 3, .n = 8, .k = 512 }, .{ .rows = 64, .n = 8, .k = 512 } } },
        .swiglu => .{ .name = "", .accum = .f32, .depth = depth, .out = .f16, .nan = .{ .stated = swiglu_rule }, .sums = .{ .exact = false }, .tiles = .{ .{}, .{ .size = 128, .step = 128, .min = 128 }, .{} }, .served = &.{ .{ .rows = 8, .n = 1280, .k = 128 }, .{ .rows = 64, .n = 1280, .k = 128 } } },
        // one shape a row count, as each has code of its own; from 4096 inputs on the split takes several passes
        .window_dense, .window_split => .{ .name = "", .accum = .f32, .depth = depth, .out = .bf16, .replaces = one_row, .sums = .{ .exact = false }, .tiles = .{ .{}, block, .{ .size = 1024, .step = 128, .min = 128 } }, .served = &.{ .{ .rows = 8, .n = 576, .k = 512 }, .{ .rows = 1, .n = 256, .k = 4096 }, .{ .rows = 2, .n = 256, .k = 512 }, .{ .rows = 3, .n = 256, .k = 512 }, .{ .rows = 4, .n = 256, .k = 512 }, .{ .rows = 5, .n = 256, .k = 4096 }, .{ .rows = 6, .n = 128, .k = 8192 }, .{ .rows = 7, .n = 256, .k = 4608 }, .{ .rows = 8, .n = 256, .k = 4096 } } },
        .sum => .{ .name = "", .accum = .f32, .depth = depth, .out = .bf16, .tiles = .{ .{}, .{ .size = 256 }, .{} }, .served = &.{ .{ .rows = 8, .n = 4096, .k = 8 }, .{ .rows = 1, .n = 4096, .k = 8 } } },
    };
    s.name = switch (w) {
        inline else => |x| "metal ling tfq6 " ++ comptime controls.function(x),
    };
    return s;
}

/// The rates a dense decoder takes, as places in the list of them: all, or 6 bits alone.
fn span(w: Which) [2]usize {
    return if (w == .window_dense or w == .window_split) .{ 12 - ref.first_rate, 1 } else .{ 0, ref.rates };
}

/// A matrix's buffers at one rate; `sums` is the split decoder's scratch and `base` the one-row kernel's output.
const Bound = struct { words: Ref, scales: Ref, sv: Ref, x: Ref, out: Ref, sums: Ref, base: Ref };

const Inputs = union(enum) {
    empty,
    dense: []ref.Matrix,
    rotated: ref.Rotated,
    plan: ref.Plan,
    swiglu: ref.Swiglu,
    sum: ref.Sum,
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    control: bool,
    pipe: mtl.Pipeline,
    /// The dense decoders' fixed-rate forms by rate_x2, the one-row kernel and the split decoder's last step.
    fixed: [13]?mtl.Pipeline = @splat(null),
    one: ?mtl.Pipeline = null,
    last: ?mtl.Pipeline = null,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    in: Inputs = .empty,
    bound: [ref.rates]Bound = undefined,
    refs: [6]Ref = undefined,
    baseline: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, control: bool) !Probe {
        const text = try controls.text(a, which, control);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const name = controls.function(which);
        var p: Probe = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .which = which, .control = control, .pipe = try mtl.Pipeline.init(device, lib, name, false), .arena = .init(a) };
        errdefer p.deinit();
        const forms: []const u8 = switch (which) {
            .rows => &.{ 6, 7, 8, 12 },
            .split => &.{12},
            .window_dense, .window_split => {
                const others = try mtl.Library.fromSource(device, try controls.source(controls.function(.rows)), mtl.CompileOptions.mlx());
                defer others.deinit();
                p.one = try mtl.Pipeline.init(device, others, one_row, false);
                p.last = try mtl.Pipeline.init(device, others, controls.function(.split_out), false);
                return p;
            },
            else => return p,
        };
        var buf: [48]u8 = undefined;
        for (forms) |r| p.fixed[r] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&buf, "{s}_r{d}", .{ name, r }), false);
        p.one = try mtl.Pipeline.init(device, lib, one_row, false);
        if (which == .split) p.last = try mtl.Pipeline.init(device, lib, controls.function(.split_out), false);
        return p;
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
        p.arena.deinit();
        p.baseline.deinit(p.a);
        for (p.fixed) |f| if (f) |x| x.deinit();
        for ([_]?mtl.Pipeline{ p.one, p.last }) |f| if (f) |x| x.deinit();
        p.pipe.deinit();
    }

    /// The plan and the SwiGLU check their own outputs; the others leave that to the gates.
    const own = g.hooks(Probe);
    const plain = blk: {
        var v = own;
        v.check = null;
        break :blk v;
    };

    pub fn kernel(p: *Probe) g.Kernel {
        var k: g.Kernel = .{ .spec = spec(p.which), .ctx = p, .vt = if (p.which == .plan or p.which == .swiglu) &own else &plain };
        if (p.control) {
            k.spec.name = controls.controlName(p.which);
            k.control = .shapes;
        }
        return k;
    }

    fn give(p: *Probe, values: anytype) !Ref {
        return p.rig.input(std.mem.sliceAsBytes(values));
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.in = .empty;
        _ = p.arena.reset(.free_all);
        const a = p.arena.allocator();
        p.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const out = s.rows * s.n * 2;
        switch (p.which) {
            .rows, .split, .window_dense, .window_split => {
                const from, const n = span(p.which);
                const all = try a.alloc(ref.Matrix, n);
                for (all, p.bound[0..n], ref.first_rate + from..) |*m, *b, rate| {
                    m.* = try .init(a, s, @intCast(rate), fill, rng);
                    b.* = .{ .words = try p.give(m.words), .scales = try p.give(m.scales), .sv = try p.give(m.sv), .x = try p.give(m.x), .out = try p.rig.output(out), .sums = try p.rig.scratch(s.rows * ref.padded(s.n) * 4), .base = try p.rig.scratch(out) };
                }
                p.in = .{ .dense = all };
            },
            .split_out => {
                const y = try ref.Rotated.init(a, s, fill, rng);
                p.refs[0..3].* = .{ try p.give(y.y), try p.rig.output(out), try p.give(y.sv) };
                p.in = .{ .rotated = y };
            },
            .plan => {
                const x = try ref.Plan.init(a, s, fill, rng);
                const pairs = x.ids.len * 4;
                p.refs[0..5].* = .{ try p.give(x.ids), try p.rig.output(x.slots * 12), try p.rig.output(4), try p.rig.output(pairs), try p.rig.output(pairs) };
                p.in = .{ .plan = x };
            },
            .swiglu => {
                const x = try ref.Swiglu.init(a, s, fill, rng);
                p.refs = .{ try p.give(x.gate_up), try p.give(x.pairs), try p.give(x.ids), try p.give(&x.descs), try p.give(x.signs), try p.rig.output(ref.limits.len * out) };
                p.in = .{ .swiglu = x };
            },
            .sum => {
                const x = try ref.Sum.init(a, s, fill, rng);
                p.refs[0..5].* = .{ try p.give(x.outs), try p.give(x.where), try p.give(x.weights), try p.give(x.shared), try p.rig.output(2 * out) };
                p.in = .{ .sum = x };
            },
        }
        return true;
    }

    fn at(r: Ref, bytes: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + bytes };
    }

    fn bind(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, refs: []const Ref) void {
        e.setPipeline(pipe);
        for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    }

    fn args(p: *const Probe, rows: usize, rate: usize) DenseArgs {
        const k: u32 = @intCast(p.shape.k);
        const n: u32 = @intCast(p.shape.n);
        return .{ .rows = @intCast(rows), .n = @intCast(ref.padded(n)), .k = k, .orig_n = n, .orig_k = k, .ldx = k, .ldo = n, .rate_x2 = @intCast(rate) };
    }

    pub fn run(p: *Probe) !void {
        const s = p.shape;
        const blocks = ref.padded(s.n) / 128;
        const pass = p.rig.begin();
        const e = pass.e;
        const simd = mtl.Size.of(32, 1, 1);
        switch (p.which) {
            .rows => for (&p.bound, ref.first_rate..) |b, rate| {
                bind(e, p.fixed[rate] orelse p.pipe, &.{ b.words, b.scales, b.x, b.out, b.sv });
                e.setValue(p.args(s.rows, rate), 7);
                e.dispatchGroups(mtl.Size.of(blocks, (s.rows + 7) / 8, 1), mtl.Size.of(128, 1, 1));
            },
            .split => for (&p.bound, ref.first_rate..) |b, rate| {
                // the engine's cut: the rows whose block sums fit the threadgroup memory, shared out evenly
                const launches = std.math.divCeil(usize, s.rows, @min(8, 32768 / s.k)) catch unreachable;
                const each = std.math.divCeil(usize, s.rows, launches) catch unreachable;
                var r: usize = 0;
                while (r < s.rows) : (r += each) {
                    const n = @min(each, s.rows - r);
                    bind(e, p.fixed[rate] orelse p.pipe, &.{ b.words, b.scales, at(b.x, r * s.k * 4), at(b.sums, r * blocks * 512) });
                    e.setValue(p.args(n, rate), 7);
                    e.setThreadgroupMemory(n * s.k, 0);
                    e.dispatchGroups(mtl.Size.of(blocks * 8, 1, 1), mtl.Size.of(256, 1, 1));
                }
                e.barrier();
                bind(e, p.last.?, &.{ b.sums, b.out, b.sv });
                e.setValue(p.args(s.rows, rate), 3);
                e.dispatchGroups(mtl.Size.of(blocks, s.rows, 1), simd);
            },
            .window_dense => {
                const b = p.bound[0];
                bind(e, p.pipe, &.{ b.words, b.scales, b.x, b.out, b.sv });
                e.setValue(p.args(s.rows, 12), 7);
                e.dispatchGroups(mtl.Size.of(blocks, 1, 1), mtl.Size.of(128, 1, 1));
            },
            .window_split => {
                const b = p.bound[0];
                bind(e, p.pipe, &.{ b.words, b.scales, b.x, b.sums });
                e.setValue(p.args(s.rows, 12), 7);
                e.dispatchGroups(mtl.Size.of(blocks * 4, 1, 1), mtl.Size.of(256, 1, 1));
                e.barrier();
                bind(e, p.last.?, &.{ b.sums, b.out, b.sv });
                e.setValue(p.args(s.rows, 12), 3);
                e.dispatchGroups(mtl.Size.of(blocks, s.rows, 1), simd);
            },
            .split_out => {
                bind(e, p.pipe, p.refs[0..3]);
                e.setValue(p.args(s.rows, 0), 3);
                e.dispatchGroups(mtl.Size.of(blocks, s.rows, 1), simd);
            },
            .plan => {
                bind(e, p.pipe, p.refs[0..5]);
                e.setValue(p.in.plan.args, 5);
                for ([_]usize{ 4, 4, 32 }, 0..) |each, i| e.setThreadgroupMemory(std.mem.alignForward(usize, s.k * each, 16), i);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .swiglu => for (ref.limits, 0..) |limit, i| {
                bind(e, p.pipe, p.refs[0..5]);
                const to = at(p.refs[5], i * s.rows * s.n * 2);
                e.setBuffer(to.buf, to.off, 5);
                e.setValue(MoeArgs{ .inter = @intCast(s.n), .pairs = @intCast(s.rows), .limit = limit }, 6);
                e.dispatchGroups(mtl.Size.of(blocks, s.rows, 1), simd);
            },
            .sum => for (0..2) |shared| {
                bind(e, p.pipe, p.refs[0..4]);
                const to = at(p.refs[4], shared * s.rows * s.n * 2);
                e.setBuffer(to.buf, to.off, 4);
                e.setValue(SumArgs{ .hidden = @intCast(s.n), .topk = @intCast(s.k), .has_shared = @intCast(shared), .rows = @intCast(s.rows) }, 5);
                e.dispatchThreads(mtl.Size.of(s.n, s.rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    /// The shared one-row kernel's bytes, a row a launch, at each rate, held to the float64 products too.
    pub fn replaced(p: *Probe) ![]const u8 {
        const s = p.shape;
        const pass = p.rig.begin();
        const from, const matrices = span(p.which);
        for (p.bound[0..matrices], ref.first_rate + from..) |b, rate| for (0..s.rows) |r| {
            // the last two are the mixed-rate tables, which a uniform rate never reads
            bind(pass.e, p.one.?, &.{ b.words, b.scales, at(b.x, r * s.k * 4), at(b.base, r * s.n * 2), b.sv, b.sv, b.sv });
            pass.e.setValue(p.args(1, rate), 7);
            pass.e.dispatchGroups(mtl.Size.of(ref.padded(s.n) / 128, 1, 1), mtl.Size.of(256, 1, 1));
        };
        try p.rig.finish(pass);
        p.baseline.clearRetainingCapacity();
        for (p.bound[0..matrices]) |b| try p.baseline.appendSlice(p.a, p.rig.bytes(b.base, s.rows * s.n * 2));
        // equal bits alone would pass a fault that both kernels share
        const n = p.count();
        const buf = try p.a.alloc(f64, 2 * n);
        defer p.a.free(buf);
        try p.reference(buf[0..n], buf[n..]);
        for (buf[0..n], buf[n..], 0..) |want, allow, i| {
            if (!(@abs(c.read(.bf16, p.baseline.items, i) - want) <= allow)) return error.OneRowKernelLeavesFloat64;
        }
        return p.baseline.items;
    }

    pub fn count(p: *Probe) usize {
        const n = p.shape.rows * p.shape.n;
        return switch (p.in) {
            .empty => 0,
            .dense => |all| all.len * n,
            .rotated => n,
            .plan => |x| x.want.len * 4,
            .swiglu => ref.limits.len * n,
            .sum => 2 * n,
        };
    }

    fn eval(p: *Probe, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) !void {
        const n = p.shape.rows * p.shape.n;
        switch (p.in) {
            .empty, .plan => @memset(want, 0),
            .dense => |all| for (all, 0..) |m, i| try m.eval(p.a, acc, order, want[i * n ..][0..n], if (allow) |l| l[i * n ..][0..n] else null),
            inline else => |x| x.eval(acc, order, want, allow),
        }
    }

    /// `mag` carries each output's whole derived bound, which `bounds` hands on.
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try p.eval(.none, .sequential, want, mag);
    }

    pub fn bounds(_: *Probe, _: []const f64, mag: []const f64, allow: []f64) !void {
        @memcpy(allow, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        const out = try p.rig.outputBytes();
        if (p.which == .plan) {
            const want = std.mem.sliceAsBytes(p.in.plan.want);
            const i = std.mem.indexOfDiff(u8, out, want) orelse return null;
            return try std.fmt.bufPrint(&p.msg, "word {d} of its slots, count, pairs and places differs from the host's", .{i / 4});
        }
        const n = p.count();
        const buf = try p.a.alloc(f64, 2 * n);
        defer p.a.free(buf);
        const want = buf[0..n];
        const allow = buf[n..];
        try p.reference(want, allow);
        var ends: usize = 0;
        for (want, allow, 0..) |w, l, i| {
            const got = c.read(.f16, out, i);
            ends += @intFromBool(@abs(w) == 65504);
            if (!(@abs(got - w) <= l)) return try std.fmt.bufPrint(&p.msg, "output {d} is {e:.6} where float64 gives {e:.6}, bound {e:.3}", .{ i, got, w, l });
        }
        if (gate == .nonfinite and (ends == 0 or ends == n)) return "the planted values reach none or all of the outputs: no proof";
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn collect(s: *Suite, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        for ([_]bool{ false, true }) |control| for (std.enums.values(Which)) |w| {
            const name = if (control) controls.controlName(w) else spec(w).name;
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
