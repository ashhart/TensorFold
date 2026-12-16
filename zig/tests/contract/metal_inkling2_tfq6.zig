const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const c = ct.spec;
const g = ct.gates;
const family = @import("tensorfold").inkling2_metal_host;
const shards = family.tfq6_shards;
const fixture = family.tfq6_fixture;
const oracle = @import("metal_inkling2_tfq6_ref.zig");
const rig_ = @import("rig.zig");
const controls = @import("metal_inkling2_tfq6_controls.zig");
const routes = @import("metal_inkling2_tfq6_routes.zig");
const experts = routes.experts;
const topk = routes.topk;
const stored = 10;
const served = blk: {
    var out: [routes.served.len]c.Shape = undefined;
    for (&out, routes.served) |*shape, geo| shape.* = .{ .rows = geo.rows, .n = geo.n, .k = geo.k };
    break :blk out;
};
fn depth(s: c.Shape) usize {
    return s.k / 128 + 16;
}
pub fn spec(control: controls.Control) c.Spec {
    return .{
        .name = control.name(),
        .accum = .f32,
        .depth = depth,
        .ops = 20,
        .mids = 3,
        .out = .bf16,
        .served = &served,
        .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{} },
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "A8 integer dots; BF16 softcap can hide reduced-precision block-sum errors; margins reported without a 100x claim" },
    };
}
pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipes: [2]mtl.Pipeline,
    control: controls.Control,
    arena: ?std.heap.ArenaAllocator = null,
    bytes: []u8 = &.{},
    views: ?shards.layout.Layer = null,
    shape: c.Shape = served[0],
    refs: [7]rig_.Ref = undefined,
    x: []f32 = &.{},
    picks: []i32 = &.{},
    offsets: [3]usize = undefined,
    allowances: []f64 = &.{},

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: controls.Control) !Probe {
        const text = try controls.text(a, control);
        defer a.free(text);
        const options: mtl.CompileOptions = if (device.tensorUnits()) mtl.CompileOptions.mlx() else .{ .language = mtl.types.languageVersion(3, 1) };
        const lib = try mtl.Library.fromSource(device, text, options);
        defer lib.deinit();
        var pipes: [2]mtl.Pipeline = undefined;
        pipes[0] = try mtl.Pipeline.init(device, lib, "tfq6_moe_bucket_tokens", false);
        errdefer pipes[0].deinit();
        pipes[1] = try mtl.Pipeline.init(device, lib, "tf_ink2_tfq6_gu_softcap_a8", false);
        errdefer pipes[1].deinit();
        if (pipes[1].maxThreads() < 256 or pipes[1].simdWidth() != 32 or rig_.tgMemory(pipes[1]) > 32768) return error.InklingTfq6PipelineLimits;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = pipes, .control = control };
    }
    fn drop(p: *Probe) void {
        p.rig.reset();
        if (p.views) |views| views.deinit(p.a);
        p.views = null;
        if (p.arena) |*arena| arena.deinit();
        p.arena = null;
    }
    pub fn deinit(p: *Probe) void {
        p.drop();
        p.rig.deinit();
        for (p.pipes) |pipe| pipe.deinit();
    }
    const vt = blk: {
        var hooks = g.hooks(Probe);
        hooks.release = release;
        break :blk hooks;
    };
    fn release(ctx: *anyopaque) void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        p.drop();
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .ctx = p, .vt = &vt, .spec = spec(p.control), .control = p.control.gate() };
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > routes.max_rows or s.n == 0 or s.n > 1152 or s.n % 128 != 0 or s.k % 128 != 0 or s.k > 2304) return false;
        p.drop();
        p.shape = s;
        p.arena = .init(p.a);
        const a = p.arena.?.allocator();
        const geo: shards.Geometry = .{ .experts = stored, .hidden = @intCast(s.k), .inter = @intCast(s.n), .topk = stored };
        p.bytes = try fixture.build(a, .{ .experts = stored, .hidden = @intCast(s.k), .inter = @intCast(s.n), .seed = seed, .all_rates = true });
        p.views = try shards.open(p.a, p.bytes, geo);
        const views = p.views.?;
        var descs: [3 * stored]shards.Desc = undefined;
        try shards.describe(views, &descs);
        const expanded = try a.alloc(shards.Desc, 3 * experts);
        for (0..3) |proj| {
            for (0..experts) |e| expanded[proj * experts + e] = descs[proj * stored + e % stored];
        }
        const header = views.shard.header;
        p.offsets = .{ @intCast(header.off_weights), @intCast(header.off_scales), @intCast(header.off_su_sv) };
        if (fill == .nonfinite) {
            const scales = std.mem.bytesAsSlice(u16, p.bytes[p.offsets[1]..p.offsets[2]]);
            for ([_]u16{ 0x7e00, 0x7c00, 0xfc00 }, 0..) |value, e| scales[descs[e].sc_off] = value;
        }
        const x = try a.alloc(u16, s.rows * s.k);
        @memset(x, 0);
        var rng = std.Random.DefaultPrng.init(seed);
        for (0..s.rows) |row| for (0..s.k / 128) |block| {
            const at = row * s.k + block * 128 + rng.random().uintLessThan(usize, 128);
            x[at] = c.toBf16(@as(f32, @floatFromInt(rng.random().intRangeAtMost(i16, -16, 16))) / 8);
        };
        p.allowances = try a.alloc(f64, s.rows * topk * s.n);
        p.x = try a.alloc(f32, x.len);
        for (p.x, x) |*v, bits| v.* = c.fromBf16(bits);
        p.picks = try a.alloc(i32, s.rows * topk);
        routes.route(p.picks);
        p.refs = .{
            try p.rig.input(p.bytes),
            try p.rig.input(std.mem.sliceAsBytes(expanded)),
            try p.rig.input(std.mem.sliceAsBytes(x)),
            try p.rig.input(std.mem.sliceAsBytes(p.picks)),
            try p.rig.scratch(@intCast(shards.routedTiles(s.rows, .{ .experts = experts, .hidden = @intCast(s.k), .inter = @intCast(s.n), .topk = topk }) * 16)),
            try p.rig.scratch(s.rows * topk * 4),
            try p.rig.output(s.rows * topk * s.n * 2),
        };
        return true;
    }
    pub fn run(p: *Probe) !void {
        const s = p.shape;
        const r = p.refs;
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipes[0]);
        for ([_]usize{ 3, 4, 5 }, 0..) |ref, index| e.setBuffer(r[ref].buf, r[ref].off, index);
        e.setValue(shards.Bucket{ .rows = @intCast(s.rows), .top_k = topk, .experts = experts }, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(p.pipes[1]);
        for (p.offsets, 0..) |offset, index| e.setBuffer(r[0].buf, r[0].off + offset, index);
        e.setBuffer(r[0].buf, r[0].off, 3);
        e.setBuffer(r[0].buf, r[0].off, 4);
        e.setBuffer(r[1].buf, r[1].off, 5);
        e.setBuffer(r[1].buf, r[1].off + experts * @sizeOf(shards.Desc), 6);
        for ([_]usize{ 2, 4, 5, 6 }, 7..) |ref, index| e.setBuffer(r[ref].buf, r[ref].off, index);
        e.setValue(shards.GuParams{ .p = .{ .rows = @intCast(s.rows), .top_k = topk, .n = @intCast(s.n), .k = @intCast(s.k), .orig_n = @intCast(s.n), .orig_k = @intCast(s.k) }, .gate_cap = 4, .up_cap = 25 }, 11);
        const tiles = shards.routedTiles(s.rows, .{ .experts = experts, .hidden = @intCast(s.k), .inter = @intCast(s.n), .topk = topk });
        e.dispatchGroups(mtl.Size.of(@intCast(tiles), @intCast(s.n / 128), 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
    }
    pub fn count(p: *Probe) usize {
        return p.shape.rows * topk * p.shape.n;
    }
    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = p.shape;
        const a = p.arena.?.allocator();
        const gate = try a.alloc(f64, s.n);
        const up = try a.alloc(f64, s.n);
        const mag = try a.alloc(f64, s.n);
        for (p.picks, 0..) |expert, slot| {
            const ex = p.views.?.routed[@as(usize, @intCast(expert)) % stored];
            const x = p.x[slot / topk * s.k ..][0..s.k];
            try oracle.projectionIn(p.views.?.shard, ex.gate, x, gate, mag, acc, order);
            try oracle.projectionIn(p.views.?.shard, ex.up, x, up, mag, acc, order);
            for (gate, up, 0..) |gv, uv, col| out[slot * s.n + col] = oracle.activation(gv, uv);
        }
    }
    pub fn bounds(p: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, p.allowances);
    }
    const Slots = struct {
        p: *Probe,
        want: []f64,
        mag: []f64,
        lo: usize,
        hi: usize,
        buf: []f64,
        failed: ?anyerror = null,
        pub fn run(j: *Slots) void {
            j.span() catch |err| {
                j.failed = err;
            };
        }
        fn span(j: *Slots) !void {
            const p = j.p;
            const s = p.shape;
            const gate = j.buf[0..s.n];
            const up = j.buf[s.n..][0..s.n];
            const gm = j.buf[2 * s.n ..][0..s.n];
            const um = j.buf[3 * s.n ..][0..s.n];
            for (p.picks[j.lo..j.hi], j.lo..) |expert, slot| {
                const ex = p.views.?.routed[@as(usize, @intCast(expert)) % stored];
                const x = p.x[slot / topk * s.k ..][0..s.k];
                try oracle.projection(p.views.?.shard, ex.gate, x, gate, gm);
                try oracle.projection(p.views.?.shard, ex.up, x, up, um);
                for (gate, up, 0..) |gv, uv, col| {
                    const at = slot * s.n + col;
                    j.want[at] = oracle.activation(gv, uv);
                    p.allowances[at] = oracle.allowance(gv, uv, gm[col], um[col], s.k / 128);
                    j.mag[at] = @abs(gv * uv) + @abs(j.want[at]);
                }
            }
        }
    };
    /// Each routed slot's float64 gate/up in its own order, slots split over reference threads for 1,024 rows.
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const a = p.arena.?.allocator();
        const threads = ct.reference_threads;
        const slots = p.picks.len;
        var jobs: [threads.maximum]Slots = undefined;
        const parts = threads.count(threads.maximum, slots);
        for (jobs[0..parts], 0..) |*j, i| j.* = .{ .p = p, .want = want, .mag = mag, .lo = slots * i / parts, .hi = slots * (i + 1) / parts, .buf = try a.alloc(f64, 4 * p.shape.n) };
        threads.run(Slots, jobs[0..parts], .normal);
        for (jobs[0..parts]) |j| if (j.failed) |err| return err;
    }
};
pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for (std.enums.values(controls.Control)) |control| {
            if (only) |needle| if (std.mem.indexOf(u8, control.name(), needle) == null) continue;
            const p = try s.a.create(Probe);
            errdefer s.a.destroy(p);
            p.* = try Probe.init(s.a, s.device, s.queue, control);
            errdefer p.deinit();
            try ct.register(s.a, &s.probes, s.kernels, p, p.kernel());
        }
    }
    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
