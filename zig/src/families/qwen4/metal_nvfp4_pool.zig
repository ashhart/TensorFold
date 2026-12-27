//! Qwen4's ModelOpt NVFP4 routed experts on Metal through a bounded pool filled from the checkpoint's files.
const std = @import("std");
const cfg = @import("config.zig");
const metal_experts = @import("metal_experts.zig");
const moe_quant = @import("moe_quant.zig");
const host = @import("expert_pool.zig");
const nvfp4 = @import("metal_nvfp4_experts.zig");
const Reader = @import("reader.zig").Reader;

pub fn matches(r: *const Reader) bool {
    return r.stats.routed == .nvfp4;
}

fn shapeOf(c: *const cfg.Config, rows: usize) !host.Shape {
    try moe_quant.geometry(c);
    return .{ .layers = c.layers, .experts = c.experts, .hidden = c.hidden, .intermediate = c.intermediate, .top = c.top_k, .rows = rows };
}

/// The gate and up outputs of the widest pass, which the shared scratch has no room for.
fn halfBytes(s: host.Shape) !usize {
    return std.math.mul(usize, try s.picks(), try std.math.mul(usize, s.intermediate, 2));
}

/// The least `expert_cache_bytes` for passes of `rows` rows.
pub fn least(c: *const cfg.Config, rows: usize) !u64 {
    return host.Plan.least(try shapeOf(c, rows));
}

/// The most `expert_cache_bytes` whose buffers are none longer than `longest`.
pub fn most(c: *const cfg.Config, rows: usize, longest: u64) !u64 {
    return host.Plan.most(try shapeOf(c, rows), longest);
}

/// The pool's buffers: codes, scales, map, slot scales, halves. One over `longest` is refused by name.
fn sizesOf(shape: host.Shape, plan: host.Plan, longest: u64, p: *cfg.Problem) ![host.components + 3]usize {
    const slots = plan.pool.slots;
    const sizes = .{ try plan.slab(shape, 0), try plan.slab(shape, 1), try shape.keys() * 4, slots * 12, 2 * try halfBytes(shape) };
    for (@as([sizes.len]usize, sizes)) |n| if (n > longest) return p.reject("expert_cache_bytes: above this device's longest buffer");
    return sizes;
}

/// Refuses a pool of at most `limit` expert bytes that this device cannot hold in whole buffers.
pub fn fits(c: *const cfg.Config, rows: usize, limit: u64, longest: u64, p: *cfg.Problem) !void {
    const shape = try shapeOf(c, rows);
    _ = try sizesOf(shape, host.Plan.of(shape, limit) catch |err| return refuse(p, err), longest, p);
}

/// Device bytes of a pool of at most `limit` expert bytes, for admission before anything is allocated.
pub fn bytes(c: *const cfg.Config, rows: usize, limit: u64, p: *cfg.Problem) !usize {
    const shape = try shapeOf(c, rows);
    const plan = host.Plan.of(shape, limit) catch |err| return refuse(p, err);
    return std.math.cast(usize, try std.math.add(u64, try plan.charged(), 2 * try halfBytes(shape))) orelse error.Overflow;
}

fn refuse(p: *cfg.Problem, err: anyerror) anyerror {
    if (err != error.ExpertPoolTooSmall) return err;
    p.reject("expert_cache_bytes: below the experts one pass can route to") catch {};
    return err;
}

pub fn Experts(comptime M: type) type {
    const Kernels = nvfp4.Kernels(M);
    return struct {
        const Self = @This();
        route: M.Pipeline,
        mix: M.Pipeline,
        kernels: Kernels,
        slabs: [host.components]M.Buffer,
        map: M.Buffer,
        /// Each projection's `weight_scale_2` by slot, one projection after another.
        scales: M.Buffer,
        /// Gate outputs, then up outputs.
        halves: M.Buffer,
        plan: host.Plan,
        pool: host.Pool,

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, limit: u64, p: *cfg.Problem) !Self {
            const shape = try shapeOf(g.c, rows);
            const plan = host.Plan.of(shape, limit) catch |err| return refuse(p, err);
            const device = g.backend.device;
            const lib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const route = try M.Pipeline.init(device, lib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, lib, "q4_mix", false);
            errdefer mix.deinit();
            if (route.maxThreads() < metal_experts.dispatch.routeThreads().width or mix.maxThreads() < metal_experts.dispatch.mixThreads().width) return error.Qwen4RouteThreadLimit;
            var kernels = try Kernels.load(a, device);
            errdefer kernels.deinit();
            const slots = plan.pool.slots;
            const sizes = try sizesOf(shape, plan, device.maxBufferLength(), p);
            var made: [sizes.len]M.Buffer = undefined;
            var count: usize = 0;
            errdefer for (made[0..count]) |b| b.deinit();
            for (sizes, &made) |n, *b| {
                b.* = try device.buffer(n, M.ResourceOptions.shared);
                count += 1;
            }
            var memory: host.Memory = .{ .slabs = undefined, .map = made[2].slice(i32, try shape.keys()), .scales = undefined };
            for (&memory.slabs, made[0..2], sizes[0..2]) |*slab, b, n| slab.* = b.contents()[0..n];
            for (&memory.scales, 0..) |*of, i| of.* = made[3].slice(f32, slots * 3)[i * slots ..][0..slots];
            const pool = try host.Pool.open(a, &r.checkpoint, r.namespace.prefix(), shape, memory);
            return .{ .route = route, .mix = mix, .kernels = kernels, .slabs = made[0..2].*, .map = made[2], .scales = made[3], .halves = made[4], .plan = plan, .pool = pool };
        }

        /// The owner has drained its queue.
        pub fn deinit(s: *Self) void {
            s.pool.close();
            for (s.slabs ++ .{ s.map, s.scales, s.halves }) |b| b.deinit();
            s.kernels.deinit();
            s.mix.deinit();
            s.route.deinit();
            s.* = undefined;
        }

        fn project(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, which: usize, x: anytype, picks: anytype, out: anytype) !void {
            const down = which == 2;
            const c = g.c;
            const layout = s.pool.catalog.layout;
            const strides = s.pool.catalog.strides;
            try s.kernels.encode(
                enc,
                .{ .buffer = x.buffer, .offset = x.offset },
                .{ .buffer = s.slabs[0], .offset = layout[0].offset[which] },
                .{ .buffer = s.slabs[1], .offset = layout[1].offset[which] },
                .{ .buffer = s.scales, .offset = which * s.plan.pool.slots * 4 },
                .{ .buffer = picks.buffer, .offset = picks.offset },
                .{ .buffer = s.map, .offset = layer * c.experts * 4 },
                .{ .buffer = out.buffer, .offset = out.offset },
                .{ .slots = @intCast(picks.rows * c.top_k), .n = @intCast(if (down) c.hidden else c.intermediate), .k = @intCast(if (down) c.intermediate else c.hidden), .group = 64, .repeat = if (down) 1 else @intCast(c.top_k), .use_map = 1, .use_gs_buf = 1, .w_stride_bytes = strides[0], .s_stride_bytes = strides[1] },
            );
            enc.barrier();
        }

        /// Routes, waits for the picks, fills the pool, then runs the experts from their slots.
        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const c = g.c;
            const checked = metal_experts.checked;
            const rows = x.rows;
            if (layer >= c.layers or rows == 0 or rows > s.pool.shape.rows) return error.Qwen4RouterShape;
            const slots = rows * c.top_k;
            _ = try checked(x, rows, c.hidden, .bf16);
            _ = try checked(acts, rows, c.top_k * c.intermediate, .bf16);
            const route: metal_experts.Route = .{ .width = @intCast(c.experts), .top = @intCast(c.top_k), .rows = @intCast(rows), .logits = try checked(logits, rows, c.experts, .bf16), .picks = try checked(picks, rows, c.top_k, .i32), .weights = try checked(weights, rows, c.top_k, .bf16) };
            const mix: metal_experts.Mix = .{ .width = @intCast(c.hidden), .rows = @intCast(rows), .experts = try checked(expert_out, rows, c.top_k * c.hidden, .bf16), .weights = try checked(weights, rows, c.top_k, .bf16), .shared = try checked(shared, rows, c.hidden, .bf16), .gate = try checked(shared_gate, rows, 1, .bf16), .out = try checked(y, rows, c.hidden, .bf16) };
            const enc = try g.encoder();
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const grid = metal_experts.dispatch.routeGrid(rows);
            enc.dispatchThreads(.{ .width = grid.width }, .{ .width = metal_experts.dispatch.routeThreads().width });
            // The picks are read here, and every earlier reader of a slot is finished before it is filled again.
            const commands = g.backend.commands.?;
            try commands.submit();
            try commands.drain();
            try s.pool.demand(layer, @as([*]const i32, @ptrCast(@alignCast(picks.buffer.contents() + picks.offset)))[0..slots]);
            try commands.begin();
            const T = @TypeOf(x);
            const gate: T = .{ .buffer = s.halves, .offset = 0, .rows = slots, .width = c.intermediate, .kind = .bf16 };
            var up = gate;
            up.offset = try halfBytes(s.pool.shape);
            var act = acts;
            act.rows = slots;
            act.width = c.intermediate;
            try s.project(try g.encoder(), g, layer, 0, x, picks, gate);
            try s.project(try g.encoder(), g, layer, 1, x, picks, up);
            try g.swiglu(gate, up, act);
            try s.project(try g.encoder(), g, layer, 2, act, picks, expert_out);
            const last = try g.encoder();
            last.setPipeline(s.mix);
            inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| last.setBuffer(t.buffer, t.offset, i);
            last.setBytes(std.mem.asBytes(&mix), 5);
            last.dispatchThreads(.{ .width = c.hidden, .height = rows }, .{ .width = metal_experts.dispatch.mixThreads().width });
            last.barrier();
        }
    };
}
