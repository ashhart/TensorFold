//! Qwen4 ModelOpt NVFP4 routed experts on Vulkan via a bounded .shared pool reusing expert_pool.zig unchanged.
const std = @import("std");
const vk = @import("vulkan");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const moe_quant = @import("moe_quant.zig");
const host = @import("expert_pool.zig");
const Storage = @import("vulkan_storage.zig").Backend;
const arena = @import("arena.zig");
const Tensor = arena.Arena(Storage).Tensor;
const Region = vk.tfq6_a8.Region;
const Reader = @import("reader.zig").Reader;

const Route = extern struct { rows: u32, experts: u32, logits: u32, picks: u32, weights: u32 };
const Mix = extern struct { rows: u32, width: u32, down: u32, weights: u32, shared: u32, gate: u32, output: u32 };

pub const Shaders = struct {
    nvfp4_experts: []align(4) const u8,
    route: []align(4) const u8,
    mix: []align(4) const u8,
};

pub fn matches(r: *const Reader) bool {
    return r.stats.routed == .nvfp4;
}

pub fn shapeOf(c: *const cfg.Config, rows: usize) !host.Shape {
    try moe_quant.geometry(c);
    return .{
        .layers = c.layers,
        .experts = c.experts,
        .hidden = c.hidden,
        .intermediate = c.intermediate,
        .top = c.top_k,
        .rows = rows,
    };
}

/// Gate and up outputs for the widest pass (not resident in shared graph scratch).
pub fn halfBytes(s: host.Shape) !usize {
    return std.math.mul(usize, try s.picks(), try std.math.mul(usize, s.intermediate, 2));
}

/// Smallest `expert_cache_bytes` that fits every expert one pass of `rows` rows can route to.
pub fn least(c: *const cfg.Config, rows: usize) !u64 {
    return host.Plan.least(try shapeOf(c, rows));
}

/// Total device bytes charged to admission for a pool capped at `limit` expert bytes.
pub fn bytes(c: *const cfg.Config, rows: usize, limit: u64, p: *cfg.Problem) !usize {
    const shape = try shapeOf(c, rows);
    const plan = host.Plan.of(shape, limit) catch |err| return refuse(p, err);
    return std.math.cast(usize, try std.math.add(u64, try plan.charged(), 2 * try halfBytes(shape))) orelse error.Overflow;
}

/// Largest single storage buffer this Vulkan device can allocate and bind (e.g. 1 GiB on Adreno -> <= 682 experts).
pub fn deviceBufferLimit(max_buffer: u64, max_alloc: u64, max_range: u32) u64 {
    return @min(max_buffer, @min(max_alloc, @as(u64, max_range)));
}

/// Buffer sizes for the five pool buffers (`slabs[0]`, `slabs[1]`, `map`, `scales`, `halves`).
pub fn bufferSizes(shape: host.Shape, plan: host.Plan) ![5]usize {
    const slots = plan.pool.slots;
    return .{
        try plan.slab(shape, 0),
        try plan.slab(shape, 1),
        try std.math.mul(usize, try shape.keys(), 4),
        try std.math.mul(usize, slots, 12),
        try std.math.mul(usize, 2, try halfBytes(shape)),
    };
}

/// Verifies every pool buffer fits inside one Vulkan allocation and storage descriptor range.
pub fn checkDeviceLimit(shape: host.Shape, plan: host.Plan, limit_bytes: u64, p: *cfg.Problem) !void {
    const sizes = try bufferSizes(shape, plan);
    for (sizes) |n| {
        if (try Storage.allocationBytes(n) > limit_bytes) return p.reject("expert_cache_bytes: above this Vulkan device's buffer limit");
    }
}

/// Largest expert-byte limit whose per-slot pool buffers (`slabs`, `scales`) fit inside `max_buffer_bytes`.
pub fn maxDeviceExpertBytes(shape: host.Shape, max_buffer_bytes: u64) !u64 {
    return host.Plan.most(shape, max_buffer_bytes);
}

/// Resolves `expert_cache_bytes` (`maxInt(u64)` caps to `max_buffer_bytes`; explicit fixed limits stay unshrunk).
pub fn resolveLimitForDevice(c: *const cfg.Config, base: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, max_buffer_bytes: ?u64, p: *cfg.Problem) !u64 {
    if (o.expert_cache_bytes != std.math.maxInt(u64)) return o.expert_cache_bytes;
    const rows = try admission.maxBatchRows(o);
    const shape = try shapeOf(c, rows);
    const slack = try @import("metal_exl3_lru_layout.zig").budgetSlack(c, .vulkan, base, o, embedding, p);
    const capped = if (max_buffer_bytes) |limit| @min(slack, try maxDeviceExpertBytes(shape, limit)) else slack;
    return @max(capped, try host.Plan.least(shape));
}

/// Resolves `expert_cache_bytes` without a device buffer cap.
pub fn resolveLimit(c: *const cfg.Config, base: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    return resolveLimitForDevice(c, base, o, embedding, null, p);
}

/// Verifies this Vulkan device exposes every capability required by the NVFP4 routed-expert kernel.
pub fn checkDeviceFeatures(d: *const vk.Device, p: *cfg.Problem) !void {
    if (vk.qwen4_nvfp4.missingFeature(d)) |msg| return p.reject(msg);
}

fn admitPoolLimit(reader: *const Reader, io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, o: admission.Options, p: *cfg.Problem) !bool {
    if (!matches(reader)) return false;
    const packed_dir = other_experts or @import("moe_quant.zig").hasPack(io, dir);
    if (o.expert_cache_bytes == 0) {
        if (packed_dir) return false;
        return p.reject("expert_cache_bytes: Vulkan NVFP4 requires a bounded expert pool");
    }
    if (cascade) return p.reject("expert_cache_bytes: hc_cascade routes outside the NVFP4 expert pool");
    if (packed_dir) return p.reject("expert_cache_bytes: this folder serves packed experts, which have no byte limit");
    return true;
}

/// Engine hook: pool limit in bytes, or 0 for non-NVFP4/packed folders; caps auto to `longest` and refuses bad limits.
pub fn expertPoolLimit(reader: *const Reader, c: *const cfg.Config, io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, base: u64, longest: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    if (!try admitPoolLimit(reader, io, dir, other_experts, cascade, o, p)) return 0;
    const limit = try resolveLimitForDevice(c, base, o, embedding, longest, p);
    const shape = try shapeOf(c, try admission.maxBatchRows(o));
    const plan = host.Plan.of(shape, limit) catch |err| return refuse(p, err);
    try checkDeviceLimit(shape, plan, longest, p);
    return limit;
}

fn refuse(p: *cfg.Problem, err: anyerror) anyerror {
    if (err != error.ExpertPoolTooSmall) return err;
    p.reject("expert_cache_bytes: below the experts one pass can route to") catch {};
    return err;
}

pub const Experts = struct {
    a: std.mem.Allocator,
    b: *Storage,
    c: *const cfg.Config,
    route: vk.dispatch.Pipeline,
    mix: vk.dispatch.Pipeline,
    kernels: vk.qwen4_nvfp4.Experts,
    slabs: [host.components]vk.Buffer,
    map: vk.Buffer,
    /// Per-slot `weight_scale_2` values, laid out one projection after another (gate, up, down).
    scales: vk.Buffer,
    /// Gate outputs followed by up outputs.
    halves: vk.Buffer,
    host_ids: []i32,
    limit_bytes: u64,
    plan: host.Plan,
    pool: host.Pool,

    pub fn load(a: std.mem.Allocator, r: *Reader, b: *Storage, c: *const cfg.Config, rows: usize, limit: u64, shaders: Shaders, p: *cfg.Problem) !Experts {
        if (shaders.nvfp4_experts.len == 0)
            return p.reject("nvfp4_experts.spv: missing Vulkan NVFP4 expert shader image");
        try checkDeviceFeatures(b.dev, p);
        const shape = try shapeOf(c, rows);
        const plan = host.Plan.of(shape, limit) catch |err| return refuse(p, err);
        try checkDeviceLimit(shape, plan, b.longestBuffer(), p);

        var route = try pipeline(b.dev, shaders.route, 32, .{ .bindings = 3, .push_bytes = @sizeOf(Route), .writes = 0b110 });
        errdefer route.deinit();
        var mix = try pipeline(b.dev, shaders.mix, 128, .{ .bindings = 5, .push_bytes = @sizeOf(Mix), .writes = 1 << 4 });
        errdefer mix.deinit();
        var kernels = try vk.qwen4_nvfp4.Experts.init(b.dev, shaders.nvfp4_experts);
        errdefer kernels.deinit();

        const sizes = try bufferSizes(shape, plan);
        const kinds = [5]vk.memory.Kind{ .shared, .shared, .shared, .shared, .device };
        var made: [5]vk.Buffer = undefined;
        var count: usize = 0;
        errdefer for (made[0..count]) |*buf| buf.deinit();
        for (sizes, kinds, &made) |n, kind, *buf| {
            buf.* = try vk.Buffer.init(b.dev, kind, try Storage.allocationBytes(n));
            count += 1;
        }

        const host_ids = try a.alloc(i32, try shape.picks());
        errdefer a.free(host_ids);

        const slots = plan.pool.slots;
        const map_bytes = try made[2].bytes();
        const scale_bytes = try made[3].bytes();
        if (@intFromPtr(map_bytes.ptr) % 4 != 0 or @intFromPtr(scale_bytes.ptr) % 4 != 0) return error.Misaligned;
        var memory: host.Memory = .{
            .slabs = .{ (try made[0].bytes())[0..sizes[0]], (try made[1].bytes())[0..sizes[1]] },
            .map = std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(map_bytes[0..sizes[2]]))),
            .scales = undefined,
        };
        const scale_f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(scale_bytes[0..sizes[3]])));
        for (&memory.scales, 0..) |*of, i| of.* = scale_f32[i * slots ..][0..slots];

        var pool = try host.Pool.open(a, &r.checkpoint, r.namespace.prefix(), shape, memory);
        errdefer pool.close();
        try made[2].flush();

        return .{
            .a = a,
            .b = b,
            .c = c,
            .route = route,
            .mix = mix,
            .kernels = kernels,
            .slabs = .{ made[0], made[1] },
            .map = made[2],
            .scales = made[3],
            .halves = made[4],
            .host_ids = host_ids,
            .limit_bytes = limit,
            .plan = plan,
            .pool = pool,
        };
    }

    fn pipeline(d: *const vk.Device, code: []align(4) const u8, size: u32, spec: vk.dispatch.Layout) !vk.dispatch.Pipeline {
        const local = try vk.dispatch.localSize(code);
        if (local[0] != size or local[1] != 1 or local[2] != 1) return error.BadWorkgroup;
        return vk.dispatch.Pipeline.init(d, code, spec);
    }

    /// The owner has drained its command stream before calling deinitDrained.
    pub fn deinitDrained(s: *Experts) void {
        s.pool.close();
        s.a.free(s.host_ids);
        s.halves.deinit();
        s.scales.deinit();
        s.map.deinit();
        for (&s.slabs) |*buf| buf.deinit();
        s.kernels.deinit();
        s.mix.deinit();
        s.route.deinit();
        s.* = undefined;
    }

    fn checkTensor(t: Tensor, rows: usize, width: usize, kind: arena.Kind) !u32 {
        if (t.rows != rows or t.width != width or t.kind != kind) return error.Qwen4RouterShape;
        return t.allocatedElements(t.buffer.len);
    }

    fn regionOf(t: *const Tensor) Region {
        return .{ .buffer = &t.buffer, .byte_offset = t.offset };
    }

    fn project(s: *Experts, layer: usize, which: usize, x: Tensor, picks: Tensor, out: Tensor) !void {
        const down = which == 2;
        const c = s.c;
        const layout = s.pool.catalog.layout;
        const strides = s.pool.catalog.strides;
        if (strides[0] % 4 != 0 or strides[1] % 2 != 0) return error.InvalidPoolShape;
        const params: vk.qwen4_nvfp4.Params = .{
            .slots = @intCast(picks.rows * c.top_k),
            .n = @intCast(if (down) c.hidden else c.intermediate),
            .k = @intCast(if (down) c.intermediate else c.hidden),
            .group = 64,
            .repeat = if (down) 1 else @intCast(c.top_k),
            .flags = vk.qwen4_nvfp4.flag_use_map | vk.qwen4_nvfp4.flag_use_gs_buf,
            .w_stride_words = @intCast(strides[0] / 4),
            .s_stride_halfs = @intCast(strides[1] / 2),
        };
        const limits: vk.qwen4_nvfp4.Limits = .{
            .pool_slots = @intCast(s.plan.pool.slots),
            .map_len = @intCast(c.experts),
        };
        try vk.orExit(s.kernels.run(s.b.commands, params, limits, .{
            .x = regionOf(&x),
            .w = .{ .buffer = &s.slabs[0], .byte_offset = layout[0].offset[which] },
            .s = .{ .buffer = &s.slabs[1], .byte_offset = layout[1].offset[which] },
            .global_scales = .{ .buffer = &s.scales, .byte_offset = which * s.plan.pool.slots * 4 },
            .ids = regionOf(&picks),
            .slot_map = .{ .buffer = &s.map, .byte_offset = layer * c.experts * 4 },
            .out = regionOf(&out),
        }, s.b.timeout_ns));
    }

    /// Routes on-GPU, drains & reads back picks, demands missing experts into `.shared` slabs, then projects and mixes.
    pub fn forward(s: *Experts, g: anytype, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
        const c = s.c;
        const rows = x.rows;
        if (layer >= c.layers or rows == 0 or rows > s.pool.shape.rows or rows > 128) return error.Qwen4RouterShape;
        const slots = rows * c.top_k;
        _ = try checkTensor(x, rows, c.hidden, .bf16);
        _ = try checkTensor(acts, rows, c.top_k * c.intermediate, .bf16);
        const lg = try regionOf(&logits).bind(s.b.dev, try checkTensor(logits, rows, c.experts, .bf16), 2);
        const ids = try regionOf(&picks).bind(s.b.dev, try checkTensor(picks, rows, c.top_k, .i32), 4);
        const w = try regionOf(&weights).bind(s.b.dev, try checkTensor(weights, rows, c.top_k, .bf16), 2);
        const d = try regionOf(&expert_out).bind(s.b.dev, try checkTensor(expert_out, rows, c.top_k * c.hidden, .bf16), 2);
        const sh = try regionOf(&shared).bind(s.b.dev, try checkTensor(shared, rows, c.hidden, .bf16), 2);
        const sg = try regionOf(&shared_gate).bind(s.b.dev, try checkTensor(shared_gate, rows, 1, .bf16), 2);
        const out = try regionOf(&y).bind(s.b.dev, try checkTensor(y, rows, c.hidden, .bf16), 2);

        const route: Route = .{ .rows = @intCast(rows), .experts = @intCast(c.experts), .logits = lg.element_offset, .picks = ids.element_offset, .weights = w.element_offset };
        // Validate final mix bindings before recording the first command.
        try s.mix.bind(&.{ d.binding, w.binding, sh.binding, sg.binding, out.binding });
        try s.route.bind(&.{ lg.binding, ids.binding, w.binding });
        try vk.orExit(s.route.run(s.b.commands, std.mem.asBytes(&route), .{ @intCast((rows + 31) / 32), 1, 1 }, s.b.timeout_ns));

        // Download submits & fence-waits the batch, guaranteeing all earlier readers of pool slots finished.
        const picked = s.host_ids[0..slots];
        try vk.orExit(vk.download(s.b.commands, picks.buffer, picks.offset, s.b.staging, std.mem.sliceAsBytes(picked), s.b.timeout_ns));
        try s.pool.demand(layer, picked);
        for (&s.slabs) |*buf| try buf.flush();
        try s.map.flush();
        try s.scales.flush();

        // Keep gate/up in `rows x (top_k * intermediate)` so `g.swiglu` stays within its 128-row HC bound.
        const gate: Tensor = .{ .buffer = s.halves, .offset = 0, .rows = rows, .width = c.top_k * c.intermediate, .kind = .bf16 };
        var up = gate;
        up.offset = try halfBytes(s.pool.shape);
        try s.project(layer, 0, x, picks, gate);
        try s.project(layer, 1, x, picks, up);
        try g.swiglu(gate, up, acts);
        try s.project(layer, 2, acts, picks, expert_out);

        const mix: Mix = .{
            .rows = @intCast(rows),
            .width = @intCast(c.hidden),
            .down = d.element_offset,
            .weights = w.element_offset,
            .shared = sh.element_offset,
            .gate = sg.element_offset,
            .output = out.element_offset,
        };
        try s.mix.bind(&.{ d.binding, w.binding, sh.binding, sg.binding, out.binding });
        try vk.orExit(s.mix.run(s.b.commands, std.mem.asBytes(&mix), .{ @intCast(c.hidden / 128), @intCast(rows), 1 }, s.b.timeout_ns));
    }
};
