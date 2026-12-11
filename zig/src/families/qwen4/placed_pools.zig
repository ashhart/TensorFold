//! The pooled NVFP4 routed experts: one strided pool per layer and projection, or slots behind the expert cache.
const std = @import("std");
const sys = @import("sys");
const schema = @import("weights.zig");

fn poolEnabled() bool {
    return (sys.environment.read(bool, "TF_QWEN4_EXPERT_POOL", true) catch true);
}
/// A routed layer's NVFP4 expert projection goes into its pool instead of a buffer of its own.
pub fn pooled(self: anytype, name: []const u8, want: schema.Want) !bool {
    const c = self.c;
    if (!c.routed() or want.role != .matrix or want.recipe.format != .nvfp4 or !poolEnabled()) return false;
    const at = std.mem.indexOf(u8, name, ".mlp.experts.") orelse return false;
    const rest = name[at + ".mlp.experts.".len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const e = std.fmt.parseInt(usize, rest[0..dot], 10) catch return false;
    const count = c.experts;
    if (e >= count) return error.Qwen4ExpertPool;
    const mem = self.storage.allocator();
    var kb: [320]u8 = undefined;
    const key = try std.fmt.bufPrint(&kb, "{s}.mlp.experts.{s}", .{ name[0..at], rest[dot + 1 ..] });
    if (self.cache_budget != null) {
        // Cataloged only: no expert byte is read or mapped here (lengths from the header), no slot is placed.
        const w_len = try self.extent(name, "weight");
        const s_len = try self.extent(name, "weight_scale");
        if (e == 0) {
            if (self.pools.contains(key)) return error.Qwen4ExpertPool;
            try self.pools.put(mem, try mem.dupe(u8, key), .{ .weight = undefined, .scales = undefined, .globals = undefined, .n = want.shape.dims[0], .k = want.shape.dims[1], .w_stride = w_len, .s_stride = s_len, .host_globals = if (self.dry) &.{} else try mem.alloc(f32, count) });
        }
        const pool_ = self.pools.getPtr(key) orelse return error.Qwen4ExpertPool;
        if (pool_.filled != e or w_len != pool_.w_stride or s_len != pool_.s_stride or try self.extent(name, "weight_scale_2") != 4 or want.shape.dims[0] != pool_.n or want.shape.dims[1] != pool_.k) return error.Qwen4ExpertPool;
        if (!self.dry) {
            var gb: [320]u8 = undefined;
            var g: [4]u8 = undefined;
            const gs = try self.reader.slice(try std.fmt.bufPrint(&gb, "{s}.weight_scale_2", .{name}), 0, 4, &g);
            pool_.host_globals[e] = @bitCast(std.mem.readInt(u32, gs[0..4], .little));
            if (!std.math.isFinite(pool_.host_globals[e])) return error.Qwen4ExpertPool;
        }
        pool_.filled += 1;
        return true;
    }
    const w = try self.tensor(name, "weight");
    const sc = try self.tensor(name, "weight_scale");
    const gs = try self.tensor(name, "weight_scale_2");
    if (!self.slot_map_counted) {
        self.slot_map_counted = true;
        const map = try self.allocate((count + 1) * 4);
        if (!self.dry) {
            const ids = try mem.alloc(u32, count + 1);
            for (ids, 0..) |*v, i| v.* = if (i < count) @intCast(i) else 0xffff_ffff;
            try self.backend.fill(map, 0, std.mem.sliceAsBytes(ids));
            self.slot_map = map;
        }
    }
    if (e == 0) {
        if (self.pools.contains(key)) return error.Qwen4ExpertPool;
        const pool: @TypeOf(self.*).Pool = .{
            .weight = try self.allocate(try std.math.mul(usize, w.bytes.len, count)),
            .scales = try self.allocate(try std.math.mul(usize, sc.bytes.len, count)),
            .globals = try self.allocate(count * 4),
            .n = want.shape.dims[0],
            .k = want.shape.dims[1],
            .w_stride = w.bytes.len,
            .s_stride = sc.bytes.len,
            .host_globals = try mem.alloc(f32, count),
        };
        try self.pools.put(mem, try mem.dupe(u8, key), pool);
    }
    const pool = self.pools.getPtr(key) orelse return error.Qwen4ExpertPool;
    if (pool.filled != e or w.bytes.len != pool.w_stride or sc.bytes.len != pool.s_stride or want.shape.dims[0] != pool.n or want.shape.dims[1] != pool.k) return error.Qwen4ExpertPool;
    pool.host_globals[e] = @bitCast(std.mem.readInt(u32, gs.bytes[0..4], .little));
    if (!std.math.isFinite(pool.host_globals[e])) return error.Qwen4ExpertPool;
    if (!self.dry) {
        try self.backend.fill(pool.weight, e * pool.w_stride, w.bytes);
        try self.backend.fill(pool.scales, e * pool.s_stride, sc.bytes);
    }
    pool.filled += 1;
    if (pool.filled == count and !self.dry) try self.backend.fill(pool.globals, 0, std.mem.sliceAsBytes(pool.host_globals));
    return true;
}

fn layerPool(self: anytype, layer: usize, projection: []const u8) !*@TypeOf(self.*).Pool {
    var kb: [320]u8 = undefined;
    const key = try std.fmt.bufPrint(&kb, "{s}layers.{d}.mlp.experts.{s}", .{ self.reader.namespace.prefix(), layer, projection });
    return self.pools.getPtr(key) orelse error.Qwen4ExpertPool;
}
/// After the walk has cataloged every pool.
pub fn openCache(self: anytype) !void {
    if (comptime !@TypeOf(self.*).cacheable) return;
    const requested = self.cache_budget orelse return;
    const ec = @import("expert_cache.zig");
    const c = self.c;
    if (!c.routed() or self.pools.count() == 0) return;
    // One slot holds an expert's three projections' codes (one slab) and scales (another).
    var strides: [ec.components]usize = .{ 0, 0 };
    for (ec.projections) |projection| {
        const first = try layerPool(self, 0, projection);
        strides[0] += first.w_stride;
        strides[1] += first.s_stride;
    }
    // TF_QWEN4_EXPERT_Q2 (fast mode): a slot's codes at 2 bits a weight, half the bytes
    const q2 = @import("expert_env.zig").q2();
    const q2_shift: u1 = @intFromBool(q2);
    if (q2) {
        if (strides[0] % 2 != 0) return error.Qwen4ExpertQ2Layout;
        strides[0] /= 2;
    }
    const layers = c.layers;
    const plan = try ec.plan(requested, strides, layers, c.experts, c.top_k);
    var buffers: [ec.components]@TypeOf(self.dummy) = undefined;
    for (&buffers, strides) |*buffer, stride| buffer.* = try self.allocate(try std.math.mul(usize, plan.slots, stride));
    var globals: [ec.projections.len]@TypeOf(self.dummy) = undefined;
    for (&globals) |*buffer| buffer.* = try self.allocate(try std.math.mul(usize, plan.slots, 4));
    const map = try self.allocate(ec.mapBytes(layers, c.experts));
    if (self.dry) return;
    const cache = try @TypeOf(self.*).Cache.open(self.a, &self.reader.checkpoint, self.reader.namespace.prefix(), c.layers, c.experts, c.top_k, plan, buffers, globals, map, null, q2);
    self.expert_cache = cache;
    self.slot_map = map;
    for (0..c.layers) |layer| for (ec.projections, 0..) |projection, p| {
        const pp = try layerPool(self, layer, projection);
        if (pp.w_stride != cache.layout.w_len[p] or pp.s_stride != cache.layout.s_len[p] or pp.host_globals.len != c.experts) return error.Qwen4ExpertPool;
        try cache.setGlobals(layer, p, pp.host_globals);
        pp.weight = buffers[0];
        pp.w_offset = cache.layout.w_off[p] >> q2_shift;
        pp.q2 = q2;
        pp.w_stride = strides[0];
        pp.scales = buffers[1];
        pp.s_offset = cache.layout.s_off[p];
        pp.s_stride = strides[1];
        pp.globals = globals[p];
    };
}
