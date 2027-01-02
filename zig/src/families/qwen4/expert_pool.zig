//! Which NVFP4 routed experts a bounded pool holds: its size, its shard files and its demands, without a GPU.
const std = @import("std");
const core = @import("core");
const catalog = @import("expert_catalog.zig");
const Source = @import("expert_source.zig").Source;
const fsr = if (@hasDecl(core, "fsr")) core.fsr else @import("fsr");

pub const components = catalog.components;
const projections = catalog.projections.len;

pub const Shape = struct {
    layers: usize,
    experts: usize,
    hidden: usize,
    intermediate: usize,
    top: usize,
    /// The widest pass: its rows times `top` picks bound the experts one demand holds at once.
    rows: usize,

    pub fn keys(s: Shape) !usize {
        return std.math.mul(usize, s.layers, s.experts);
    }
    pub fn picks(s: Shape) !usize {
        return std.math.mul(usize, s.rows, s.top);
    }
    /// An expert's code and scale bytes: three projections of `hidden * intermediate` weights each.
    pub fn strides(s: Shape) ![components]u64 {
        const weights = try std.math.mul(u64, 3, try std.math.mul(u64, s.hidden, s.intermediate));
        return .{ weights / 2, weights / 16 };
    }
};

pub const Plan = struct {
    pool: fsr.plan.Pool,
    /// `weight_scale_2` for each projection: every expert's on the host, and every slot's for the GPU.
    scales: u64,

    /// The experts' own bytes never pass `limit`; the map, the tickets and the scales are charged beside them.
    pub fn of(s: Shape, limit: u64) !Plan {
        const keys = try s.keys();
        const pool = try fsr.plan.poolOf(components, limit, try s.strides(), keys, @min(s.experts, try s.picks()));
        return .{ .pool = pool, .scales = try std.math.mul(u64, try std.math.add(u64, keys, pool.slots), projections * @sizeOf(f32)) };
    }
    /// The smallest limit `of` takes: every expert one pass can route to.
    pub fn least(s: Shape) !u64 {
        const strides = try s.strides();
        return std.math.mul(u64, @min(s.experts, try s.picks()), try std.math.add(u64, strides[0], strides[1]));
    }
    /// The largest limit whose code slab, scale slab and slot scales each fit a buffer of `longest` bytes.
    pub fn most(s: Shape, longest: u64) !u64 {
        const strides = try s.strides();
        const slots = longest / @max(strides[0], strides[1], projections * @sizeOf(f32));
        return slots *| try std.math.add(u64, strides[0], strides[1]);
    }
    pub fn charged(p: Plan) !u64 {
        return std.math.add(u64, try p.pool.charged(), p.scales);
    }
    pub fn slab(p: Plan, s: Shape, component: usize) !usize {
        return std.math.mul(usize, p.pool.slots, @intCast((try s.strides())[component]));
    }
};

/// What the GPU reads: `map` is `layer * experts + expert` to a slot or -1, `scales` a slot's by projection.
pub const Memory = struct { slabs: [components][]u8, map: []i32, scales: [projections][]f32 };

pub const Pool = PoolOf(Source);

/// The pool over any reader with `Source`'s calls; host tests give one that reads on every platform.
pub fn PoolOf(comptime Reader: type) type {
    return struct {
        const Self = @This();
        const Arena = fsr.arena.ArenaOf(Reader, components);

        a: std.mem.Allocator,
        shape: Shape,
        source: Reader,
        catalog: catalog.Catalog,
        scales: [][projections]f32,
        keys: []usize,
        memory: Memory,
        arena: Arena,

        /// `ck` stays the caller's: the pool opens its own descriptors past the OS file cache and maps nothing.
        pub fn open(a: std.mem.Allocator, ck: *core.Checkpoint, prefix: []const u8, shape: Shape, memory: Memory) !Self {
            var cat = try catalog.open(a, ck.files.items, prefix, shape.layers, shape.experts);
            errdefer cat.deinit();
            for (cat.strides, try shape.strides()) |stored, planned| if (stored != planned) return error.Qwen4ExpertLayoutVaries;
            for (memory.scales) |slots| if (slots.len != memory.slabs[0].len / cat.strides[0]) return error.InvalidPoolShape;
            const source = try Reader.open(a, ck.files.items, cat.splits);
            errdefer source.close(a);
            const scales = try a.alloc([projections]f32, cat.spans.len);
            errdefer a.free(scales);
            var name: [320]u8 = undefined;
            for (scales, 0..) |*of, key| for (catalog.projections, of) |projection, *scale| {
                var bytes: [4]u8 = undefined;
                try ck.readAt(try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ prefix, key / shape.experts, key % shape.experts, projection }), 0, &bytes);
                scale.* = @bitCast(std.mem.readInt(u32, &bytes, .little));
                if (!std.math.isFinite(scale.*) or scale.* <= 0) return error.Qwen4ExpertScale;
            };
            const keys = try a.alloc(usize, try shape.picks());
            errdefer a.free(keys);
            const arena = try Arena.initMapped(a, source, cat.spans, cat.strides, memory.slabs, memory.map);
            return .{ .a = a, .shape = shape, .source = source, .catalog = cat, .scales = scales, .keys = keys, .memory = memory, .arena = arena };
        }

        /// Only once no queued command reads the slabs.
        pub fn close(p: *Self) void {
            p.arena.deinit();
            p.source.close(p.a);
            p.a.free(p.keys);
            p.a.free(p.scales);
            p.catalog.deinit();
            p.* = undefined;
        }

        /// Drained commands only; returns with every picked expert in its slot, or, on an error, no missing one mapped.
        pub fn demand(p: *Self, layer: usize, picks: []const i32) !void {
            if (layer >= p.shape.layers or picks.len == 0 or picks.len > p.keys.len) return error.Qwen4RouterShape;
            for (picks, p.keys[0..picks.len]) |id, *key| {
                if (id < 0 or id >= p.shape.experts) return error.InvalidExpert;
                key.* = layer * p.shape.experts + @as(usize, @intCast(id));
            }
            try p.arena.demand(p.keys[0..picks.len]);
            const clock = &p.arena.clock;
            for (clock.current[0..clock.current_count]) |key| {
                const slot: usize = @intCast(clock.map[key]);
                for (p.memory.scales, p.scales[key]) |to, scale| to[slot] = scale;
            }
        }
    };
}
