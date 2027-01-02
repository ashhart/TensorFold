//! The whole release checkpoint for one Mac: every layer and the top tensors over mapped shards in one residency set.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const mapped = @import("mapped.zig");
const forward = @import("forward.zig");

pub const Map = mapped.Map;

const GiB: u64 = 1 << 30;
const margin: u64 = 2 * GiB;
const headroom: u64 = 10 * GiB;

/// Largest safe residency limit: min(maxWorkingSet - 10 GiB, 92% RAM); null when weights + 2 GiB do not fit.
pub fn safeResidencyLimit(max_working_set: u64, total_ram: ?u64, weight_bytes: u64) ?u64 {
    if (max_working_set <= headroom) return null;
    const ram = total_ram orelse return null;
    const by_ram = std.math.mul(u64, ram, 92) catch return null;
    const limit = @min(max_working_set - headroom, by_ram / 100);
    if (limit <= margin or weight_bytes > limit - margin) return null;
    return limit;
}

fn gib(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / GiB;
}

/// What loading kept resident and how: shard bytes wrapped in place, bytes copied into arenas.
pub const Report = struct {
    shards: u32,
    /// whole-page bytes of the shard buffers in the residency set
    shard_bytes: u64,
    zero_copy_tensors: u64,
    zero_copy_bytes: u64,
    refused_tensors: u64,
    refused_bytes: u64,
    /// the layers' and top's own buffers: converted tensors, refused copies, the expert address tables
    arena_bytes: u64,

    pub fn resident(r: Report) u64 {
        return r.shard_bytes + r.arena_bytes;
    }
};

pub const Model = struct {
    a: std.mem.Allocator,
    map: Map,
    top: weights.Top,
    layers: []weights.Layer,
    first_layer: u32 = 0,
    /// null when the weights exceed the load limit: they are then not kept wired between requests
    resident: ?mtl.resident.Resident,

    /// Maps the shards `pack` holds and loads every layer; `limit` bounds the residency set (null: 70% of RAM).
    pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, limit: ?u64) !*Model {
        return loadRange(a, io, device, queue, pack, c, 0, limit);
    }

    /// Maps only the shards referenced by layers `first_layer..c.layers` plus top tensors (used by Metal tail stages).
    pub fn loadRange(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, first_layer: u32, limit: ?u64) !*Model {
        const use_tfq6 = try @import("weights_tfq6.zig").detectActive(io, pack.dir, c, first_layer, pack.bound != null);
        return loadRangeWith(a, io, device, queue, pack, c, first_layer, limit, use_tfq6);
    }

    /// Same as `loadRange` using the caller's validated TFQ sidecar decision.
    pub fn loadRangeWith(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, first_layer: u32, limit: ?u64, use_tfq6: bool) !*Model {
        const guard = host.non_bos_guard;
        const enabled = try guard.parse(@import("sys").environment.rawText("TF_DS_NON_BOS_GUARD"));
        try guard.geometry(enabled, c.layers, c.experts);
        if (first_layer >= c.layers) return error.LayerOrder;
        if (c.format == .oqh) _ = try weights.oqh_weights.validate(a, pack, c, first_layer);
        const m = try a.create(Model);
        errdefer a.destroy(m);
        var map = try Map.open(a, device, pack);
        errdefer map.deinit();
        const layers = try a.alloc(weights.Layer, c.layers - first_layer);
        errdefer a.free(layers);
        var made: usize = 0;
        errdefer for (layers[0..made]) |*l| l.deinit();
        for (layers, 0..) |*l, i| {
            l.* = try weights.loadFromWith(a, io, device, pack, c, first_layer + @as(u32, @intCast(i)), &map, use_tfq6);
            made += 1;
            if (enabled and guard.affected(l.layer)) {
                const b = try device.buffer(guard.experts * 4, mtl.ResourceOptions.shared);
                l.non_bos_bias = b;
                const original: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, l.gate_b.buf.contents()[l.gate_b.off..][0 .. guard.experts * 4]));
                try guard.copy(l.layer, original, @alignCast(std.mem.bytesAsSlice(f32, b.contents()[0 .. guard.experts * 4])));
            }
        }
        var top = try weights.loadTopFrom(a, io, device, pack, c, &map);
        errdefer top.deinit();
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        try map.buffers(a, &bufs);
        for (layers) |l| {
            try bufs.appendSlice(a, &.{ l.arena, l.table });
            if (l.non_bos_bias) |b| try bufs.append(a, b);
            if (l.tfq6) |t| try bufs.appendSlice(a, &.{ t.shard_buf, t.desc_buf });
        }
        try bufs.append(a, top.arena);
        if (top.head_lbf11) |hl| try bufs.appendSlice(a, &.{ hl.data, hl.esc, hl.row_esc });
        var weights_bytes: u64 = 0;
        for (bufs.items) |b| weights_bytes += @as(u64, b.length());
        const effective = if (limit) |l| l else safeResidencyLimit(device.maxWorkingSet(), mtl.ResidencySet.totalRam(), weights_bytes);
        const resident: ?mtl.resident.Resident = if (effective) |l| (mtl.resident.Resident.holdUnder(a, io, device, queue, bufs.items, "dsv41 weights", l) catch |e| blk: {
            std.log.warn("dsv41 weights: residency set refused ({t}); weights stay unwired", .{e});
            break :blk null;
        }) else blk: {
            std.log.warn("dsv41 weights: {d:.1} GiB exceed this Mac's safe residency limit; weights stay unwired", .{gib(weights_bytes)});
            break :blk null;
        };
        m.* = .{ .a = a, .map = map, .top = top, .layers = layers, .first_layer = first_layer, .resident = resident };
        return m;
    }

    /// Releases the residency set, the layers' and top's buffers, then the mapping.
    pub fn deinit(m: *Model) void {
        if (m.resident) |*r| r.deinit();
        for (m.layers) |*l| l.deinit();
        m.top.deinit();
        m.map.deinit();
        m.a.free(m.layers);
        m.a.destroy(m);
    }

    /// The forward's view of the weights.
    pub fn view(m: *const Model) forward.Model {
        return .{ .top = &m.top, .layers = m.layers, .first_layer = m.first_layer };
    }

    pub fn report(m: *const Model) Report {
        const s = m.map.stats;
        var arena: u64 = m.top.arena.length() + (if (m.top.head_lbf11) |hl| hl.data.length() + hl.esc.length() + hl.row_esc.length() else 0);
        var tfq_shards: u32 = 0;
        var tfq_bytes: u64 = 0;
        for (m.layers) |l| {
            arena += l.arena.length() + l.table.length();
            if (l.non_bos_bias) |b| arena += b.length();
            if (l.tfq6) |t| {
                tfq_shards += 1;
                tfq_bytes += t.shard_bytes;
                arena += t.desc_buf.length();
            }
        }
        return .{ .shards = s.shards + tfq_shards, .shard_bytes = s.wired + tfq_bytes, .zero_copy_tensors = s.tensors, .zero_copy_bytes = s.bytes + tfq_bytes, .refused_tensors = s.refused, .refused_bytes = s.refused_bytes, .arena_bytes = arena };
    }
};

test "weights residency: tuned 256 GiB wires 196.3 GiB at 230 GiB" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, 230 * GiB), safeResidencyLimit(240 * GiB, 256 * GiB, w));
}

test "weights residency: untuned 256 GiB leaves 196.3 GiB unwired" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, null), safeResidencyLimit(192 * GiB, 256 * GiB, w));
}

test "weights residency: 512 GiB scales to 470 GiB" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, 470 * GiB), safeResidencyLimit(480 * GiB, 512 * GiB, w));
}

test "weights residency: unknown RAM stays unwired" {
    const w = 210_778_090_662;
    try std.testing.expectEqual(@as(?u64, null), safeResidencyLimit(240 * GiB, null, w));
}
