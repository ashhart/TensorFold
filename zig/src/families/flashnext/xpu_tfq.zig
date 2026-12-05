//! TFQ keeps the packed projections for a rank's whole routed experts and replicated shared expert.
const std = @import("std");
const core = @import("core");
const format = core.tfq6_format;
const layout = core.tfq6_moe_layout;
const ze = @import("ze");
const Dev = @import("xpu_store.zig").Dev;
const Allocator = std.mem.Allocator;

const Pack = @import("xpu_tfqpacks.zig").Pack;
const Meta = *align(1) const format.Tfp6TensorMeta;
const Descriptor = extern struct {
    weights: u32,
    scales: u32,
    su: u32,
    sv: u32,
    tile_words: u32,
    coarse_bits: u32,
    fine_bits: u32,
    coarse_mul: u32,
    fine_mul: u32,
    bias: u32,
    unit: f32,
};

pub const Weights = struct { data: *anyopaque, table: *anyopaque };
pub const Kernels = struct { prepare: ze.H, project: ze.H, sum: ze.H, shared: ze.H, dense: ze.H, hc_down: ze.H, hc_upmix: ze.H };
pub const Scratch = struct {
    codes: *anyopaque,
    scales: *anyopaque,
    gate: *anyopaque,
    activation: *anyopaque,
    down: *anyopaque,

    pub fn init(d: *Dev, rows: usize) !Scratch {
        const slots = rows * 9;
        return .{
            .codes = try d.allocBuf(slots * 2048),
            .scales = try d.allocBuf(slots * 16 * 4),
            .gate = try d.allocBuf(slots * 512 * 4),
            .activation = try d.allocBuf(slots * 512 * 2),
            .down = try d.allocBuf(slots * 2048 * 2),
        };
    }
};

fn appendSection(data: *std.ArrayList(u8), a: Allocator, bytes: []const u8) !u32 {
    const start = std.math.cast(u32, data.items.len) orelse return error.Tfq6LayerTooLarge;
    try data.appendSlice(a, bytes);
    return start;
}

fn appendProjection(a: Allocator, data: *std.ArrayList(u8), shard: format.Tfp6Shard, m: Meta) !Descriptor {
    if (m.isMixed() or !m.hasA8() or !m.hasSu() or !m.hasSv() or m.rate_x2 < 6 or
        m.rate_x2 > 12 or m.origC() != m.c or m.origR() != m.r) return error.UnsupportedTfqProjection;
    const spec = try format.rateSpec(m.rate_x2);
    return .{
        .weights = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorWords(m))),
        .scales = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorScales(m))),
        .su = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorSu(m).?)),
        .sv = try appendSection(data, a, std.mem.sliceAsBytes(shard.tensorSv(m).?)),
        .tile_words = spec.w_tot,
        .coarse_bits = spec.k_sc,
        .fine_bits = spec.f_bits,
        .coarse_mul = spec.a_mul,
        .fine_mul = spec.b_mul,
        .bias = spec.bias_byte,
        .unit = spec.unitF32(),
    };
}

const MappedLayer = struct {
    map: std.Io.File.MemoryMap,
    parsed: layout.Layer,

    fn open(a: Allocator, io: std.Io, dir: []const u8, pack: Pack, layer: usize) !MappedLayer {
        if (layer >= pack.pins().len) return error.InvalidTfq6Geometry;
        var name: [32]u8 = undefined;
        const path = try std.fs.path.join(a, &.{ dir, try std.fmt.bufPrint(&name, "moe_L{d:0>2}.tffp6", .{layer}) });
        defer a.free(path);
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        if (stat.kind != .file or stat.size == 0 or stat.size > 1 << 30) return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = @intCast(stat.size), .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        // The published packs share config.json. Pin sidecar content, independent of its directory name.
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(map.memory, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &hex, pack.pins()[layer])) return error.UnsupportedQwen4TfqPack;
        const parsed = try layout.read(a, map.memory, .{ .experts = 256, .hidden = 2048, .intermediate = 512, .shared_intermediate = 512 });
        return .{ .map = map, .parsed = parsed };
    }

    fn close(m: *MappedLayer, a: Allocator, io: std.Io) void {
        m.parsed.deinit(a);
        m.map.destroy(io);
    }
};

pub fn checkCheckpoint(a: Allocator, io: std.Io, dir: []const u8, pack: Pack) !void {
    for (0..pack.pins().len) |i| {
        var layer = try MappedLayer.open(a, io, dir, pack, i);
        layer.close(a, io);
    }
}

pub fn load(a: Allocator, io: std.Io, dir: []const u8, pack: Pack, layer: usize, devs: []Dev, out: []Weights) !void {
    var layer_map = try MappedLayer.open(a, io, dir, pack, layer);
    defer layer_map.close(a, io);
    const parsed = layer_map.parsed;
    const local = parsed.routed.len / devs.len;
    const shared = parsed.shared orelse return error.MissingTfq6ExpertProjection;
    for (devs, out, 0..) |*d, *dest, rank| {
        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(a);
        try data.ensureTotalCapacity(a, layer_map.map.memory.len / devs.len + (2 << 20));
        const table = try a.alloc([3]Descriptor, local + 1);
        defer a.free(table);
        for (table, 0..) |*row, i| {
            const expert = if (i == local) shared else parsed.routed[rank * local + i];
            for (row, [3]Meta{ expert.gate, expert.up, expert.down }) |*desc, m| desc.* = try appendProjection(a, &data, parsed.shard, m);
        }
        dest.* = .{ .data = try d.upload(data.items), .table = try d.upload(std.mem.sliceAsBytes(table)) };
    }
}

pub fn forward(d: *Dev, weights: Weights, s: Scratch, picks: *anyopaque, x: *anyopaque, rows: u32, first: i32, count: i32) !void {
    const k = d.tfq.?;
    for (0..3) |i| {
        const role: u32 = @intCast(i);
        const input = if (role == 2) s.activation else x;
        try d.launch(k.prepare, .{ .x = if (role == 2) 4 else 16, .y = rows * 9 }, .{ weights.data, weights.table, picks, input, s.codes, s.scales, first, count, role });
        try d.launch(k.project, .{ .x = if (role == 2) 16 else 4, .y = rows * 9 }, .{ weights.data, weights.table, picks, s.codes, s.scales, s.gate, s.activation, s.down, first, count, role });
    }
}
