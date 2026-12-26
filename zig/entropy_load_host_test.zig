//! entropy load (Metal): the shared Metal checkpoint loader names coded groups' plain tensors, on host memory.
const std = @import("std");
const testing = std.testing;
const mtl = @import("metal");
/// checkpoint_metal.zig's `core`, as the engine's core module gives it.
pub const safetensors = @import("src/core/safetensors.zig");
pub const checkpoint_file_cache = @import("src/core/checkpoint_file_cache.zig");
pub const entropy_weight_load = @import("src/core/entropy_weight_load.zig");
const cm = @import("src/core/checkpoint_metal.zig");
const fixture = @import("src/core/checkpoint_fixture.zig");
const load = entropy_weight_load;

const blocks = "model.layers.0.mlp.experts.down_proj_blocks";
const scales = "model.layers.0.mlp.experts.down_proj_scales";
const fp8 = "model.layers.0.self_attn.o_proj.weight";

const Plain = struct {
    blocks: [64 * 2 * 16]u8,
    scales: [64 * 2]u8,
    fp8: [32 * 512]u8,

    fn init() Plain {
        var prng = std.Random.DefaultPrng.init(0x3e7a1);
        const r = prng.random();
        var p: Plain = undefined;
        for (&p.blocks) |*b| b.* = r.int(u8) & 0xBB;
        for (&p.scales) |*s| s.* = 120 + r.uintLessThan(u8, 9);
        for (&p.fp8) |*c| c.* = (r.int(u8) & 0xA7) | ((5 + r.uintLessThan(u8, 6)) << 3);
        return p;
    }
};

fn layout(dtype: safetensors.DType, dims: []const usize) load.Layout {
    var l: load.Layout = .{ .dtype = load.dtypeTag(dtype), .rank = @intCast(dims.len) };
    for (dims, 0..) |d, i| l.dims[i] = @intCast(d);
    return l;
}

/// One shard of the plain tensors, or of their groups (passed through `damage`), with a BF16 norm either way.
fn shard(a: std.mem.Allocator, p: *const Plain, coded: bool, damage: ?*const fn ([]fixture.Entry) void) ![]u8 {
    var out: std.ArrayList(fixture.Entry) = .empty;
    try out.append(a, .{ .name = "model.norm.weight", .dtype = "BF16", .shape = &.{2}, .bytes = &.{ 0x80, 0x3f, 0x00, 0x40 } });
    if (!coded) {
        try out.append(a, .{ .name = blocks, .shape = &.{ 2, 32, 2, 16 }, .bytes = &p.blocks });
        try out.append(a, .{ .name = scales, .shape = &.{ 2, 32, 2 }, .bytes = &p.scales });
        try out.append(a, .{ .name = fp8, .dtype = "F8_E4M3", .shape = &.{ 32, 512 }, .bytes = &p.fp8 });
        return fixture.image(a, out.items);
    }
    const mx: load.Source = .{ .kind = .mxfp4, .shape = .{ .rows = 64, .groups = 2, .chains = 2 }, .codes = &p.blocks, .codes_layout = layout(.u8, &.{ 2, 32, 2, 16 }), .scales = &p.scales, .scales_layout = layout(.u8, &.{ 2, 32, 2 }), .scales_name = scales };
    const f8: load.Source = .{ .kind = .fp8, .shape = .{ .rows = 32, .groups = 16 }, .codes = &p.fp8, .codes_layout = layout(.f8_e4m3, &.{ 32, 512 }) };
    for ([_]struct { []const u8, load.Source }{ .{ blocks, mx }, .{ fp8, f8 } }) |g| for (try load.write(a, g[0], g[1])) |w| {
        try out.append(a, .{ .name = w.name, .dtype = w.dtype, .shape = try a.dupe(usize, &.{w.len}), .bytes = w.bytes });
    };
    if (damage) |d| d(out.items);
    return fixture.image(a, out.items);
}

const Shards = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    path: [128]u8 = undefined,

    fn init() Shards {
        return .{ .tmp = testing.tmpDir(.{}), .arena = .init(testing.allocator) };
    }

    fn deinit(s: *Shards) void {
        s.arena.deinit();
        s.tmp.cleanup();
    }

    fn write(s: *Shards, name: []const u8, bytes: []const u8) ![:0]const u8 {
        try s.tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = bytes });
        return std.fmt.bufPrintSentinel(&s.path, ".zig-cache/tmp/{s}/{s}", .{ s.tmp.sub_path, name }, 0);
    }
};

fn expectSame(plain: *const cm.Checkpoint, coded: *const cm.Checkpoint, names: []const []const u8, prefix: []const u8) !void {
    var buf: [128]u8 = undefined;
    for (names) |n| {
        const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, n });
        const want = try plain.get(name);
        const got = try coded.get(name);
        try testing.expectEqual(want.dtype, got.dtype);
        try testing.expectEqualSlices(usize, want.shape[0..want.rank], got.shape[0..got.rank]);
        try testing.expectEqualSlices(u8, want.host(u8), got.host(u8));
        try testing.expectEqual(@as(usize, 0), got.offset % cm.alignment);
    }
}

test "entropy load (Metal): a shard's coded groups load as their plain tensors, bit for bit, parts unnamed" {
    var s = Shards.init();
    defer s.deinit();
    const a = s.arena.allocator();
    const p = try a.create(Plain);
    p.* = .init();
    const device: mtl.Device = .{};
    const names = [_][]const u8{ blocks, scales, fp8, "model.norm.weight" };
    for ([_][]const u8{ "", "language_model." }) |prefix| {
        var plain = cm.Checkpoint.init(testing.allocator);
        defer plain.deinit();
        var coded = cm.Checkpoint.init(testing.allocator);
        defer coded.deinit();
        try plain.addFile(device, try s.write("plain.safetensors", try shard(a, p, false, null)), prefix);
        try coded.addFile(device, try s.write("coded.safetensors", try shard(a, p, true, null)), prefix);
        try expectSame(&plain, &coded, &names, prefix);
        var it = coded.tensors.keyIterator();
        while (it.next()) |k| try testing.expect(std.mem.indexOf(u8, k.*, ".ewd.") == null);
        try testing.expectEqual(plain.tensors.count(), coded.tensors.count());
    }
    try testing.expectEqual(@as(usize, 0), mtl.live);
}

test "entropy load (Metal): a split load keeps groups decoded beside the tensors it defers to the file" {
    var s = Shards.init();
    defer s.deinit();
    const a = s.arena.allocator();
    const p = try a.create(Plain);
    p.* = .init();
    const device: mtl.Device = .{};
    const later = cm.laterModules(&.{"o_proj"});
    var plain = cm.Checkpoint.init(testing.allocator);
    defer plain.deinit();
    var coded = cm.Checkpoint.init(testing.allocator);
    defer coded.deinit();
    try plain.addFileSplit(device, try s.write("plain.safetensors", try shard(a, p, false, null)), "", null, later);
    try coded.addFileSplit(device, try s.write("coded.safetensors", try shard(a, p, true, null)), "", null, later);
    try testing.expect(plain.deferred.contains(fp8) and !coded.deferred.contains(fp8));
    var stage: cm.Stage = .{ .device = device };
    defer stage.deinit();
    try stage.reserve(&plain, &.{fp8});
    try testing.expectEqualSlices(u8, (try stage.read(&plain, fp8)).host(u8), (try coded.get(fp8)).host(u8));
    try expectSame(&plain, &coded, &.{ blocks, scales }, "");
}

fn flipStream(l: []fixture.Entry) void {
    for (l) |*e| if (std.mem.eql(u8, e.name, blocks ++ load.tails.words)) {
        @constCast(e.bytes)[260] ^= 4;
    };
}

fn storePlainToo(l: []fixture.Entry) void {
    l[0].name = scales;
}

test "entropy load (Metal): a damaged stream or a name stored twice fails the load, and every buffer is released" {
    var s = Shards.init();
    defer s.deinit();
    const a = s.arena.allocator();
    const p = try a.create(Plain);
    p.* = .init();
    const device: mtl.Device = .{};
    const cases = [_]struct { *const fn ([]fixture.Entry) void, anyerror }{ .{ flipStream, error.EntropyChecksum }, .{ storePlainToo, error.EntropyNameStored } };
    for (cases) |c| {
        var coded = cm.Checkpoint.init(testing.allocator);
        const path = try s.write("coded.safetensors", try shard(a, p, true, c[0]));
        try testing.expectError(c[1], coded.addFile(device, path, ""));
        try testing.expect(!coded.has(blocks));
        coded.deinit();
        try testing.expectEqual(@as(usize, 0), mtl.live);
    }
}
