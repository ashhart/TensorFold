//! CUDA graphs for native decode windows whose position metadata is staged before dispatch.
const std = @import("std");
const cuda = @import("cuda");
const gc = cuda.graph_cache;

pub const max_graphs = 8;
/// A topology identity, not a value one: positions, token IDs, tile counts and page tables are staged again every hit.
pub const Key = struct {
    widths: [16]u8 = @splat(0),
    slots: [16]u8 = @splat(0),
    streams: u8,
    head0: u8,
    heads: u8,
    record: bool,
    dspark: bool,
    dflash: bool,
};

/// Decoding keeps at most sixteen rows per chain and 128 total; wider prompt shapes stay direct.
pub fn keyOf(parts: anytype, head0: usize, heads: usize, record: bool, dspark: bool, dflash: bool) ?Key {
    if (parts.len == 0 or parts.len > 16 or heads == 0 or head0 > 127 or heads > 128) return null;
    var key: Key = .{ .streams = @intCast(parts.len), .head0 = @intCast(head0), .heads = @intCast(heads), .record = record, .dspark = dspark, .dflash = dflash };
    var total: usize = 0;
    for (parts, 0..) |p, i| {
        if (p.n == 0 or p.n > 16 or p.slot >= 16) return null;
        key.widths[i] = @intCast(p.n);
        key.slots[i] = @intCast(p.slot);
        total += p.n;
    }
    if (total > 128 or head0 + heads > total) return null;
    return key;
}

pub const Graphs = struct {
    state: ?*State = null,
    off: bool = false,
    static_replay: ?bool = null,
    const State = struct { engine: gc.CudaEngine, cache: gc.Cache(Key) };

    pub fn staticReplay(g: *Graphs) !bool {
        if (g.static_replay) |enabled| return enabled;
        const env = @import("sys").environment;
        const name = "TF_INKLING2_STATIC_GRAPH";
        g.static_replay = try env.value(bool, name, (env.Process{}).get(name), false);
        return g.static_replay.?;
    }

    pub fn drop(g: *Graphs) void {
        if (g.state) |s| s.cache.dropAll();
    }

    /// As growSlots: the context's pending launches finish, then the graphs that read `buf` and `buf` itself go.
    pub fn release(g: *Graphs, buf: *?cuda.DeviceBuffer, why: []const u8) void {
        const b = if (buf.*) |*live| live else return g.drop();
        cuda.completion.drainContext(b.d, why);
        g.drop();
        b.free();
        buf.* = null;
    }

    pub fn deinit(g: *Graphs, gpa: std.mem.Allocator) void {
        if (g.state) |s| {
            s.cache.deinit();
            gpa.destroy(s);
        }
        g.* = .{};
    }

    pub fn run(g: *Graphs, gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, key: ?Key, fingerprint: u64, body: gc.Body) !void {
        if (key == null or g.off) return body.run(body.ctx, stream);
        const s = g.state orelse setup: {
            const settings = (gc.Settings{ .max = max_graphs, .min_keep = 2 }).fromEnv();
            if (!settings.on) {
                g.off = true;
                return body.run(body.ctx, stream);
            }
            const replay = try g.staticReplay();
            const fresh = gpa.create(State) catch {
                g.off = true;
                return body.run(body.ctx, stream);
            };
            fresh.engine = .{ .d = d };
            const executor = if (replay) fresh.engine.engine() else fresh.engine.refreshing();
            fresh.cache = gc.Cache(Key).init(gpa, executor, settings);
            fresh.cache.name = "inkling2 decode";
            g.state = fresh;
            break :setup fresh;
        };
        _ = try s.cache.run(key.?, stream, fingerprint, body);
    }
};

test "Inkling decode graphs distinguish chain width, order, head range, record and tap modes" {
    const Part = struct { slot: usize, n: usize, p0: usize };
    var parts = [_]Part{ .{ .slot = 2, .n = 1, .p0 = 10 }, .{ .slot = 0, .n = 4, .p0 = 100 } };
    const a = keyOf(&parts, 0, 5, true, false, false).?;
    parts[0].p0 += 1;
    try std.testing.expectEqualDeep(a, keyOf(&parts, 0, 5, true, false, false).?);
    try std.testing.expect(!std.meta.eql(a, keyOf(&parts, 1, 4, true, false, false).?));
    try std.testing.expect(!std.meta.eql(a, keyOf(&parts, 0, 5, false, false, false).?));
    try std.testing.expect(!std.meta.eql(a, keyOf(&parts, 0, 5, true, true, false).?));
    try std.testing.expect(!std.meta.eql(a, keyOf(&parts, 0, 5, true, false, true).?));
    std.mem.swap(Part, &parts[0], &parts[1]);
    try std.testing.expect(!std.meta.eql(a, keyOf(&parts, 0, 5, true, false, false).?));
    parts[0].n = 17;
    try std.testing.expect(keyOf(&parts, 0, 5, true, false, false) == null);
    parts[0].n = 0;
    try std.testing.expect(keyOf(&parts, 0, 5, true, false, false) == null);
    var wide: [9]Part = @splat(.{ .slot = 0, .n = 16, .p0 = 0 });
    wide[8].n = 1;
    try std.testing.expect(keyOf(&wide, 0, 128, true, false, false) == null);
}
